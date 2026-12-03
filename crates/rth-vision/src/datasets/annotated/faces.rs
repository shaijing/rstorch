use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use rth::{Result, Tensor};

use super::{checked_path, fields, invalid, invalid_index, number, numbers, ImageTargets};
use crate::datasets::data::Dataset;
use crate::io::image;

#[derive(Debug, Clone, PartialEq)]
pub struct WiderFaceObject {
    /// XYWH bounding box.
    pub bbox: [i64; 4],
    pub blur: i64,
    pub expression: i64,
    pub illumination: i64,
    pub invalid: i64,
    pub occlusion: i64,
    pub pose: i64,
}

/// Opens WIDERFace train, val, or test. Unannotated test samples have no target.
pub fn wider_face(
    root: impl AsRef<Path>,
    split: &str,
) -> Result<ImageTargets<Option<Vec<WiderFaceObject>>>> {
    let root = root.as_ref();
    let standard_root = root.join("widerface");
    let root = if standard_root.is_dir() { standard_root.as_path() } else { root };
    let annotation_name = match split {
        "train" => "wider_face_train_bbx_gt.txt",
        "val" => "wider_face_val_bbx_gt.txt",
        "test" => "wider_face_test_filelist.txt",
        _ => return Err(invalid(format!("unknown WIDERFace split {split}"))),
    };
    let contents = fs::read_to_string(root.join("wider_face_split").join(annotation_name))?;
    let images = root.join(format!("WIDER_{split}")).join("images");
    let mut samples = Vec::new();
    let mut lines = contents.lines().map(str::trim).filter(|line| !line.is_empty()).peekable();
    while let Some(line) = lines.next() {
        let path = checked_path(&images, line)?;
        let target = if split == "test" {
            None
        } else {
            let count: usize = number(
                lines.next().ok_or_else(|| invalid("missing WIDERFace face count"))?,
                "WIDERFace face count",
            )?;
            let faces = lines
                .by_ref()
                .take(count)
                .map(|row| {
                    let [x, y, w, h, blur, expression, illumination, invalid, occlusion, pose] =
                        numbers(fields(row, "WIDERFace annotation")?, "WIDERFace attribute")?;
                    Ok(WiderFaceObject {
                        bbox: [x, y, w, h],
                        blur,
                        expression,
                        illumination,
                        invalid,
                        occlusion,
                        pose,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            if faces.len() != count {
                return Err(invalid("truncated WIDERFace annotation"));
            }
            // Some releases carry a dummy zero row after an empty image.
            if count == 0
                && lines.peek().is_some_and(|row| {
                    row.split_ascii_whitespace().count() == 10
                        && row.split_ascii_whitespace().all(|field| field.parse::<i64>().is_ok())
                })
            {
                lines.next();
            }
            Some(faces)
        };
        samples.push((path, target));
    }
    Ok(ImageTargets::labels(samples))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CelebATargetType {
    Attributes,
    Identity,
    Bbox,
    AlignedLandmarks,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CelebATarget {
    /// Binary values returned in the same order as the attribute header.
    Attributes(Vec<bool>),
    Identity(i64),
    Bbox([i64; 4]),
    AlignedLandmarks([[i64; 2]; 5]),
}

pub struct CelebA {
    data: ImageTargets<Vec<CelebATarget>>,
    pub attributes: Vec<String>,
}

impl Dataset for CelebA {
    type Sample = (Tensor, Vec<CelebATarget>);

    fn len(&self) -> usize {
        self.data.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        self.data.get(index)
    }
}

fn celeba_rows<T>(
    root: &Path,
    file: &str,
    header: bool,
    transform: impl Fn(&str) -> Result<T>,
) -> Result<(Vec<String>, HashMap<String, T>)> {
    let content = fs::read_to_string(root.join(file))?;
    let mut rows = content.lines().map(str::trim).filter(|line| !line.is_empty());
    let columns = if header {
        let _count: usize = number(
            rows.next().ok_or_else(|| invalid(format!("missing count in {file}")))?,
            "CelebA row count",
        )?;
        rows.next()
            .ok_or_else(|| invalid(format!("missing header in {file}")))?
            .split_ascii_whitespace()
            .map(str::to_owned)
            .collect()
    } else {
        Vec::new()
    };
    let entries = rows
        .map(|line| {
            let (name, values) = line
                .split_once(char::is_whitespace)
                .ok_or_else(|| invalid(format!("missing CelebA columns in {file}: {line}")))?;
            Ok((name.to_owned(), transform(values.trim())?))
        })
        .collect::<Result<_>>()?;
    Ok((columns, entries))
}

/// Opens the local CelebA dataset. Target order matches the requested types.
pub fn celeba(root: impl AsRef<Path>, split: &str, targets: &[CelebATargetType]) -> Result<CelebA> {
    let wanted = match split {
        "train" => Some(0),
        "valid" => Some(1),
        "test" => Some(2),
        "all" => None,
        _ => return Err(invalid(format!("unknown CelebA split {split}"))),
    };
    let root = root.as_ref();
    let root = if root.join("img_align_celeba").is_dir() {
        root.to_path_buf()
    } else {
        root.join("celeba")
    };
    let partitions = fs::read_to_string(root.join("list_eval_partition.txt"))?;
    let mut samples = partitions
        .lines()
        .map(str::trim)
        .filter(|row| !row.is_empty())
        .map(|row| {
            let [name, split] = fields(row, "CelebA partition")?;
            Ok((name, number::<u8>(split, "CelebA partition")?))
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .filter(|(_, split)| wanted.is_none_or(|wanted| *split == wanted))
        .map(|(name, _)| Ok((checked_path(&root.join("img_align_celeba"), name)?, Vec::new())))
        .collect::<Result<Vec<_>>>()?;
    let mut attributes = Vec::new();
    for &kind in targets {
        let file = match kind {
            CelebATargetType::Attributes => "list_attr_celeba.txt",
            CelebATargetType::Identity => "identity_CelebA.txt",
            CelebATargetType::Bbox => "list_bbox_celeba.txt",
            CelebATargetType::AlignedLandmarks => "list_landmarks_align_celeba.txt",
        };
        let (cols, values) = celeba_rows(&root, file, kind != CelebATargetType::Identity, |row| {
            Ok(match kind {
                CelebATargetType::Attributes => CelebATarget::Attributes(
                    row.split_ascii_whitespace()
                        .map(|value| match value {
                            "1" => Ok(true),
                            "-1" => Ok(false),
                            _ => Err(invalid(format!("invalid CelebA attribute {value}"))),
                        })
                        .collect::<Result<_>>()?,
                ),
                CelebATargetType::Identity => {
                    CelebATarget::Identity(number(row, "CelebA identity")?)
                }
                CelebATargetType::Bbox => {
                    CelebATarget::Bbox(numbers(fields(row, "CelebA bbox")?, "CelebA bbox")?)
                }
                CelebATargetType::AlignedLandmarks => {
                    let [x1, y1, x2, y2, x3, y3, x4, y4, x5, y5] =
                        numbers(fields(row, "CelebA landmarks")?, "CelebA landmarks")?;
                    CelebATarget::AlignedLandmarks([
                        [x1, y1],
                        [x2, y2],
                        [x3, y3],
                        [x4, y4],
                        [x5, y5],
                    ])
                }
            })
        })?;
        for (image, annotations) in &mut samples {
            let name = image
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| invalid("invalid CelebA filename"))?;
            let target = values
                .get(name)
                .ok_or_else(|| invalid(format!("missing CelebA row for {name} in {file}")))?;
            if let CelebATarget::Attributes(values) = target {
                if values.len() != cols.len() {
                    return Err(invalid(format!(
                        "attribute count for {name} does not match the CelebA header"
                    )));
                }
            }
            annotations.push(target.clone());
        }
        if kind == CelebATargetType::Attributes {
            attributes = cols;
        }
    }
    Ok(CelebA { data: ImageTargets::labels(samples), attributes })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LfwAlignment {
    Original,
    Funneled,
    DeepFunneled,
}

fn lfw_paths(
    root: &Path,
    split: &str,
    alignment: LfwAlignment,
    view: &str,
) -> Result<(PathBuf, PathBuf, PathBuf)> {
    let suffix = match split {
        "10fold" => "",
        "train" => "DevTrain",
        "test" => "DevTest",
        _ => return Err(invalid(format!("unknown LFW split {split}"))),
    };
    let folder = match alignment {
        LfwAlignment::Original => "lfw",
        LfwAlignment::Funneled => "lfw_funneled",
        LfwAlignment::DeepFunneled => "lfw-deepfunneled",
    };
    let root = root.join("lfw-py");
    Ok((root.join(folder), root.join(format!("{view}{suffix}.txt")), root.join("lfw-names.txt")))
}

fn lfw_image(root: &Path, person: &str, index: usize) -> Result<PathBuf> {
    checked_path(&checked_path(root, person)?, format!("{person}_{index:04}.jpg"))
}

/// Returns LFW people samples with their identities from lfw-names.txt.
pub fn lfw_people(
    root: impl AsRef<Path>,
    split: &str,
    alignment: LfwAlignment,
) -> Result<ImageTargets<i64>> {
    let (images, metadata, names) = lfw_paths(root.as_ref(), split, alignment, "people")?;
    let names = fs::read_to_string(names)?;
    let identities: HashMap<_, _> = names
        .lines()
        .filter_map(|line| line.split_ascii_whitespace().next())
        .enumerate()
        .map(|(index, name)| (name, index as i64))
        .collect();
    let metadata = fs::read_to_string(metadata)?;
    let mut rows = metadata.lines().map(str::trim).filter(|line| !line.is_empty());
    let mut count = || invalid("truncated LFW people metadata");
    let folds = if split == "10fold" {
        number(rows.next().ok_or_else(&mut count)?, "LFW fold count")?
    } else {
        1
    };
    let mut samples = Vec::new();
    for _ in 0..folds {
        let total: usize = number(rows.next().ok_or_else(&mut count)?, "LFW people count")?;
        for _ in 0..total {
            let [person, images_count] = fields(rows.next().ok_or_else(&mut count)?, "LFW person")?;
            let target = identities
                .get(person)
                .ok_or_else(|| invalid(format!("unknown LFW person {person}")))?;
            for index in 1..=number(images_count, "LFW image count")? {
                samples.push((lfw_image(&images, person, index)?, *target));
            }
        }
    }
    if rows.next().is_some() {
        return Err(invalid("unexpected extra LFW people records"));
    }
    Ok(ImageTargets::labels(samples))
}

pub struct LfwPairs {
    pairs: Vec<(PathBuf, PathBuf, bool)>,
}

impl Dataset for LfwPairs {
    type Sample = (Tensor, Tensor, bool);

    fn len(&self) -> usize {
        self.pairs.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let (first, second, same) =
            self.pairs.as_slice().get(index).ok_or_else(|| invalid_index(index))?;
        Ok((image::load(first)?, image::load(second)?, *same))
    }
}

/// Returns pairs of LFW images and whether they depict the same identity.
pub fn lfw_pairs(root: impl AsRef<Path>, split: &str, alignment: LfwAlignment) -> Result<LfwPairs> {
    let (images, metadata, _) = lfw_paths(root.as_ref(), split, alignment, "pairs")?;
    let metadata = fs::read_to_string(metadata)?;
    let mut rows = metadata.lines().map(str::trim).filter(|line| !line.is_empty());
    let header = rows.next().ok_or_else(|| invalid("missing LFW pairs header"))?;
    let [folds, pairs]: [usize; 2] = if split == "10fold" {
        numbers(fields(header, "LFW pairs header")?, "LFW pairs header")?
    } else {
        [1, number(header, "LFW pairs count")?]
    };
    let mut samples = Vec::new();
    for _ in 0..folds {
        for same in [true, false] {
            for _ in 0..pairs {
                let line = rows.next().ok_or_else(|| invalid("truncated LFW pairs metadata"))?;
                let (first, a, second, b) = if same {
                    let [person, a, b] = fields(line, "LFW matched pair")?;
                    (person, a, person, b)
                } else {
                    let [first, a, second, b] = fields(line, "LFW unmatched pair")?;
                    (first, a, second, b)
                };
                samples.push((
                    lfw_image(&images, first, number(a, "LFW image index")?)?,
                    lfw_image(&images, second, number(b, "LFW image index")?)?,
                    same,
                ));
            }
        }
    }
    if rows.next().is_some() {
        return Err(invalid("unexpected extra LFW pairs records"));
    }
    Ok(LfwPairs { pairs: samples })
}
