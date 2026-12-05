use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

use rth::Result;
use serde::Deserialize;
use serde_json::Value;

use crate::error::{external_error, with_path};

use super::{ImageTargets, checked_path, entries, fields, has_extension, invalid, number, numbers};

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct CocoObject {
    pub id: u64,
    pub image_id: u64,
    pub category_id: u64,
    /// COCO XYWH coordinates.
    pub bbox: [f64; 4],
    pub area: f64,
    #[serde(default)]
    pub iscrowd: u8,
    pub segmentation: Option<Value>,
    pub keypoints: Option<Vec<f64>>,
    pub num_keypoints: Option<u32>,
    #[serde(flatten)]
    pub extra: HashMap<String, Value>,
}

#[derive(Deserialize)]
struct CocoImage {
    id: u64,
    file_name: PathBuf,
}

trait CocoEntry {
    fn image_id(&self) -> u64;
}

impl CocoEntry for CocoObject {
    fn image_id(&self) -> u64 {
        self.image_id
    }
}

#[derive(Deserialize)]
struct CocoFile<T> {
    images: Vec<CocoImage>,
    annotations: Vec<T>,
}

fn coco<T: CocoEntry + serde::de::DeserializeOwned>(
    root: &Path,
    annotation_file: &Path,
) -> Result<Vec<(PathBuf, Vec<T>)>> {
    let content: CocoFile<T> =
        serde_json::from_reader(BufReader::new(File::open(annotation_file)?)).map_err(|error| {
            invalid(format!("invalid COCO annotations {}: {error}", annotation_file.display()))
        })?;
    let mut images = BTreeMap::new();
    for image in content.images {
        let path = checked_path(root, image.file_name)?;
        if images.insert(image.id, (path, Vec::new())).is_some() {
            return Err(invalid(format!("duplicate COCO image id {}", image.id)));
        }
    }
    for entry in content.annotations {
        let image_id = entry.image_id();
        let (_, targets) = images
            .get_mut(&image_id)
            .ok_or_else(|| invalid(format!("unknown COCO image id {image_id}")))?;
        targets.push(entry);
    }
    Ok(images.into_values().collect())
}

/// Opens instances or person keypoint annotations. Samples are sorted by image
/// ID and images without annotations have an empty target.
pub fn coco_detection(
    root: impl AsRef<Path>,
    annotation_file: impl AsRef<Path>,
) -> Result<ImageTargets<Vec<CocoObject>>> {
    Ok(ImageTargets::labels(coco(root.as_ref(), annotation_file.as_ref())?))
}

#[derive(Deserialize)]
struct Caption {
    image_id: u64,
    caption: String,
}

impl CocoEntry for Caption {
    fn image_id(&self) -> u64 {
        self.image_id
    }
}

/// Opens COCO captions, preserving each image's annotation order.
pub fn coco_captions(
    root: impl AsRef<Path>,
    annotation_file: impl AsRef<Path>,
) -> Result<ImageTargets<Vec<String>>> {
    let samples = coco::<Caption>(root.as_ref(), annotation_file.as_ref())?
        .into_iter()
        .map(|(path, captions)| (path, captions.into_iter().map(|entry| entry.caption).collect()))
        .collect();
    Ok(ImageTargets::labels(samples))
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct VocBounds {
    pub xmin: f64,
    pub ymin: f64,
    pub xmax: f64,
    pub ymax: f64,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct VocObject {
    pub name: String,
    pub pose: Option<String>,
    pub truncated: Option<u8>,
    pub difficult: Option<u8>,
    pub occluded: Option<u8>,
    /// Original VOC XML coordinates.
    pub bndbox: VocBounds,
    #[serde(default)]
    pub part: Vec<VocPart>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct VocPart {
    pub name: String,
    pub bndbox: VocBounds,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct VocSize {
    pub width: u32,
    pub height: u32,
    pub depth: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct VocAnnotation {
    pub folder: Option<String>,
    pub filename: String,
    pub size: VocSize,
    pub segmented: Option<u8>,
    #[serde(rename = "object", default)]
    pub objects: Vec<VocObject>,
}

pub(super) fn voc_paths(
    root: &Path,
    year: u16,
    split: &str,
    detection: bool,
) -> Result<Vec<(PathBuf, PathBuf)>> {
    if !(2007..=2012).contains(&year)
        || !(matches!(split, "train" | "val" | "trainval") || year == 2007 && split == "test")
    {
        return Err(invalid(format!("unsupported VOC year/split {year}/{split}")));
    }
    let devkit = if year == 2011 && root.join("TrainVal/VOCdevkit").is_dir() {
        root.join("TrainVal/VOCdevkit")
    } else {
        root.join("VOCdevkit")
    };
    let root = devkit.join(format!("VOC{year}"));
    let (split_dir, target_dir, extension) = if detection {
        ("Main", "Annotations", "xml")
    } else {
        ("Segmentation", "SegmentationClass", "png")
    };
    let split =
        fs::read_to_string(root.join("ImageSets").join(split_dir).join(format!("{split}.txt")))?;
    split
        .lines()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(|id| {
            Ok((
                checked_path(&root.join("JPEGImages"), format!("{id}.jpg"))?,
                checked_path(&root.join(target_dir), format!("{id}.{extension}"))?,
            ))
        })
        .collect()
}

/// Loads a PASCAL VOC detection split from a local VOCdevkit folder.
pub fn voc_detection(
    root: impl AsRef<Path>,
    year: u16,
    split: &str,
) -> Result<ImageTargets<PathBuf, VocAnnotation>> {
    Ok(ImageTargets::new(voc_paths(root.as_ref(), year, split, true)?, |path| {
        with_path("read VOC annotation from", path, || {
            quick_xml::de::from_reader(BufReader::new(File::open(path)?))
                .map_err(|error| external_error("parse VOC XML annotation", error))
        })
    }))
}

#[derive(Debug, Clone, PartialEq)]
pub struct KittiObject {
    pub class: String,
    pub truncated: f64,
    pub occluded: u8,
    pub alpha: f64,
    pub bbox: [f64; 4],
    pub dimensions: [f64; 3],
    pub location: [f64; 3],
    pub rotation_y: f64,
}

/// Opens KITTI object detection from `root/Kitti/raw` or a directly
/// supplied directory containing `training` and `testing`.
pub fn kitti(
    root: impl AsRef<Path>,
    train: bool,
) -> Result<ImageTargets<Option<PathBuf>, Option<Vec<KittiObject>>>> {
    let root = root.as_ref();
    let split = if train { "training" } else { "testing" };
    let folder = if root.join(split).is_dir() {
        root.join(split)
    } else {
        root.join("Kitti/raw").join(split)
    };
    let labels = folder.join("label_2");
    if train {
        fs::read_dir(&labels)?;
    }
    let samples = entries(&folder.join("image_2"))?
        .into_iter()
        .filter(|path| has_extension(path, "png"))
        .map(|path| {
            let target = if train {
                let mut name = PathBuf::from(
                    path.file_name().ok_or_else(|| invalid("KITTI image has no filename"))?,
                );
                name.set_extension("txt");
                Some(labels.join(name))
            } else {
                None
            };
            Ok((path, target))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(ImageTargets::new(samples, |source| {
        let Some(path) = source else { return Ok(None) };
        let content = fs::read_to_string(path)?;
        let objects =
            content
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(|line| {
                    let [
                        class,
                        truncated,
                        occluded,
                        alpha,
                        x1,
                        y1,
                        x2,
                        y2,
                        h,
                        w,
                        l,
                        x,
                        y,
                        z,
                        rotation,
                    ] = fields(line, "KITTI object")?;
                    Ok(KittiObject {
                        class: class.to_owned(),
                        truncated: number(truncated, "KITTI truncation")?,
                        occluded: number(occluded, "KITTI occlusion")?,
                        alpha: number(alpha, "KITTI alpha")?,
                        bbox: numbers([x1, y1, x2, y2], "KITTI bbox")?,
                        dimensions: numbers([h, w, l], "KITTI dimensions")?,
                        location: numbers([x, y, z], "KITTI location")?,
                        rotation_y: number(rotation, "KITTI rotation")?,
                    })
                })
                .collect::<Result<Vec<_>>>()?;
        Ok(Some(objects))
    }))
}
