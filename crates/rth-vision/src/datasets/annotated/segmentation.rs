use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

use rth::{Result, Tensor};
use serde_json::Value;

use super::{ImageTargets, detection::voc_paths, entries, invalid};
use crate::io::image;

/// Opens PASCAL VOC segmentation. Masks are HW integer tensors containing the
/// original PNG class indices, including ignore values.
pub fn voc_segmentation(
    root: impl AsRef<Path>,
    year: u16,
    split: &str,
) -> Result<ImageTargets<PathBuf, Tensor>> {
    Ok(ImageTargets::new(voc_paths(root.as_ref(), year, split, false)?, |path| mask_png(path)))
}

pub(in crate::datasets) fn mask_png(path: &Path) -> Result<Tensor> {
    let bad_png =
        |error: png::DecodingError| invalid(format!("invalid mask {}: {error}", path.display()));
    let decoder = png::Decoder::new(BufReader::new(File::open(path)?));
    let mut reader = decoder.read_info().map_err(bad_png)?;
    let size = reader.output_buffer_size().ok_or_else(|| invalid("PNG mask is too large"))?;
    let mut buffer = vec![0; size];
    let frame = reader.next_frame(&mut buffer).map_err(bad_png)?;
    if !matches!(frame.color_type, png::ColorType::Indexed | png::ColorType::Grayscale) {
        return Err(invalid(format!(
            "mask {} must contain palette indices or grayscale labels",
            path.display()
        )));
    }
    let width = frame.width as usize;
    let height = frame.height as usize;
    let labels: Vec<i64> = match frame.bit_depth {
        png::BitDepth::Eight => {
            buffer[..frame.buffer_size()].iter().map(|&value| i64::from(value)).collect()
        }
        png::BitDepth::Sixteen => buffer[..frame.buffer_size()]
            .chunks_exact(2)
            .map(|bytes| i64::from(u16::from_be_bytes([bytes[0], bytes[1]])))
            .collect(),
        depth => {
            let bits = depth as usize;
            let mask = (1 << bits) - 1;
            buffer[..frame.buffer_size()]
                .chunks_exact(frame.line_size)
                .flat_map(|row| {
                    (0..width).map(move |x| {
                        let bit = x * bits;
                        i64::from((row[bit / 8] >> (8 - bits - bit % 8)) & mask)
                    })
                })
                .collect()
        }
    };
    Tensor::f_from_slice(&labels)?.f_reshape([height as i64, width as i64])
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CityscapesMode {
    Fine,
    Coarse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CityscapesTargetType {
    Instance,
    Semantic,
    Polygon,
    Color,
}

#[derive(Debug)]
pub enum CityscapesTarget {
    /// HW tensor preserving 16-bit instance IDs.
    Instance(Tensor),
    /// HW tensor preserving class IDs.
    Semantic(Tensor),
    Polygon(Value),
    /// CHW RGB tensor.
    Color(Tensor),
}

/// Opens extracted Cityscapes using the original fine/coarse label layout.
/// Target values are returned in the requested order.
pub fn cityscapes(
    root: impl AsRef<Path>,
    split: &str,
    mode: CityscapesMode,
    targets: &[CityscapesTargetType],
) -> Result<ImageTargets<Vec<(PathBuf, CityscapesTargetType)>, Vec<CityscapesTarget>>> {
    let prefix = match mode {
        CityscapesMode::Fine if matches!(split, "train" | "val" | "test") => "gtFine",
        CityscapesMode::Coarse if matches!(split, "train" | "val" | "train_extra") => "gtCoarse",
        _ => return Err(invalid(format!("unsupported Cityscapes mode/split {mode:?}/{split}"))),
    };
    let root = root.as_ref();
    let image_dir = root.join("leftImg8bit").join(split);
    let target_dir = root.join(prefix).join(split);
    let mut samples = Vec::new();
    for city in entries(&image_dir)?.into_iter().filter(|entry| entry.is_dir()) {
        let city_name = city.file_name().ok_or_else(|| invalid("missing Cityscapes city name"))?;
        for image in entries(&city)? {
            let Some(stem) = image
                .file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_suffix("_leftImg8bit.png"))
            else {
                continue;
            };
            let source = targets
                .iter()
                .map(|&kind| {
                    let suffix = match kind {
                        CityscapesTargetType::Instance => "instanceIds.png",
                        CityscapesTargetType::Semantic => "labelIds.png",
                        CityscapesTargetType::Polygon => "polygons.json",
                        CityscapesTargetType::Color => "color.png",
                    };
                    (target_dir.join(city_name).join(format!("{stem}_{prefix}_{suffix}")), kind)
                })
                .collect();
            samples.push((image, source));
        }
    }
    Ok(ImageTargets::new(samples, |sources| {
        sources
            .iter()
            .map(|(path, kind)| match kind {
                CityscapesTargetType::Instance => Ok(CityscapesTarget::Instance(mask_png(path)?)),
                CityscapesTargetType::Semantic => Ok(CityscapesTarget::Semantic(mask_png(path)?)),
                CityscapesTargetType::Polygon => {
                    let parsed = serde_json::from_reader(BufReader::new(File::open(path)?))
                        .map_err(|error| {
                            invalid(format!(
                                "invalid Cityscapes polygon {}: {error}",
                                path.display()
                            ))
                        })?;
                    Ok(CityscapesTarget::Polygon(parsed))
                }
                CityscapesTargetType::Color => Ok(CityscapesTarget::Color(image::load(path)?)),
            })
            .collect()
    }))
}
