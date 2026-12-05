//! Dataset adapters usable with `datasets::data::DatasetExt::map`.

use rth::{Result, Tensor};

use crate::datasets::annotated::{
    CityscapesTarget, CocoObject, KittiObject, VocAnnotation, WiderFaceObject,
};
use crate::datasets::classification::PetAnnotationValue;
use crate::tv_tensors::{BoundingBoxes, BoxFormat, Image, KeyPoints, Mask, Sample, invalid};

/// Wraps person keypoints and COCO detection boxes, with COCO category IDs as
/// the labels. Instance masks in polygon or RLE form are decoded when present.
pub fn coco_sample((image, annotations): (Tensor, Vec<CocoObject>)) -> Result<Sample> {
    let image = Image::new(image)?;
    let [h, w] = image.canvas_size();
    let n = annotations.len() as i64;
    let boxes: Vec<f64> = annotations.iter().flat_map(|row| row.bbox).collect();
    let labels = annotations
        .iter()
        .map(|row| {
            i64::try_from(row.category_id).map_err(|_| invalid("COCO category ID out of range"))
        })
        .collect::<Result<Vec<_>>>()?;
    let mut sample = Sample::new(image)
        .with_boxes(BoundingBoxes::new(
            Tensor::f_from_slice(&boxes)?.f_reshape([n, 4])?,
            BoxFormat::Xywh,
            [h, w],
        )?)?
        .with_labels(Tensor::f_from_slice(&labels)?)?;
    if let Some(count) = annotations
        .iter()
        .find_map(|row| row.keypoints.as_ref().filter(|points| !points.is_empty()).map(Vec::len))
    {
        if count % 3 != 0 {
            return Err(invalid("COCO keypoints require XYV triplets"));
        }
        let mut xy = Vec::new();
        let mut visibility = Vec::new();
        for row in &annotations {
            if let Some(values) = row.keypoints.as_ref().filter(|points| !points.is_empty()) {
                if values.len() != count {
                    return Err(invalid("inconsistent COCO keypoint count"));
                }
                for point in values.chunks_exact(3) {
                    xy.extend_from_slice(&point[..2]);
                    visibility.push(point[2]);
                }
            } else {
                xy.resize(xy.len() + count / 3 * 2, 0.0);
                visibility.resize(visibility.len() + count / 3, 0.0);
            }
        }
        let count = (count / 3) as i64;
        sample = sample
            .with_keypoints(KeyPoints::new(
                Tensor::f_from_slice(&xy)?.f_reshape([n, count, 2])?,
                [h, w],
            )?)?
            .with_visibility(Tensor::f_from_slice(&visibility)?.f_reshape([n, count])?)?;
    }
    if annotations.iter().any(|row| row.segmentation.is_some()) {
        let rows = annotations
            .iter()
            .map(|row| coco_mask(row.segmentation.as_ref(), h, w))
            .collect::<Result<Vec<_>>>()?;
        sample = sample.with_masks(Mask::new(Tensor::f_stack(&rows, 0)?)?)?;
    }
    Ok(sample)
}

/// Converts a PASCAL VOC detection sample with the standard 1-based class IDs.
pub fn voc_sample((image, target): (Tensor, VocAnnotation)) -> Result<Sample> {
    const CLASSES: [&str; 20] = [
        "aeroplane",
        "bicycle",
        "bird",
        "boat",
        "bottle",
        "bus",
        "car",
        "cat",
        "chair",
        "cow",
        "diningtable",
        "dog",
        "horse",
        "motorbike",
        "person",
        "pottedplant",
        "sheep",
        "sofa",
        "train",
        "tvmonitor",
    ];
    let rows = target
        .objects
        .into_iter()
        .map(|row| {
            let label = class_id(&CLASSES, &row.name)? + 1;
            let bounds = row.bndbox;
            Ok(([bounds.xmin, bounds.ymin, bounds.xmax, bounds.ymax], label))
        })
        .collect::<Result<Vec<_>>>()?;
    detection_sample(image, rows, BoxFormat::Xyxy)
}

/// Converts KITTI detections with labels in the documented order, starting at
/// zero: Car, Van, Truck, Pedestrian, Person_sitting, Cyclist, Tram, Misc, DontCare.
pub fn kitti_sample((image, rows): (Tensor, Option<Vec<KittiObject>>)) -> Result<Sample> {
    const CLASSES: [&str; 9] = [
        "Car",
        "Van",
        "Truck",
        "Pedestrian",
        "Person_sitting",
        "Cyclist",
        "Tram",
        "Misc",
        "DontCare",
    ];
    let Some(rows) = rows else {
        return Ok(Sample::new(Image::new(image)?));
    };
    let rows = rows
        .into_iter()
        .map(|row| Ok((row.bbox, class_id(&CLASSES, &row.class)?)))
        .collect::<Result<Vec<_>>>()?;
    detection_sample(image, rows, BoxFormat::Xyxy)
}

pub fn wider_face_sample((image, rows): (Tensor, Option<Vec<WiderFaceObject>>)) -> Result<Sample> {
    let Some(rows) = rows else {
        return Ok(Sample::new(Image::new(image)?));
    };
    detection_sample(
        image,
        rows.into_iter().map(|row| (row.bbox.map(|value| value as f64), 1)).collect(),
        BoxFormat::Xywh,
    )
}

/// Wraps a per-pixel semantic target, such as a PASCAL VOC class-index image.
pub fn segmentation_sample((image, target): (Tensor, Tensor)) -> Result<Sample> {
    Sample::new(Image::new(image)?).with_semantic_mask(Mask::new(target)?)
}

/// Selects the Cityscapes label-ID map for joint semantic transforms.
pub fn cityscapes_semantic_sample(
    (image, targets): (Tensor, Vec<CityscapesTarget>),
) -> Result<Sample> {
    cityscapes_id_sample(image, targets, false)
}

/// Selects the Cityscapes instance-ID map, preserving its original 16-bit IDs.
pub fn cityscapes_instance_sample(
    (image, targets): (Tensor, Vec<CityscapesTarget>),
) -> Result<Sample> {
    cityscapes_id_sample(image, targets, true)
}

fn cityscapes_id_sample(
    image: Tensor,
    targets: Vec<CityscapesTarget>,
    instance: bool,
) -> Result<Sample> {
    let mask = targets
        .into_iter()
        .find_map(|target| match target {
            CityscapesTarget::Instance(mask) if instance => Some(mask),
            CityscapesTarget::Semantic(mask) if !instance => Some(mask),
            _ => None,
        })
        .ok_or_else(|| invalid("the requested Cityscapes ID map is missing"))?;
    segmentation_sample((image, mask))
}

/// Selects the Oxford-IIIT Pet trimap for joint image and mask transforms.
pub fn oxford_trimap_sample((image, targets): (Tensor, Vec<PetAnnotationValue>)) -> Result<Sample> {
    let mask = targets
        .into_iter()
        .find_map(|target| match target {
            PetAnnotationValue::Segmentation(mask) => Some(mask),
            _ => None,
        })
        .ok_or_else(|| invalid("Oxford-IIIT Pet trimap target is missing"))?;
    segmentation_sample((image, mask))
}

fn detection_sample(
    image: Tensor,
    rows: Vec<([f64; 4], i64)>,
    format: BoxFormat,
) -> Result<Sample> {
    let image = Image::new(image)?;
    let canvas = image.canvas_size();
    let count = rows.len() as i64;
    let mut boxes = Vec::new();
    let mut labels = Vec::new();
    for (bbox, label) in rows {
        boxes.extend_from_slice(&bbox);
        labels.push(label);
    }
    Sample::new(image)
        .with_boxes(BoundingBoxes::new(
            Tensor::f_from_slice(&boxes)?.f_reshape([count, 4])?,
            format,
            canvas,
        )?)?
        .with_labels(Tensor::f_from_slice(&labels)?)
}

fn class_id(names: &[&str], class: &str) -> Result<i64> {
    names
        .iter()
        .position(|&name| name == class)
        .map(|index| index as i64)
        .ok_or_else(|| invalid("unknown detection category"))
}

fn coco_mask(segmentation: Option<&serde_json::Value>, height: i64, width: i64) -> Result<Tensor> {
    let length = usize::try_from(height)
        .ok()
        .and_then(|h| usize::try_from(width).ok().and_then(|w| h.checked_mul(w)))
        .ok_or_else(|| invalid("COCO mask size overflow"))?;
    let mut mask = vec![0u8; length];
    if let Some(segmentation) = segmentation.filter(|value| !value.is_null()) {
        if let Some(polygons) = segmentation.as_array() {
            for polygon in polygons {
                rasterize_polygon(&mut mask, polygon, height as usize, width as usize)?;
            }
        } else {
            let [h, w] = [height as usize, width as usize];
            let size = segmentation
                .get("size")
                .and_then(serde_json::Value::as_array)
                .ok_or_else(|| invalid("COCO RLE requires a size"))?;
            if size.len() != 2
                || size[0].as_i64() != Some(height)
                || size[1].as_i64() != Some(width)
            {
                return Err(invalid("COCO RLE size differs from image size"));
            }
            let counts =
                segmentation.get("counts").ok_or_else(|| invalid("COCO RLE counts are missing"))?;
            let counts = if let Some(values) = counts.as_array() {
                values
                    .iter()
                    .map(|value| {
                        value
                            .as_u64()
                            .and_then(|value| usize::try_from(value).ok())
                            .ok_or_else(|| invalid("invalid COCO RLE count"))
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                decode_counts(counts.as_str().ok_or_else(|| invalid("invalid COCO RLE counts"))?)?
            };
            let mut start = 0usize;
            for (index, count) in counts.into_iter().enumerate() {
                let end = start
                    .checked_add(count)
                    .filter(|&end| end <= length)
                    .ok_or_else(|| invalid("COCO RLE exceeds mask size"))?;
                if index % 2 == 1 {
                    for point in start..end {
                        mask[(point % h) * w + point / h] = 1;
                    }
                }
                start = end;
            }
            if start != length {
                return Err(invalid("COCO RLE does not fill the mask"));
            }
        }
    }
    Tensor::f_from_slice(&mask)?.f_reshape([height, width])
}

fn decode_counts(encoded: &str) -> Result<Vec<usize>> {
    let mut bytes = encoded.bytes();
    let mut counts = Vec::<usize>::new();
    while let Some(mut code) = bytes.next() {
        let mut value = 0i64;
        let mut shift = 0;
        loop {
            code = code
                .checked_sub(48)
                .filter(|&code| code <= 63)
                .ok_or_else(|| invalid("invalid COCO RLE character"))?;
            if shift >= 60 {
                return Err(invalid("COCO RLE count overflow"));
            }
            value |= i64::from(code & 31) << shift;
            shift += 5;
            if code & 32 == 0 {
                if code & 16 != 0 {
                    value |= -1i64 << shift;
                }
                break;
            }
            code = bytes.next().ok_or_else(|| invalid("truncated COCO RLE"))?;
        }
        if counts.len() > 2 {
            let previous = i64::try_from(counts[counts.len() - 2])
                .map_err(|_| invalid("COCO RLE count overflow"))?;
            value =
                value.checked_add(previous).ok_or_else(|| invalid("COCO RLE count overflow"))?;
        }
        counts.push(usize::try_from(value).map_err(|_| invalid("invalid COCO RLE count"))?);
    }
    Ok(counts)
}

fn rasterize_polygon(
    mask: &mut [u8],
    polygon: &serde_json::Value,
    h: usize,
    w: usize,
) -> Result<()> {
    let values = polygon.as_array().ok_or_else(|| invalid("invalid COCO polygon"))?;
    if values.len() < 6 || values.len() % 2 != 0 {
        return Err(invalid("COCO polygon requires at least three XY pairs"));
    }
    let coord = |value: &serde_json::Value| {
        value
            .as_f64()
            .filter(|value| value.is_finite())
            .ok_or_else(|| invalid("invalid COCO polygon coordinate"))
    };
    let points = values
        .chunks_exact(2)
        .map(|p| Ok([coord(&p[0])?, coord(&p[1])?]))
        .collect::<Result<Vec<_>>>()?;
    for (row, pixels) in mask.chunks_exact_mut(w).take(h).enumerate() {
        let y = row as f64 + 0.5;
        let mut intersections: Vec<_> = points
            .iter()
            .zip(points.iter().cycle().skip(1))
            .filter_map(|(&[x0, y0], &[x1, y1])| {
                ((y0 > y) != (y1 > y)).then(|| x0 + (y - y0) * (x1 - x0) / (y1 - y0))
            })
            .collect();
        intersections.sort_unstable_by(f64::total_cmp);
        for span in intersections.chunks_exact(2) {
            let left = ((span[0] - 0.5).ceil() as usize).min(w);
            let right = ((span[1] - 0.5).ceil() as usize).min(w);
            pixels[left..right].fill(1);
        }
    }
    Ok(())
}
