//! Bounding box and keypoint metadata transforms.

use rand::RngCore;
use rth::{Result, Tensor};

use super::Transform;
use crate::tv_tensors::{BoundingBoxes, BoxFormat, ClampingMode, KeyPoints, Sample};

pub fn convert_bounding_box_format(
    input: &BoundingBoxes,
    format: BoxFormat,
) -> Result<BoundingBoxes> {
    input.convert(format)
}

pub fn clamp_bounding_boxes(input: &BoundingBoxes) -> Result<BoundingBoxes> {
    input.clamp()
}

pub fn clamp_key_points(input: &KeyPoints) -> Result<KeyPoints> {
    input.clamp()
}

pub fn sanitize_bounding_boxes(
    input: &BoundingBoxes,
    min_size: f64,
    min_area: f64,
) -> Result<(BoundingBoxes, Tensor)> {
    input.sanitize(min_size, min_area)
}

pub fn sanitize_key_points(input: &KeyPoints) -> Result<(KeyPoints, Tensor)> {
    input.sanitize()
}

#[derive(Debug, Clone, Copy)]
pub struct ConvertBoundingBoxFormat(pub BoxFormat);

impl Transform<BoundingBoxes> for ConvertBoundingBoxFormat {
    fn apply_with_rng(&self, input: &BoundingBoxes, _: &mut dyn RngCore) -> Result<BoundingBoxes> {
        convert_bounding_box_format(input, self.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SetClampingMode(pub ClampingMode);

impl Transform<BoundingBoxes> for SetClampingMode {
    fn apply_with_rng(&self, input: &BoundingBoxes, _: &mut dyn RngCore) -> Result<BoundingBoxes> {
        Ok(input.shallow_clone().with_clamping_mode(self.0))
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ClampBoundingBoxes;

impl Transform<BoundingBoxes> for ClampBoundingBoxes {
    fn apply_with_rng(&self, input: &BoundingBoxes, _: &mut dyn RngCore) -> Result<BoundingBoxes> {
        clamp_bounding_boxes(input)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ClampKeyPoints;

impl Transform<KeyPoints> for ClampKeyPoints {
    fn apply_with_rng(&self, input: &KeyPoints, _: &mut dyn RngCore) -> Result<KeyPoints> {
        clamp_key_points(input)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SanitizeBoundingBoxes {
    pub min_size: f64,
    pub min_area: f64,
}

impl Default for SanitizeBoundingBoxes {
    fn default() -> Self {
        Self { min_size: 1.0, min_area: 1.0 }
    }
}

impl Transform<BoundingBoxes> for SanitizeBoundingBoxes {
    fn apply_with_rng(&self, input: &BoundingBoxes, _: &mut dyn RngCore) -> Result<BoundingBoxes> {
        Ok(sanitize_bounding_boxes(input, self.min_size, self.min_area)?.0)
    }
}

impl Transform<Sample> for SanitizeBoundingBoxes {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        let Some(boxes) = input.boxes() else { return Ok(input.shallow_clone()) };
        let valid = boxes.valid_mask(self.min_size, self.min_area)?;
        input.select_instances(&valid.f_nonzero()?.f_squeeze_dim(1)?)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SanitizeKeyPoints;

impl Transform<KeyPoints> for SanitizeKeyPoints {
    fn apply_with_rng(&self, input: &KeyPoints, _: &mut dyn RngCore) -> Result<KeyPoints> {
        Ok(sanitize_key_points(input)?.0)
    }
}

impl Transform<Sample> for SanitizeKeyPoints {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        let Some(valid) = input.valid_keypoint_instances()? else {
            return Ok(input.shallow_clone());
        };
        input.select_instances(&valid.f_nonzero()?.f_squeeze_dim(1)?)
    }
}

impl Transform<Sample> for ConvertBoundingBoxFormat {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        let output = input.shallow_clone();
        if let Some(boxes) = input.boxes() {
            output.with_boxes(convert_bounding_box_format(boxes, self.0)?)
        } else {
            Ok(output)
        }
    }
}

impl Transform<Sample> for SetClampingMode {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        let output = input.shallow_clone();
        if let Some(boxes) = input.boxes() {
            output.with_boxes(boxes.shallow_clone().with_clamping_mode(self.0))
        } else {
            Ok(output)
        }
    }
}

impl Transform<Sample> for ClampBoundingBoxes {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        let Some(boxes) = input.boxes() else { return Ok(input.shallow_clone()) };
        input.clamp_boxes(boxes.clamping_mode())
    }
}

impl Transform<Sample> for ClampKeyPoints {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        input.clamp_keypoints()
    }
}
