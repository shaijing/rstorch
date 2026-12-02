//! Spatial resize layers.

use super::Module;
use crate::{Result, RthError, Tensor};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationMode {
    Nearest,
    NearestExact,
    Linear,
    Bilinear,
    Bicubic,
    Trilinear,
}

#[derive(Debug, Clone)]
pub enum ResizeShape {
    Size(Vec<i64>),
    Scale(Vec<f64>),
}

#[derive(Debug, Clone)]
pub struct Upsample {
    pub shape: ResizeShape,
    pub mode: InterpolationMode,
    pub align_corners: bool,
}

impl Upsample {
    pub fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        use InterpolationMode::*;
        let (size, scales, rank) = match &self.shape {
            ResizeShape::Size(size) => (Some(size.as_slice()), &[][..], size.len()),
            ResizeShape::Scale(scale) => (None, scale.as_slice(), scale.len()),
        };
        if input.dim() != rank + 2 {
            return Err(RthError::Shape(
                "upsample requires a batched input and one size or scale per spatial dimension"
                    .into(),
            ));
        }
        match (self.mode, rank) {
            (Nearest, 1) => input.f_upsample_nearest1d_vec(size, scales),
            (Nearest, 2) => input.f_upsample_nearest2d_vec(size, scales),
            (Nearest, 3) => input.f_upsample_nearest3d_vec(size, scales),
            (NearestExact, 1) => input.f_internal_upsample_nearest_exact1d_vec(size, scales),
            (NearestExact, 2) => input.f_internal_upsample_nearest_exact2d_vec(size, scales),
            (NearestExact, 3) => input.f_internal_upsample_nearest_exact3d_vec(size, scales),
            (Linear, 1) => input.f_upsample_linear1d_vec(size, self.align_corners, scales),
            (Bilinear, 2) => input.f_upsample_bilinear2d_vec(size, self.align_corners, scales),
            (Bicubic, 2) => input.f_upsample_bicubic2d_vec(size, self.align_corners, scales),
            (Trilinear, 3) => input.f_upsample_trilinear3d_vec(size, self.align_corners, scales),
            _ => Err(RthError::Shape("unsupported upsample mode for input rank".into())),
        }
    }
}

impl Module for Upsample {
    fn forward(&self, xs: &Tensor) -> Tensor {
        self.try_forward(xs).unwrap()
    }
}
