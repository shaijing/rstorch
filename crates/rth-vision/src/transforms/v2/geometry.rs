use image::DynamicImage;
use rand::RngCore;
use rth::{Result, Tensor};

use crate::transforms::{functional as f, InterpolationMode, Size, Transform};

/// Resizes an image with v2 interpolation, including antialiased Lanczos.
pub fn resize(
    img: &Tensor,
    size: Size,
    mode: InterpolationMode,
    antialias: bool,
) -> Result<Tensor> {
    f::resize_v2(img, size, mode, antialias)
}

#[derive(Debug, Clone, Copy)]
pub struct Resize {
    pub size: Size,
    pub interpolation: InterpolationMode,
    pub antialias: bool,
}

impl Resize {
    pub fn new(size: Size) -> Self {
        Self { size, interpolation: InterpolationMode::Bilinear, antialias: true }
    }
}

impl Transform for Resize {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        resize(img, self.size, self.interpolation, self.antialias)
    }
}

impl Transform<DynamicImage> for Resize {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<DynamicImage> {
        f::pil::resize(img, self.size, self.interpolation)
    }
}
