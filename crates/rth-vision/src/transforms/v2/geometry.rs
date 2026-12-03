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

/// Crops a rectangle and resizes it with v2 interpolation.
pub fn resized_crop(
    img: &Tensor,
    top: i64,
    left: i64,
    height: i64,
    width: i64,
    size: Size,
    mode: InterpolationMode,
    antialias: bool,
) -> Result<Tensor> {
    resize(&f::crop(img, top, left, height, width)?, size, mode, antialias)
}

#[derive(Debug, Clone, Copy)]
pub struct RandomResizedCrop {
    pub size: Size,
    pub scale: [f64; 2],
    pub ratio: [f64; 2],
    pub interpolation: InterpolationMode,
    pub antialias: bool,
}

impl RandomResizedCrop {
    pub fn new(height: i64, width: i64) -> Self {
        let base = crate::transforms::RandomResizedCrop::new(height, width);
        Self {
            size: base.size,
            scale: base.scale,
            ratio: base.ratio,
            interpolation: base.interpolation,
            antialias: base.antialias,
        }
    }

    pub(super) fn region(
        &self,
        height: i64,
        width: i64,
        rng: &mut dyn RngCore,
    ) -> Result<[i64; 4]> {
        crate::transforms::RandomResizedCrop {
            size: self.size,
            scale: self.scale,
            ratio: self.ratio,
            interpolation: self.interpolation,
            antialias: self.antialias,
        }
        .region(height, width, rng)
    }
}

impl Transform for RandomResizedCrop {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let [_, h, w] = f::dimensions(img)?;
        let [top, left, h, w] = self.region(h, w, rng)?;
        resized_crop(img, top, left, h, w, self.size, self.interpolation, self.antialias)
    }
}

impl Transform<DynamicImage> for RandomResizedCrop {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        let [top, left, h, w] = self.region(img.height().into(), img.width().into(), rng)?;
        let img = f::pil::crop(img, top, left, h, w)?;
        f::pil::resize(&img, self.size, self.interpolation)
    }
}
