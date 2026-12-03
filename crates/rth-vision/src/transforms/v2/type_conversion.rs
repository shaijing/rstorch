use image::DynamicImage;
use rand::RngCore;
use rth::{Kind, Result, Tensor};

use crate::transforms::{functional as f, Transform};

/// Converts a decoded image to CHW without scaling its values.
pub fn to_image(img: &DynamicImage) -> Result<Tensor> {
    f::pil_to_tensor(img)?.f_contiguous()
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ToImage;

impl Transform<DynamicImage, Tensor> for ToImage {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<Tensor> {
        to_image(img)
    }
}

impl Transform for ToImage {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::dimensions(img)?;
        Ok(img.shallow_clone())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ToDtype {
    pub dtype: Kind,
    pub scale: bool,
}

impl ToDtype {
    pub fn new(dtype: Kind, scale: bool) -> Self {
        Self { dtype, scale }
    }
}

impl Transform for ToDtype {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::to_dtype(img, self.dtype, self.scale)
    }
}
