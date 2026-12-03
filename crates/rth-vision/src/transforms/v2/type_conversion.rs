use image::DynamicImage;
use rand::RngCore;
use rth::{Kind, Result, Tensor};

use crate::transforms::{functional as f, Transform};

/// Converts a decoded image to CHW without scaling its values.
pub fn to_image(img: &(impl f::PillowSource + ?Sized)) -> Result<Tensor> {
    f::pil_to_tensor(img)?.f_contiguous()
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ToImage;

impl<T: f::PillowSource> Transform<T, Tensor> for ToImage {
    fn apply_with_rng(&self, img: &T, _: &mut dyn RngCore) -> Result<Tensor> {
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

impl<T: f::PillowSource> Transform<T, Tensor> for ToDtype {
    fn apply_with_rng(&self, img: &T, _: &mut dyn RngCore) -> Result<Tensor> {
        f::to_decoded_dtype(img, self.dtype, self.scale)
    }
}

/// Converts a tensor to the selected Pillow mode, including indexed and grayscale modes.
#[derive(Debug, Clone, Copy)]
pub struct ToPillowImage<'a> {
    pub mode: f::PillowMode<'a>,
}

impl Transform<Tensor, f::PillowImage> for ToPillowImage<'_> {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<f::PillowImage> {
        f::to_pillow_image(img, self.mode)
    }
}

/// Converts a single image tensor to an owned decoded image.
#[derive(Debug, Default, Clone, Copy)]
pub struct ToPilImage {
    pub mode: Option<f::PilImageMode>,
}

impl ToPilImage {
    pub const fn new(mode: f::PilImageMode) -> Self {
        Self { mode: Some(mode) }
    }
}

impl Transform<Tensor, DynamicImage> for ToPilImage {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<DynamicImage> {
        f::to_pil_image(img, self.mode)
    }
}

pub use ToPilImage as ToPILImage;

/// Converts an image to RGB, retaining the sample dtype and removing alpha.
#[derive(Debug, Default, Clone, Copy)]
pub struct Rgb;

impl Transform for Rgb {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::rgb(img)
    }
}

impl Transform<DynamicImage> for Rgb {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<DynamicImage> {
        Ok(f::pil::rgb(img))
    }
}

pub use Rgb as RGB;

mod typed;
pub use typed::{to_typed_image, ToPureTensor, ToTypedImage};
