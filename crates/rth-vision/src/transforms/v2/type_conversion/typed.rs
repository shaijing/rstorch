use super::{
    f, to_image, DynamicImage, Result, Rgb, RngCore, Tensor, ToDtype, ToPilImage, Transform,
};
use crate::tv_tensors::{BoundingBoxes, Image, KeyPoints, Mask, Video};

/// Converts a decoded image directly to a typed CHW image tensor.
pub fn to_typed_image(img: &DynamicImage) -> Result<Image> {
    Image::new(to_image(img)?)
}

/// Wraps decoded images or tensors with image metadata.
#[derive(Debug, Default, Clone, Copy)]
pub struct ToTypedImage;

impl Transform<DynamicImage, Image> for ToTypedImage {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<Image> {
        to_typed_image(img)
    }
}

impl Transform<Tensor, Image> for ToTypedImage {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Image> {
        let tensor = if img.dim() == 2 { img.f_unsqueeze(0)? } else { img.shallow_clone() };
        Image::new(tensor)
    }
}

/// Returns the plain tensor underlying an image, video, mask, box or keypoint
/// value, sharing its storage and removing the vision metadata.
#[derive(Debug, Default, Clone, Copy)]
pub struct ToPureTensor;

impl Transform for ToPureTensor {
    fn apply_with_rng(&self, tensor: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        Ok(tensor.shallow_clone())
    }
}

macro_rules! pure_tensor {
    ($($vision_type:ty),+ $(,)?) => {$(
        impl Transform<$vision_type, Tensor> for ToPureTensor {
            fn apply_with_rng(&self, sample: &$vision_type, _: &mut dyn RngCore) -> Result<Tensor> {
                Ok(sample.tensor().shallow_clone())
            }
        }
    )+};
}

pure_tensor!(Image, Video, Mask, BoundingBoxes, KeyPoints);

macro_rules! convert_typed_image {
    ($($vision_type:ty),+ $(,)?) => {$(
        impl Transform<$vision_type> for ToDtype {
            fn apply_with_rng(&self, sample: &$vision_type, _: &mut dyn RngCore) -> Result<$vision_type> {
                <$vision_type>::new(f::to_dtype(sample.tensor(), self.dtype, self.scale)?)
            }
        }

        impl Transform<$vision_type> for Rgb {
            fn apply_with_rng(&self, sample: &$vision_type, _: &mut dyn RngCore) -> Result<$vision_type> {
                <$vision_type>::new(f::rgb(sample.tensor())?)
            }
        }
    )+};
}

convert_typed_image!(Image, Video);

impl Transform<Image, DynamicImage> for ToPilImage {
    fn apply_with_rng(&self, img: &Image, _: &mut dyn RngCore) -> Result<DynamicImage> {
        f::to_pil_image(img.tensor(), self.mode)
    }
}

impl Transform<crate::tv_tensors::Sample> for ToDtype {
    fn apply_with_rng(
        &self,
        sample: &crate::tv_tensors::Sample,
        _: &mut dyn RngCore,
    ) -> Result<crate::tv_tensors::Sample> {
        sample.map_image(|image| f::to_dtype(image, self.dtype, self.scale))
    }
}

impl Transform<crate::tv_tensors::Sample> for Rgb {
    fn apply_with_rng(
        &self,
        sample: &crate::tv_tensors::Sample,
        _: &mut dyn RngCore,
    ) -> Result<crate::tv_tensors::Sample> {
        sample.map_image(f::rgb)
    }
}
