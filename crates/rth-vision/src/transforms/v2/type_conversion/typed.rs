use super::{
    f, to_image, DynamicImage, Result, Rgb, RngCore, Tensor, ToDtype, ToPilImage, Transform,
};
use crate::tv_tensors::{BoundingBoxes, Image, KeyPoints, Mask, Video};

/// Converts a decoded image directly to a typed CHW image tensor.
pub fn to_typed_image(img: &(impl f::PillowSource + ?Sized)) -> Result<Image> {
    let tensor = to_image(img)?;
    if img.is_unsigned_16bit() {
        Image::from_unsigned16(tensor)
    } else {
        Image::new(tensor)
    }
}

/// Wraps decoded images or tensors with image metadata.
#[derive(Debug, Default, Clone, Copy)]
pub struct ToTypedImage;

impl<T: f::PillowSource> Transform<T, Image> for ToTypedImage {
    fn apply_with_rng(&self, img: &T, _: &mut dyn RngCore) -> Result<Image> {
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

convert_typed_image!(Video);

fn convert_image_dtype(image: &Image, dtype: rth::Kind, scale: bool) -> Result<Tensor> {
    if image.is_unsigned_16bit() {
        f::to_unsigned16_dtype(image.tensor(), dtype, scale)
    } else {
        f::to_dtype(image.tensor(), dtype, scale)
    }
}

impl Transform<Image> for ToDtype {
    fn apply_with_rng(&self, image: &Image, _: &mut dyn RngCore) -> Result<Image> {
        image.with_tensor(convert_image_dtype(image, self.dtype, self.scale)?)
    }
}

impl Transform<Image> for Rgb {
    fn apply_with_rng(&self, image: &Image, _: &mut dyn RngCore) -> Result<Image> {
        image.with_tensor(f::rgb(image.tensor())?)
    }
}

impl Transform<Image, f::PillowImage> for super::ToPillowImage<'_> {
    fn apply_with_rng(&self, img: &Image, _: &mut dyn RngCore) -> Result<f::PillowImage> {
        f::to_pillow_image(img.tensor(), self.mode)
    }
}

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
        sample.map_image(|_| convert_image_dtype(sample.image(), self.dtype, self.scale))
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
