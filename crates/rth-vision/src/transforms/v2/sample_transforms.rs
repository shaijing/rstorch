use rand::RngCore;
use rth::Result;

use super::{
    CenterCrop, Pad, RandomAffine, RandomCrop, RandomHorizontalFlip, RandomPerspective,
    RandomResizedCrop, RandomRotation, RandomVerticalFlip, Resize, Transform,
};
use crate::transforms::transforms::probability;
use crate::tv_tensors::Sample;

impl Transform<Sample> for Resize {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        input.resize(self.size, self.interpolation, self.antialias)
    }
}

impl Transform<Sample> for CenterCrop {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        input.center_crop(self.height, self.width)
    }
}

impl Transform<Sample> for Pad {
    fn apply_with_rng(&self, input: &Sample, _: &mut dyn RngCore) -> Result<Sample> {
        input.pad(self.padding, self.mode)
    }
}

impl Transform<Sample> for RandomHorizontalFlip {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
        if probability(self.p, rng)? {
            input.horizontal_flip()
        } else {
            Ok(input.shallow_clone())
        }
    }
}

impl Transform<Sample> for RandomVerticalFlip {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
        if probability(self.p, rng)? {
            input.vertical_flip()
        } else {
            Ok(input.shallow_clone())
        }
    }
}

impl Transform<Sample> for RandomCrop {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
        let mut input = if self.padding == [0; 4] {
            input.shallow_clone()
        } else {
            input.pad(self.padding, self.mode)?
        };
        let [h, w] = input.canvas_size();
        let needed = self.pad_needed(h, w)?;
        if needed != [0; 4] {
            input = input.pad(needed, self.mode)?;
        }
        let [h, w] = input.canvas_size();
        let [top, left] = self.origin(h, w, rng)?;
        input.crop(top, left, self.height, self.width)
    }
}

impl Transform<Sample> for RandomResizedCrop {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
        let [h, w] = input.canvas_size();
        let [top, left, h, w] = self.region(h, w, rng)?;
        input.crop(top, left, h, w)?.resize(self.size, self.interpolation, self.antialias)
    }
}

impl Transform<Sample> for RandomRotation {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
        input.rotate(
            self.angle(rng)?,
            self.interpolation,
            self.expand,
            self.center,
            self.fill.as_deref(),
        )
    }
}

impl Transform<Sample> for RandomAffine {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
        let [h, w] = input.canvas_size();
        input.affine(self.parameters(h, w, rng)?, self.interpolation, self.fill.as_deref())
    }
}

impl Transform<Sample> for RandomPerspective {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
        let [h, w] = input.canvas_size();
        let Some((start, end)) = self.parameters(h, w, rng)? else {
            return Ok(input.shallow_clone());
        };
        input.perspective(start, end, self.interpolation, self.fill.as_deref())
    }
}

macro_rules! image_only_transforms {
    ($($name:ident),+ $(,)?) => {
        $(
            impl Transform<Sample> for super::$name {
                fn apply_with_rng(&self, input: &Sample, rng: &mut dyn RngCore) -> Result<Sample> {
                    input.map_image(|image| self.apply_with_rng(image, rng))
                }
            }
        )+
    };
}

image_only_transforms!(
    Normalize,
    Grayscale,
    RandomGrayscale,
    ColorJitter,
    GaussianBlur,
    RandomErasing,
    RandomChannelPermutation,
    RandomPhotometricDistort,
    GaussianNoise,
    LinearTransformation,
    Jpeg,
    RandomInvert,
    RandomPosterize,
    RandomSolarize,
    RandomAdjustSharpness,
    RandomAutocontrast,
    RandomEqualize,
);

macro_rules! typed_spatial_transforms {
    ($($name:ident),+ $(,)?) => {
        $(
            impl Transform<crate::tv_tensors::Image> for super::$name {
                fn apply_with_rng(&self, input: &crate::tv_tensors::Image, rng: &mut dyn RngCore) -> Result<crate::tv_tensors::Image> {
                    crate::tv_tensors::Image::new(self.apply_with_rng(input.tensor(), rng)?)
                }
            }

            impl Transform<crate::tv_tensors::Video> for super::$name {
                fn apply_with_rng(&self, input: &crate::tv_tensors::Video, rng: &mut dyn RngCore) -> Result<crate::tv_tensors::Video> {
                    crate::tv_tensors::Video::new(self.apply_with_rng(input.tensor(), rng)?)
                }
            }
        )+
    };
}

typed_spatial_transforms!(
    Resize,
    CenterCrop,
    Pad,
    RandomHorizontalFlip,
    RandomVerticalFlip,
    RandomCrop,
    RandomResizedCrop,
    RandomRotation,
    RandomAffine,
    RandomPerspective,
    Normalize,
);
