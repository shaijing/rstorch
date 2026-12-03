//! Inference preprocessing presets matching torchvision's model families.

use image::DynamicImage;
use rand::RngCore;
use rth::{Kind, Result, Tensor};

use super::{functional as f, InterpolationMode, Size, Transform};

const IMAGENET_MEAN: [f64; 3] = [0.485, 0.456, 0.406];
const IMAGENET_STD: [f64; 3] = [0.229, 0.224, 0.225];

fn float_image(input: &Tensor) -> Result<Tensor> {
    f::convert_image_dtype(input, Kind::Float)
}

fn float_decoded(input: &DynamicImage) -> Result<Tensor> {
    let tensor = f::pil_to_tensor(input)?;
    if tensor.f_kind()? == Kind::Int {
        // The decoded backend uses Int32 to store unsigned 16-bit samples.
        tensor.f_to_kind(Kind::Float)?.f_div_scalar(65535.0)
    } else {
        float_image(&tensor)
    }
}

fn normalize(input: &Tensor, mean: &[f64], std: &[f64]) -> Result<Tensor> {
    f::normalize(&float_image(input)?, mean, std)
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ObjectDetection;

impl Transform for ObjectDetection {
    fn apply_with_rng(&self, input: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        float_image(input)
    }
}

impl Transform<DynamicImage, Tensor> for ObjectDetection {
    fn apply_with_rng(&self, input: &DynamicImage, _: &mut dyn RngCore) -> Result<Tensor> {
        float_decoded(input)
    }
}

#[derive(Debug, Clone)]
pub struct ImageClassification {
    pub crop_size: [i64; 2],
    pub resize_size: Size,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub interpolation: InterpolationMode,
    pub antialias: bool,
}

impl ImageClassification {
    pub fn new(crop_size: i64) -> Self {
        Self {
            crop_size: [crop_size; 2],
            resize_size: Size::short_edge(256),
            mean: IMAGENET_MEAN.to_vec(),
            std: IMAGENET_STD.to_vec(),
            interpolation: InterpolationMode::Bilinear,
            antialias: true,
        }
    }
}

impl Transform for ImageClassification {
    fn apply_with_rng(&self, input: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        let [h, w] = self.crop_size;
        let resized = f::resize(input, self.resize_size, self.interpolation, self.antialias)?;
        normalize(&f::center_crop(&resized, h, w)?, &self.mean, &self.std)
    }
}

impl Transform<DynamicImage, Tensor> for ImageClassification {
    fn apply_with_rng(&self, input: &DynamicImage, _: &mut dyn RngCore) -> Result<Tensor> {
        let [h, w] = self.crop_size;
        let resized = f::pil::resize(input, self.resize_size, self.interpolation)?;
        let cropped = f::pil::center_crop(&resized, h, w)?;
        f::normalize(&float_decoded(&cropped)?, &self.mean, &self.std)
    }
}

#[derive(Debug, Clone)]
pub struct SemanticSegmentation {
    pub resize_size: Option<Size>,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub interpolation: InterpolationMode,
    pub antialias: bool,
}

impl SemanticSegmentation {
    pub fn new(resize_size: Option<Size>) -> Self {
        Self {
            resize_size,
            mean: IMAGENET_MEAN.to_vec(),
            std: IMAGENET_STD.to_vec(),
            interpolation: InterpolationMode::Bilinear,
            antialias: true,
        }
    }
}

impl Transform for SemanticSegmentation {
    fn apply_with_rng(&self, input: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        let resized;
        let input = if let Some(size) = self.resize_size {
            resized = f::resize(input, size, self.interpolation, self.antialias)?;
            &resized
        } else {
            input
        };
        normalize(input, &self.mean, &self.std)
    }
}

impl Transform<DynamicImage, Tensor> for SemanticSegmentation {
    fn apply_with_rng(&self, input: &DynamicImage, _: &mut dyn RngCore) -> Result<Tensor> {
        let resized;
        let input = if let Some(size) = self.resize_size {
            resized = f::pil::resize(input, size, self.interpolation)?;
            &resized
        } else {
            input
        };
        f::normalize(&float_decoded(input)?, &self.mean, &self.std)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct OpticalFlow;

impl Transform<(Tensor, Tensor)> for OpticalFlow {
    fn apply_with_rng(
        &self,
        input: &(Tensor, Tensor),
        _: &mut dyn RngCore,
    ) -> Result<(Tensor, Tensor)> {
        let preprocess = |img| normalize(img, &[0.5; 3], &[0.5; 3])?.f_contiguous();
        Ok((preprocess(&input.0)?, preprocess(&input.1)?))
    }
}

impl Transform<(DynamicImage, DynamicImage), (Tensor, Tensor)> for OpticalFlow {
    fn apply_with_rng(
        &self,
        input: &(DynamicImage, DynamicImage),
        rng: &mut dyn RngCore,
    ) -> Result<(Tensor, Tensor)> {
        let pair = (float_decoded(&input.0)?, float_decoded(&input.1)?);
        self.apply_with_rng(&pair, rng)
    }
}

#[derive(Debug, Clone)]
pub struct VideoClassification {
    pub crop_size: [i64; 2],
    pub resize_size: Size,
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
    pub interpolation: InterpolationMode,
}

impl VideoClassification {
    pub fn new(crop_size: [i64; 2], resize_size: Size) -> Self {
        Self {
            crop_size,
            resize_size,
            mean: vec![0.43216, 0.394666, 0.37645],
            std: vec![0.22803, 0.22145, 0.216989],
            interpolation: InterpolationMode::Bilinear,
        }
    }
}

impl Transform for VideoClassification {
    /// Accepts TCHW or BTCHW and returns CTHW or BCTHW.
    fn apply_with_rng(&self, input: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        if !matches!(input.dim(), 4 | 5) {
            return Err(f::invalid("video classification expects TCHW or BTCHW"));
        }
        let [h, w] = self.crop_size;
        let resized = f::resize(input, self.resize_size, self.interpolation, false)?;
        let cropped = f::center_crop(&resized, h, w)?;
        normalize(&cropped, &self.mean, &self.std)?.f_transpose(-4, -3)
    }
}
