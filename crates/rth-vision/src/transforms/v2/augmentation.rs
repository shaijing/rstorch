use std::sync::Mutex;

use image::{ColorType, DynamicImage, codecs::jpeg::JpegEncoder};
use rand::{Rng, RngCore, distributions::Open01, seq::SliceRandom};
use rth::{Device, Kind, Result, RthError, Tensor};

use crate::{
    datasets::data::collate_tensor_pair,
    transforms::{ImageClone, Transform, functional as f},
};

fn probability(p: f64) -> Result<()> {
    if !(0.0..=1.0).contains(&p) {
        return Err(f::invalid("probability must be in [0, 1]"));
    }
    Ok(())
}

/// Samples one transform, optionally with relative weights.
pub struct RandomChoice<T = Tensor, U = T> {
    transforms: Vec<Box<dyn Transform<T, U>>>,
    weights: Option<rand::distributions::WeightedIndex<f64>>,
}

impl<T, U> RandomChoice<T, U> {
    pub fn new(
        transforms: Vec<Box<dyn Transform<T, U>>>,
        weights: Option<Vec<f64>>,
    ) -> Result<Self> {
        if transforms.is_empty()
            || weights.as_ref().is_some_and(|w| {
                w.len() != transforms.len()
                    || w.iter().any(|p| !p.is_finite())
                    || !w.iter().sum::<f64>().is_finite()
            })
        {
            return Err(f::invalid(
                "random choice needs a nonempty transform list and matching finite weights",
            ));
        }
        let weights =
            weights.map(rand::distributions::WeightedIndex::new).transpose().map_err(|_| {
                f::invalid("random choice weights must be nonnegative and have a positive sum")
            })?;
        Ok(Self { transforms, weights })
    }
}

impl<T, U> Transform<T, U> for RandomChoice<T, U> {
    fn apply_with_rng(&self, input: &T, rng: &mut dyn RngCore) -> Result<U> {
        use rand::distributions::Distribution;
        let i = match &self.weights {
            Some(weights) => weights.sample(rng),
            None => rng.gen_range(0..self.transforms.len()),
        };
        self.transforms[i].apply_with_rng(input, rng)
    }
}

/// Applies all transforms once in a randomly selected order.
pub struct RandomOrder<T = Tensor>(pub Vec<Box<dyn Transform<T>>>);

impl<T: ImageClone> Transform<T> for RandomOrder<T> {
    fn apply_with_rng(&self, input: &T, rng: &mut dyn RngCore) -> Result<T> {
        let mut ordered: Vec<_> = self.0.iter().collect();
        ordered.shuffle(rng);
        ordered
            .into_iter()
            .try_fold(input.clone_image(), |value, transform| transform.apply_with_rng(&value, rng))
    }
}

macro_rules! random_color {
    ($name:ident, $function:ident, $decoded:path $(, $arg:ident: $ty:ty)?) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            pub p: f64,
            $(pub $arg: $ty,)?
        }

        impl $name {
            pub fn new(p: f64 $(, $arg: $ty)?) -> Self {
                Self { p $(, $arg)? }
            }
        }

        impl Transform for $name {
            fn apply_with_rng(&self, input: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
                probability(self.p)?;
                if rng.gen_bool(self.p) {
                    f::$function(input $(, self.$arg)?)
                } else {
                    Ok(input.shallow_clone())
                }
            }
        }

        impl Transform<DynamicImage> for $name {
            fn apply_with_rng(&self, input: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
                probability(self.p)?;
                if rng.gen_bool(self.p) {
                    $decoded(input $(, self.$arg)?)
                } else {
                    Ok(input.clone())
                }
            }
        }
    };
}

fn solarize_decoded(input: &DynamicImage, threshold: f64) -> Result<DynamicImage> {
    if !threshold.is_finite() || threshold > 255.0 {
        return Err(f::invalid("solarize threshold must be finite and no greater than 255"));
    }
    f::pil::solarize(input, threshold.ceil().max(0.0) as u16)
}

random_color!(RandomInvert, invert, f::pil::invert);
random_color!(RandomPosterize, posterize, f::pil::posterize, bits: u8);
random_color!(RandomSolarize, solarize, solarize_decoded, threshold: f64);
random_color!(RandomAdjustSharpness, adjust_sharpness, f::pil::adjust_sharpness, sharpness_factor: f64);
random_color!(RandomAutocontrast, autocontrast, f::pil::autocontrast);
random_color!(RandomEqualize, equalize, f::pil::equalize);

#[derive(Debug, Default, Clone, Copy)]
pub struct RandomChannelPermutation;

fn permute_channels(input: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
    let [channels, _, _] = f::dimensions(input)?;
    let mut order = (0..channels).collect::<Vec<_>>();
    order.shuffle(rng);
    input.f_index_select(-3, &Tensor::f_from_slice(&order)?.f_to_device(input.device())?)
}

impl Transform for RandomChannelPermutation {
    fn apply_with_rng(&self, input: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        permute_channels(input, rng)
    }
}

impl Transform<DynamicImage> for RandomChannelPermutation {
    fn apply_with_rng(&self, input: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        let tensor = f::pil_to_tensor(input)?;
        f::to_pil_image(&permute_channels(&tensor, rng)?, None)
    }
}

/// Photometric distortion as used by SSD.
#[derive(Debug, Clone, Copy)]
pub struct RandomPhotometricDistort {
    pub brightness: [f64; 2],
    pub contrast: [f64; 2],
    pub saturation: [f64; 2],
    pub hue: [f64; 2],
    pub p: f64,
}

impl Default for RandomPhotometricDistort {
    fn default() -> Self {
        Self {
            brightness: [0.875, 1.125],
            contrast: [0.5, 1.5],
            saturation: [0.5, 1.5],
            hue: [-0.05, 0.05],
            p: 0.5,
        }
    }
}

trait PhotometricInput: ImageClone + Sized
where
    RandomChannelPermutation: Transform<Self>,
{
    fn adjust_brightness(&self, factor: f64) -> Result<Self>;
    fn adjust_contrast(&self, factor: f64) -> Result<Self>;
    fn adjust_saturation(&self, factor: f64) -> Result<Self>;
    fn adjust_hue(&self, factor: f64) -> Result<Self>;
}

macro_rules! photometric_backend {
    ($image:ty, $backend:path) => {
        impl PhotometricInput for $image {
            fn adjust_brightness(&self, factor: f64) -> Result<Self> {
                use $backend as backend;
                backend::adjust_brightness(self, factor)
            }
            fn adjust_contrast(&self, factor: f64) -> Result<Self> {
                use $backend as backend;
                backend::adjust_contrast(self, factor)
            }
            fn adjust_saturation(&self, factor: f64) -> Result<Self> {
                use $backend as backend;
                backend::adjust_saturation(self, factor)
            }
            fn adjust_hue(&self, factor: f64) -> Result<Self> {
                use $backend as backend;
                backend::adjust_hue(self, factor)
            }
        }

        impl Transform<$image> for RandomPhotometricDistort {
            fn apply_with_rng(&self, input: &$image, rng: &mut dyn RngCore) -> Result<$image> {
                self.distort(input, rng)
            }
        }
    };
}
photometric_backend!(Tensor, f);
photometric_backend!(DynamicImage, f::pil);

impl RandomPhotometricDistort {
    fn distort<I: PhotometricInput>(&self, input: &I, rng: &mut dyn RngCore) -> Result<I>
    where
        RandomChannelPermutation: Transform<I>,
    {
        probability(self.p)?;
        let mut sample = |[lo, hi]: [f64; 2], min, max| {
            if !lo.is_finite()
                || !hi.is_finite()
                || lo < min
                || hi > max
                || lo > hi
                || !(hi - lo).is_finite()
            {
                return Err(f::invalid("invalid photometric distortion range"));
            }
            Ok(rng.gen_bool(self.p).then(|| if lo == hi { lo } else { rng.gen_range(lo..hi) }))
        };
        let brightness = sample(self.brightness, 0.0, f64::MAX)?;
        let contrast = sample(self.contrast, 0.0, f64::MAX)?;
        let saturation = sample(self.saturation, 0.0, f64::MAX)?;
        let hue = sample(self.hue, -0.5, 0.5)?;
        let contrast_before = rng.gen_bool(0.5);
        let mut output = input.clone_image();
        if let Some(brightness) = brightness {
            output = output.adjust_brightness(brightness)?;
        }
        if let Some(contrast) = contrast.filter(|_| contrast_before) {
            output = output.adjust_contrast(contrast)?;
        }
        if let Some(saturation) = saturation {
            output = output.adjust_saturation(saturation)?;
        }
        if let Some(hue) = hue {
            output = output.adjust_hue(hue)?;
        }
        if let Some(contrast) = contrast.filter(|_| !contrast_before) {
            output = output.adjust_contrast(contrast)?;
        }
        if rng.gen_bool(self.p) {
            output = RandomChannelPermutation.apply_with_rng(&output, rng)?;
        }
        Ok(output)
    }
}

/// Adds normalized Gaussian noise to byte or floating point images.
#[derive(Debug, Clone, Copy)]
pub struct GaussianNoise {
    pub mean: f64,
    pub sigma: f64,
    pub clip: bool,
}

impl Default for GaussianNoise {
    fn default() -> Self {
        Self { mean: 0.0, sigma: 0.1, clip: true }
    }
}

impl Transform for GaussianNoise {
    fn apply_with_rng(&self, input: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let kind = input.f_kind()?;
        if !matches!(kind, Kind::Uint8 | Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double) {
            return Err(f::invalid("Gaussian noise requires a byte or floating point image"));
        }
        if !self.mean.is_finite() || !self.sigma.is_finite() || self.sigma < 0.0 {
            return Err(f::invalid(
                "Gaussian noise needs a finite mean and nonnegative finite sigma",
            ));
        }
        let max = if kind == Kind::Uint8 { 255.0 } else { 1.0 };
        let calc = if kind == Kind::Uint8 { Kind::Float } else { kind };
        let input = input.f_to_kind(calc)?;
        let noise: Vec<_> = (0..input.numel())
            .map(|_| max * (self.mean + self.sigma * standard_normal(rng)))
            .collect();
        let noise = Tensor::f_from_slice(&noise)?
            .f_view(input.size().as_slice())?
            .f_to_kind(calc)?
            .f_to_device(input.device())?;
        let out = if kind == Kind::Uint8 {
            input.f_to_kind(Kind::Int16)?.f_add(&noise.f_to_kind(Kind::Int16)?)?
        } else {
            input.f_add(&noise)?
        };
        let out = if self.clip { out.f_clamp(0.0, max)? } else { out };
        out.f_to_kind(kind)
    }
}

/// Applies a matrix to flattened, mean-subtracted images.
pub struct LinearTransformation {
    params: Mutex<(Tensor, Tensor)>,
    features: i64,
}

impl LinearTransformation {
    pub fn new(matrix: Tensor, mean: Tensor) -> Result<Self> {
        let shape = matrix.size();
        let [rows, columns] = shape.as_slice() else {
            return Err(f::invalid("linear transformation matrix must be two-dimensional"));
        };
        if rows != columns
            || *rows <= 0
            || mean.size() != [*rows]
            || matrix.f_kind()? != mean.f_kind()?
            || matrix.device() != mean.device()
        {
            return Err(f::invalid(
                "linear transformation needs a square matrix and matching mean vector",
            ));
        }
        Ok(Self { params: Mutex::new((matrix, mean)), features: *rows })
    }
}

impl Transform for LinearTransformation {
    fn apply_with_rng(&self, input: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        let shape = input.size();
        let [c, h, w] = f::dimensions(input)?;
        if c.checked_mul(h).and_then(|ch| ch.checked_mul(w)) != Some(self.features) {
            return Err(f::invalid("linear transformation matrix does not match the image shape"));
        }
        let (matrix, mean) = {
            let params = self
                .params
                .lock()
                .map_err(|_| std::io::Error::other("linear transformation mutex poisoned"))?;
            (params.0.shallow_clone(), params.1.shallow_clone())
        };
        let centered = input.f_reshape([-1, self.features])?.f_sub(&mean)?;
        centered.f_matmul(&matrix.f_to_kind(centered.f_kind()?)?)?.f_reshape(shape)
    }
}

/// Applies a JPEG encode/decode round trip with shared sampled quality.
#[derive(Debug, Clone, Copy)]
pub struct Jpeg {
    pub quality: [u8; 2],
}

impl Jpeg {
    pub fn new(quality: u8) -> Self {
        Self { quality: [quality; 2] }
    }

    fn sample_quality(&self, rng: &mut dyn RngCore) -> Result<u8> {
        let [lo, hi] = self.quality;
        if lo == 0 || lo > hi || hi > 100 {
            return Err(f::invalid("JPEG quality must be an ordered range in [1, 100]"));
        }
        Ok(rng.gen_range(lo..=hi))
    }
}

/// Torchvision-style name for the JPEG compression transform.
pub type JPEG = Jpeg;

fn jpeg_bytes(
    src: &[u8],
    width: u32,
    height: u32,
    channels: i64,
    quality: u8,
) -> Result<DynamicImage> {
    let mut compressed = Vec::new();
    let color = if channels == 1 { ColorType::L8 } else { ColorType::Rgb8 };
    JpegEncoder::new_with_quality(&mut compressed, quality)
        .encode(src, width, height, color)
        .map_err(|err| RthError::FileFormat(err.to_string()))?;
    image::load_from_memory_with_format(&compressed, image::ImageFormat::Jpeg)
        .map_err(|err| RthError::FileFormat(err.to_string()))
}

impl Transform<DynamicImage> for Jpeg {
    fn apply_with_rng(&self, input: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        let c = match input.color() {
            ColorType::L8 => 1,
            ColorType::Rgb8 => 3,
            _ => return Err(f::invalid("JPEG accepts only 8-bit grayscale and RGB images")),
        };
        jpeg_bytes(input.as_bytes(), input.width(), input.height(), c, self.sample_quality(rng)?)
    }
}

impl Transform for Jpeg {
    fn apply_with_rng(&self, input: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let [c, h, w] = f::dimensions(input)?;
        if !matches!(c, 1 | 3) || input.f_kind()? != Kind::Uint8 {
            return Err(f::invalid("JPEG accepts only 8-bit grayscale and RGB images"));
        }
        let width = u32::try_from(w).map_err(|_| f::invalid("JPEG image width exceeds u32"))?;
        let height = u32::try_from(h).map_err(|_| f::invalid("JPEG image height exceeds u32"))?;
        let quality = self.sample_quality(rng)?;
        let shape = input.size();
        let source = input
            .f_to_device(Device::Cpu)?
            .f_reshape([-1, c, h, w])?
            .f_permute([0, 2, 3, 1])?
            .f_contiguous()?
            .f_reshape([-1])?;
        let source: Vec<u8> = source.try_into()?;
        let pixels = width as usize * height as usize * c as usize;
        let mut output = Vec::with_capacity(source.len());
        for frame in source.chunks_exact(pixels) {
            let decoded = jpeg_bytes(frame, width, height, c, quality)?;
            if c == 1 {
                output.extend(decoded.into_luma8().into_raw());
            } else {
                output.extend(decoded.into_rgb8().into_raw());
            }
        }
        Tensor::f_from_slice(&output)?
            .f_view([-1, h, w, c])?
            .f_permute([0, 3, 1, 2])?
            .f_reshape(shape)?
            .f_to_device(input.device())
    }
}

pub(super) fn standard_normal(rng: &mut dyn RngCore) -> f64 {
    let u: f64 = rng.sample(Open01);
    let angle = std::f64::consts::TAU * rng.gen_range(0.0..1.0);
    (-2.0 * u.ln()).sqrt() * angle.cos()
}

pub(super) fn alpha_positive(alpha: f64) -> Result<()> {
    if !alpha.is_finite() || alpha <= 0.0 {
        return Err(f::invalid("alpha must be positive and finite"));
    }
    Ok(())
}

// Marsaglia and Tsang, sampled in log space to avoid underflow for small alpha.
fn log_gamma_unit(alpha: f64, rng: &mut dyn RngCore) -> f64 {
    let shape = if alpha < 1.0 { alpha + 1.0 } else { alpha };
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (3.0 * d.sqrt());
    loop {
        let normal = standard_normal(rng);
        let v = 1.0 + c * normal;
        if v <= 0.0 {
            continue;
        }
        let v = v.powi(3);
        let u: f64 = rng.sample(Open01);
        if u < 1.0 - 0.0331 * normal.powi(4)
            || u.ln() < 0.5 * normal * normal + d * (1.0 - v + v.ln())
        {
            return d.ln() + v.ln();
        }
    }
}

pub(super) fn dirichlet(weights: &mut [f64], alpha: f64, rng: &mut dyn RngCore) {
    let mut max = f64::NEG_INFINITY;
    for w in &mut *weights {
        let g = log_gamma_unit(alpha, rng);
        *w = if alpha < 1.0 {
            // Keep log weights scaled by alpha until after the maximum subtraction.
            let u: f64 = rng.sample(Open01);
            alpha * g + u.ln()
        } else {
            g
        };
        max = max.max(*w);
    }
    let mut total = 0.0;
    for w in &mut *weights {
        *w = ((*w - max) / alpha.min(1.0)).exp();
        total += *w;
    }
    for w in &mut *weights {
        *w /= total;
    }
}

fn beta(alpha: f64, rng: &mut dyn RngCore) -> Result<f64> {
    alpha_positive(alpha)?;
    let mut weights = [0.0; 2];
    dirichlet(&mut weights, alpha, rng);
    Ok(weights[0])
}

fn label_probabilities(input: &Tensor, labels: &Tensor, classes: Option<i64>) -> Result<Tensor> {
    let shape = input.size();
    if !matches!(shape.as_slice(), [n, ..] if *n > 0 && matches!(shape.len(), 4 | 5)) {
        return Err(f::invalid("MixUp and CutMix need a nonempty NCHW image or NTCHW video batch"));
    }
    if labels.device() != input.device() {
        return Err(f::invalid("images and labels must have the same device"));
    }
    let labels = match labels.size().as_slice() {
        [n] if *n == shape[0] => {
            let count = classes
                .filter(|&n| n > 0)
                .ok_or_else(|| f::invalid("index labels require a positive number of classes"))?;
            labels.f_one_hot(count)?
        }
        [n, k] if *n == shape[0] && *k > 0 && classes.is_none_or(|c| c == *k) => {
            labels.shallow_clone()
        }
        _ => return Err(f::invalid("labels must have shape [N] or [N, classes]")),
    };
    if matches!(labels.f_kind()?, Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double) {
        Ok(labels)
    } else {
        labels.f_to_kind(Kind::Float)
    }
}

fn linear_mix(input: &Tensor, weight: f64) -> Result<Tensor> {
    input.f_mul_scalar(weight)?.f_add(&input.f_roll([1], [0])?.f_mul_scalar(1.0 - weight)?)
}

fn validate_weight(weight: f64) -> Result<()> {
    if !(0.0..=1.0).contains(&weight) {
        return Err(f::invalid("mixing weight must be in [0, 1]"));
    }
    Ok(())
}

/// Blends each batch element with the preceding element, wrapping at the start.
#[derive(Debug, Clone, Copy)]
pub struct MixUp {
    pub alpha: f64,
    pub num_classes: Option<i64>,
}

impl MixUp {
    pub fn new(num_classes: i64) -> Self {
        Self { alpha: 1.0, num_classes: Some(num_classes) }
    }

    pub fn apply_with_weight(
        &self,
        input: &Tensor,
        labels: &Tensor,
        weight: f64,
    ) -> Result<(Tensor, Tensor)> {
        validate_weight(weight)?;
        let labels = label_probabilities(input, labels, self.num_classes)?;
        Ok((linear_mix(input, weight)?, linear_mix(&labels, weight)?))
    }

    /// Stacks individual image and tensor-label pairs, then mixes the batch.
    pub fn collate(&self, samples: Vec<(Tensor, Tensor)>) -> Result<(Tensor, Tensor)> {
        self.apply(&collate_tensor_pair(samples)?)
    }
}

impl Transform<(Tensor, Tensor)> for MixUp {
    fn apply_with_rng(
        &self,
        batch: &(Tensor, Tensor),
        rng: &mut dyn RngCore,
    ) -> Result<(Tensor, Tensor)> {
        self.apply_with_weight(&batch.0, &batch.1, beta(self.alpha, rng)?)
    }
}

/// Replaces a rectangle in every batch element with the preceding element's pixels.
#[derive(Debug, Clone, Copy)]
pub struct CutMix {
    pub alpha: f64,
    pub num_classes: Option<i64>,
}

impl CutMix {
    pub fn new(num_classes: i64) -> Self {
        Self { alpha: 1.0, num_classes: Some(num_classes) }
    }

    /// Uses a fixed rectangle in `[left, top, right, bottom]` coordinates.
    pub fn apply_with_box(
        &self,
        input: &Tensor,
        labels: &Tensor,
        rect: [i64; 4],
    ) -> Result<(Tensor, Tensor)> {
        let labels = label_probabilities(input, labels, self.num_classes)?;
        let [_, h, w] = f::dimensions(input)?;
        let [left, top, right, bottom] = rect;
        if !(0 <= left && left <= right && right <= w && 0 <= top && top <= bottom && bottom <= h) {
            return Err(f::invalid("CutMix rectangle must fit inside the image"));
        }
        let area = (right - left) as f64 * (bottom - top) as f64;
        if area == 0.0 {
            return Ok((input.shallow_clone(), labels));
        }
        let patch = input.f_roll([1], [0])?.f_narrow(-2, top, bottom - top)?.f_narrow(
            -1,
            left,
            right - left,
        )?;
        let output = f::erase(input, top, left, bottom - top, right - left, &patch)?;
        Ok((output, linear_mix(&labels, 1.0 - area / (w as f64 * h as f64))?))
    }

    pub fn collate(&self, samples: Vec<(Tensor, Tensor)>) -> Result<(Tensor, Tensor)> {
        self.apply(&collate_tensor_pair(samples)?)
    }
}

impl Transform<(Tensor, Tensor)> for CutMix {
    fn apply_with_rng(
        &self,
        batch: &(Tensor, Tensor),
        rng: &mut dyn RngCore,
    ) -> Result<(Tensor, Tensor)> {
        let [_, h, w] = f::dimensions(&batch.0)?;
        let weight = beta(self.alpha, rng)?;
        let radius = (1.0 - weight).sqrt() / 2.0;
        let (x, y) = (rng.gen_range(0..w), rng.gen_range(0..h));
        let (dx, dy) = ((w as f64 * radius) as i64, (h as f64 * radius) as i64);
        self.apply_with_box(
            &batch.0,
            &batch.1,
            [
                (x - dx).max(0),
                (y - dy).max(0),
                x.saturating_add(dx).min(w),
                y.saturating_add(dy).min(h),
            ],
        )
    }
}

// Re-wrap typed media without changing its spatial or temporal metadata.
macro_rules! tensor_media_transform {
    ($media:ty; $($transform:ident),+ $(,)?) => {
        $(impl Transform<$media> for $transform {
            fn apply_with_rng(&self, input: &$media, rng: &mut dyn RngCore) -> Result<$media> {
                <$media>::new(self.apply_with_rng(input.tensor(), rng)?)
            }
        })+
    };
}

pub(super) use tensor_media_transform;

macro_rules! media_augmentations {
    ($media:ty) => {
        tensor_media_transform!($media;
            GaussianNoise, LinearTransformation, Jpeg, RandomChannelPermutation,
            RandomPhotometricDistort, RandomInvert, RandomPosterize, RandomSolarize,
            RandomAdjustSharpness, RandomAutocontrast, RandomEqualize,
        );

        impl Transform<($media, Tensor)> for MixUp {
            fn apply_with_rng(
                &self, batch: &($media, Tensor), rng: &mut dyn RngCore,
            ) -> Result<($media, Tensor)> {
                let (output, labels) = self.apply_with_rng(
                    &(batch.0.tensor().shallow_clone(), batch.1.shallow_clone()), rng,
                )?;
                Ok((<$media>::new(output)?, labels))
            }
        }

        impl Transform<($media, Tensor)> for CutMix {
            fn apply_with_rng(
                &self, batch: &($media, Tensor), rng: &mut dyn RngCore,
            ) -> Result<($media, Tensor)> {
                let (output, labels) = self.apply_with_rng(
                    &(batch.0.tensor().shallow_clone(), batch.1.shallow_clone()), rng,
                )?;
                Ok((<$media>::new(output)?, labels))
            }
        }
    };
}

media_augmentations!(crate::tv_tensors::Image);
media_augmentations!(crate::tv_tensors::Video);
