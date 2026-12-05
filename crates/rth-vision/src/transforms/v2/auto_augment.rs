//! Policy and magnitude families following torchvision's AutoAugment transforms.

use image::{ColorType, DynamicImage};
use rand::{Rng, RngExt};
use rth::{Kind, Result, Tensor};

use super::augmentation::{alpha_positive, dirichlet, tensor_media_transform};
use crate::transforms::{ImageClone, InterpolationMode, Transform, functional as f};

/// The three published AutoAugment policies available in torchvision.
#[derive(Debug, Default, Clone, Copy)]
pub enum AutoAugmentPolicy {
    #[default]
    ImageNet,
    Cifar10,
    Svhn,
}

#[derive(Debug, Clone, Copy)]
enum Op {
    Identity,
    ShearX,
    ShearY,
    TranslateX,
    TranslateY,
    Rotate,
    Brightness,
    Color,
    Contrast,
    Sharpness,
    Posterize,
    Solarize,
    AutoContrast,
    Equalize,
    Invert,
}

use Op::*;

const RANDOM_OPS: &[Op] = &[
    Identity,
    ShearX,
    ShearY,
    TranslateX,
    TranslateY,
    Rotate,
    Brightness,
    Color,
    Contrast,
    Sharpness,
    Posterize,
    Solarize,
    AutoContrast,
    Equalize,
];
const MIX_OPS: &[Op] = &[
    ShearX,
    ShearY,
    TranslateX,
    TranslateY,
    Rotate,
    Posterize,
    Solarize,
    AutoContrast,
    Equalize,
    Brightness,
    Color,
    Contrast,
    Sharpness,
];

#[derive(Clone, Copy)]
enum Space {
    AutoOrRand,
    Wide,
    Mix,
}

impl Op {
    fn magnitude(
        self,
        level: usize,
        bins: usize,
        [h, w]: [i64; 2],
        space: Space,
        rng: &mut dyn Rng,
    ) -> f64 {
        let unit = level as f64 / (bins - 1) as f64;
        let wide = matches!(space, Space::Wide);
        let translating = |edge| match space {
            Space::AutoOrRand => edge as f64 * 150.0 / 331.0,
            Space::Wide => 32.0,
            Space::Mix => edge as f64 / 3.0,
        };
        let bound = match self {
            ShearX | ShearY => {
                if wide {
                    0.99
                } else {
                    0.3
                }
            }
            TranslateX => translating(w),
            TranslateY => translating(h),
            Rotate => {
                if wide {
                    135.0
                } else {
                    30.0
                }
            }
            Brightness | Color | Contrast | Sharpness => {
                if wide {
                    0.99
                } else {
                    0.9
                }
            }
            Posterize => {
                return match space {
                    Space::AutoOrRand => (8.0 - 4.0 * unit).round_ties_even(),
                    Space::Wide => (8.0 - 6.0 * unit).round_ties_even(),
                    Space::Mix => (4.0 - 4.0 * unit).round_ties_even(),
                };
            }
            Solarize => return 255.0 * (1.0 - unit),
            Identity | AutoContrast | Equalize | Invert => return 0.0,
        };
        let sign = if rng.random_bool(0.5) { -1.0 } else { 1.0 };
        sign * unit * bound
    }

    fn affine(self, magnitude: f64) -> f::Affine {
        match self {
            ShearX | ShearY => {
                let degrees = magnitude.atan().to_degrees();
                let shear = if matches!(self, ShearX) { [degrees, 0.0] } else { [0.0, degrees] };
                f::Affine { shear, center: Some([0.0, 0.0]), ..Default::default() }
            }
            _ => {
                let pixels = magnitude.trunc();
                let translate =
                    if matches!(self, TranslateX) { [pixels, 0.0] } else { [0.0, pixels] };
                f::Affine { translate, ..Default::default() }
            }
        }
    }
}

trait PolicyInput: ImageClone + Sized {
    fn image_dims(&self) -> Result<[i64; 3]>;
    fn cubic_supported() -> bool;
    fn operation(
        &self,
        op: Op,
        magnitude: f64,
        mode: InterpolationMode,
        fill: Option<&[f64]>,
    ) -> Result<Self>;

    fn image_size(&self, mode: InterpolationMode, fill: Option<&[f64]>) -> Result<[i64; 2]> {
        let [c, h, w] = self.image_dims()?;
        if !matches!(c, 1 | 3) || h <= 0 || w <= 0 {
            return Err(f::invalid(
                "automatic augmentation requires a nonempty grayscale or RGB byte image",
            ));
        }
        if !(matches!(mode, InterpolationMode::Nearest | InterpolationMode::Bilinear)
            || mode == InterpolationMode::Bicubic && Self::cubic_supported())
        {
            return Err(f::invalid("unsupported automatic augmentation interpolation"));
        }
        if fill.is_some_and(|fill| {
            (fill.len() != 1 && fill.len() != c as usize) || fill.iter().any(|v| !v.is_finite())
        }) {
            return Err(f::invalid("fill must have one finite value or one per channel"));
        }
        Ok([h, w])
    }
}

macro_rules! policy_backend {
    ($image:ty, $backend:path, $threshold:expr, $dimensions:expr, $cubic:literal) => {
        impl PolicyInput for $image {
            fn image_dims(&self) -> Result<[i64; 3]> {
                ($dimensions)(self)
            }

            fn cubic_supported() -> bool {
                $cubic
            }

            fn operation(
                &self,
                op: Op,
                magnitude: f64,
                mode: InterpolationMode,
                fill: Option<&[f64]>,
            ) -> Result<Self> {
                use $backend as backend;
                match op {
                    Identity => Ok(self.clone_image()),
                    ShearX | ShearY | TranslateX | TranslateY => {
                        backend::affine(self, op.affine(magnitude), mode, fill)
                    }
                    Rotate => backend::rotate(self, magnitude, mode, false, None, fill),
                    Brightness => backend::adjust_brightness(self, 1.0 + magnitude),
                    Color => backend::adjust_saturation(self, 1.0 + magnitude),
                    Contrast => backend::adjust_contrast(self, 1.0 + magnitude),
                    Sharpness => backend::adjust_sharpness(self, 1.0 + magnitude),
                    Posterize => backend::posterize(self, magnitude as u8),
                    Solarize => backend::solarize(self, ($threshold)(magnitude)),
                    AutoContrast => backend::autocontrast(self),
                    Equalize => backend::equalize(self),
                    Invert => backend::invert(self),
                }
            }
        }
    };
}

policy_backend!(
    Tensor,
    f,
    |threshold| threshold,
    |img: &Tensor| {
        if img.f_kind()? != Kind::Uint8 {
            return Err(f::invalid("automatic augmentation requires a byte image"));
        }
        f::dimensions(img)
    },
    false
);

policy_backend!(
    DynamicImage,
    f::pil,
    |threshold: f64| threshold.ceil() as u16,
    |img: &DynamicImage| {
        let channels = match img.color() {
            ColorType::L8 => 1,
            ColorType::Rgb8 => 3,
            _ => {
                return Err(f::invalid(
                    "automatic augmentation requires an 8-bit grayscale or RGB image",
                ));
            }
        };
        Ok([channels, i64::from(img.height()), i64::from(img.width())])
    },
    true
);

/// AutoAugment samples one learned two-operation policy.
#[derive(Debug, Clone)]
pub struct AutoAugment {
    pub policy: AutoAugmentPolicy,
    pub interpolation: InterpolationMode,
    pub fill: Option<Vec<f64>>,
}

impl Default for AutoAugment {
    fn default() -> Self {
        Self { policy: Default::default(), interpolation: InterpolationMode::Nearest, fill: None }
    }
}

impl AutoAugment {
    fn apply_policy<I: PolicyInput>(&self, input: &I, rng: &mut dyn Rng) -> Result<I> {
        let size = input.image_size(self.interpolation, self.fill.as_deref())?;
        let policies = match self.policy {
            AutoAugmentPolicy::ImageNet => &IMAGENET_POLICY,
            AutoAugmentPolicy::Cifar10 => &CIFAR10_POLICY,
            AutoAugmentPolicy::Svhn => &SVHN_POLICY,
        };
        let mut output = input.clone_image();
        for &(op, p, level) in &policies[rng.random_range(0..policies.len())] {
            if rng.random_bool(p) {
                let magnitude = op.magnitude(level, 10, size, Space::AutoOrRand, rng);
                output =
                    output.operation(op, magnitude, self.interpolation, self.fill.as_deref())?;
            }
        }
        Ok(output)
    }
}

/// Applies a fixed number of independently sampled operations at one magnitude.
#[derive(Debug, Clone)]
pub struct RandAugment {
    pub num_ops: usize,
    pub magnitude: usize,
    pub num_magnitude_bins: usize,
    pub interpolation: InterpolationMode,
    pub fill: Option<Vec<f64>>,
}

impl Default for RandAugment {
    fn default() -> Self {
        Self {
            num_ops: 2,
            magnitude: 9,
            num_magnitude_bins: 31,
            interpolation: InterpolationMode::Nearest,
            fill: None,
        }
    }
}

impl RandAugment {
    fn apply_policy<I: PolicyInput>(&self, input: &I, rng: &mut dyn Rng) -> Result<I> {
        let size = input.image_size(self.interpolation, self.fill.as_deref())?;
        if self.num_magnitude_bins < 2 || self.magnitude >= self.num_magnitude_bins {
            return Err(f::invalid("RandAugment magnitude must index at least two bins"));
        }
        let mut output = input.clone_image();
        for _ in 0..self.num_ops {
            let op = RANDOM_OPS[rng.random_range(0..RANDOM_OPS.len())];
            let magnitude =
                op.magnitude(self.magnitude, self.num_magnitude_bins, size, Space::AutoOrRand, rng);
            output = output.operation(op, magnitude, self.interpolation, self.fill.as_deref())?;
        }
        Ok(output)
    }
}

/// Samples one operation and one magnitude from its wide range.
#[derive(Debug, Clone)]
pub struct TrivialAugmentWide {
    pub num_magnitude_bins: usize,
    pub interpolation: InterpolationMode,
    pub fill: Option<Vec<f64>>,
}

impl Default for TrivialAugmentWide {
    fn default() -> Self {
        Self { num_magnitude_bins: 31, interpolation: InterpolationMode::Nearest, fill: None }
    }
}

impl TrivialAugmentWide {
    fn apply_policy<I: PolicyInput>(&self, input: &I, rng: &mut dyn Rng) -> Result<I> {
        let size = input.image_size(self.interpolation, self.fill.as_deref())?;
        if self.num_magnitude_bins < 2 {
            return Err(f::invalid("TrivialAugmentWide requires at least two magnitude bins"));
        }
        let op = RANDOM_OPS[rng.random_range(0..RANDOM_OPS.len())];
        let magnitude = op.magnitude(
            rng.random_range(0..self.num_magnitude_bins),
            self.num_magnitude_bins,
            size,
            Space::Wide,
            rng,
        );
        input.operation(op, magnitude, self.interpolation, self.fill.as_deref())
    }
}

/// Mixes the original image with several independently augmented chains.
#[derive(Debug, Clone)]
pub struct AugMix {
    pub severity: usize,
    pub mixture_width: usize,
    /// Nonpositive values sample chain lengths from one to three.
    pub chain_depth: i64,
    pub alpha: f64,
    pub all_ops: bool,
    pub interpolation: InterpolationMode,
    pub fill: Option<Vec<f64>>,
}

impl Default for AugMix {
    fn default() -> Self {
        Self {
            severity: 3,
            mixture_width: 3,
            chain_depth: -1,
            alpha: 1.0,
            all_ops: true,
            interpolation: InterpolationMode::Bilinear,
            fill: None,
        }
    }
}

impl Transform for AugMix {
    fn apply_with_rng(&self, input: &Tensor, rng: &mut dyn Rng) -> Result<Tensor> {
        let size = input.image_size(self.interpolation, self.fill.as_deref())?;
        if !(1..=10).contains(&self.severity) || self.mixture_width == 0 {
            return Err(f::invalid("AugMix needs severity in [1, 10] and positive mixture width"));
        }
        alpha_positive(self.alpha)?;
        let shape = input.size();
        let batch = if shape.len() == 3 { input.f_unsqueeze(0)? } else { input.shallow_clone() };
        let rows =
            usize::try_from(batch.size()[0]).map_err(|_| f::invalid("invalid batch size"))?;
        let mut dimensions = vec![1; batch.dim()];
        dimensions[0] = rows as i64;
        let weights = |values: &[f32]| {
            Tensor::f_from_slice(values)?.f_view(dimensions.as_slice())?.f_to_device(input.device())
        };
        let mut original = Vec::with_capacity(rows);
        let mut branches = vec![Vec::with_capacity(rows); self.mixture_width];
        let mut mixture = vec![0.0; self.mixture_width];
        for _ in 0..rows {
            let mut beta = [0.0; 2];
            dirichlet(&mut beta, self.alpha, rng);
            dirichlet(&mut mixture, self.alpha, rng);
            original.push(beta[0] as f32);
            for (branch, &part) in branches.iter_mut().zip(&mixture) {
                branch.push((part * beta[1]) as f32);
            }
        }
        let mut mixed = batch.f_mul(&weights(&original)?)?;
        let ops = if self.all_ops { MIX_OPS } else { &MIX_OPS[..9] };
        for branch in branches {
            let depth =
                if self.chain_depth > 0 { self.chain_depth } else { rng.random_range(1..=3) };
            let mut output = batch.shallow_clone();
            for _ in 0..depth {
                let op = ops[rng.random_range(0..ops.len())];
                let magnitude =
                    op.magnitude(rng.random_range(0..self.severity), 10, size, Space::Mix, rng);
                output =
                    output.operation(op, magnitude, self.interpolation, self.fill.as_deref())?;
            }
            mixed = mixed.f_add(&output.f_mul(&weights(&branch)?)?)?;
        }
        mixed.f_clamp(0.0, 255.0)?.f_to_kind(Kind::Uint8)?.f_reshape(shape)
    }
}

macro_rules! policy_transform {
    ($image:ty; $($name:ident),+) => {
        $(impl Transform<$image> for $name {
            fn apply_with_rng(&self, image: &$image, rng: &mut dyn Rng) -> Result<$image> {
                self.apply_policy(image, rng)
            }
        })+
    };
}
policy_transform!(Tensor; AutoAugment, RandAugment, TrivialAugmentWide);
policy_transform!(DynamicImage; AutoAugment, RandAugment, TrivialAugmentWide);

impl Transform<DynamicImage> for AugMix {
    fn apply_with_rng(&self, image: &DynamicImage, rng: &mut dyn Rng) -> Result<DynamicImage> {
        let input = f::pil_to_tensor(image)?;
        f::to_pil_image(&self.apply_with_rng(&input, rng)?, None)
    }
}

tensor_media_transform!(crate::tv_tensors::Image; AutoAugment, RandAugment, TrivialAugmentWide, AugMix);
tensor_media_transform!(crate::tv_tensors::Video; AutoAugment, RandAugment, TrivialAugmentWide);

impl Transform<crate::tv_tensors::Video> for AugMix {
    fn apply_with_rng(
        &self,
        input: &crate::tv_tensors::Video,
        rng: &mut dyn Rng,
    ) -> Result<crate::tv_tensors::Video> {
        let tensor = input.tensor();
        let output = if tensor.dim() == 4 {
            self.apply_with_rng(&tensor.f_unsqueeze(0)?, rng)?.f_squeeze_dim(0)?
        } else {
            self.apply_with_rng(tensor, rng)?
        };
        crate::tv_tensors::Video::new(output)
    }
}

// Published policy schedule from torchvision 0.28, transforms/v2/_auto_augment.py.
// Each sub-policy specifies (operation, probability, level).
type Policy = [[(Op, f64, usize); 2]; 25];
const IMAGENET_POLICY: Policy = [
    [(Posterize, 0.4, 8), (Rotate, 0.6, 9)],
    [(Solarize, 0.6, 5), (AutoContrast, 0.6, 0)],
    [(Equalize, 0.8, 0), (Equalize, 0.6, 0)],
    [(Posterize, 0.6, 7), (Posterize, 0.6, 6)],
    [(Equalize, 0.4, 0), (Solarize, 0.2, 4)],
    [(Equalize, 0.4, 0), (Rotate, 0.8, 8)],
    [(Solarize, 0.6, 3), (Equalize, 0.6, 0)],
    [(Posterize, 0.8, 5), (Equalize, 1.0, 0)],
    [(Rotate, 0.2, 3), (Solarize, 0.6, 8)],
    [(Equalize, 0.6, 0), (Posterize, 0.4, 6)],
    [(Rotate, 0.8, 8), (Color, 0.4, 0)],
    [(Rotate, 0.4, 9), (Equalize, 0.6, 0)],
    [(Equalize, 0.0, 0), (Equalize, 0.8, 0)],
    [(Invert, 0.6, 0), (Equalize, 1.0, 0)],
    [(Color, 0.6, 4), (Contrast, 1.0, 8)],
    [(Rotate, 0.8, 8), (Color, 1.0, 2)],
    [(Color, 0.8, 8), (Solarize, 0.8, 7)],
    [(Sharpness, 0.4, 7), (Invert, 0.6, 0)],
    [(ShearX, 0.6, 5), (Equalize, 1.0, 0)],
    [(Color, 0.4, 0), (Equalize, 0.6, 0)],
    [(Equalize, 0.4, 0), (Solarize, 0.2, 4)],
    [(Solarize, 0.6, 5), (AutoContrast, 0.6, 0)],
    [(Invert, 0.6, 0), (Equalize, 1.0, 0)],
    [(Color, 0.6, 4), (Contrast, 1.0, 8)],
    [(Equalize, 0.8, 0), (Equalize, 0.6, 0)],
];
const CIFAR10_POLICY: Policy = [
    [(Invert, 0.1, 0), (Contrast, 0.2, 6)],
    [(Rotate, 0.7, 2), (TranslateX, 0.3, 9)],
    [(Sharpness, 0.8, 1), (Sharpness, 0.9, 3)],
    [(ShearY, 0.5, 8), (TranslateY, 0.7, 9)],
    [(AutoContrast, 0.5, 0), (Equalize, 0.9, 0)],
    [(ShearY, 0.2, 7), (Posterize, 0.3, 7)],
    [(Color, 0.4, 3), (Brightness, 0.6, 7)],
    [(Sharpness, 0.3, 9), (Brightness, 0.7, 9)],
    [(Equalize, 0.6, 0), (Equalize, 0.5, 0)],
    [(Contrast, 0.6, 7), (Sharpness, 0.6, 5)],
    [(Color, 0.7, 7), (TranslateX, 0.5, 8)],
    [(Equalize, 0.3, 0), (AutoContrast, 0.4, 0)],
    [(TranslateY, 0.4, 3), (Sharpness, 0.2, 6)],
    [(Brightness, 0.9, 6), (Color, 0.2, 8)],
    [(Solarize, 0.5, 2), (Invert, 0.0, 0)],
    [(Equalize, 0.2, 0), (AutoContrast, 0.6, 0)],
    [(Equalize, 0.2, 0), (Equalize, 0.6, 0)],
    [(Color, 0.9, 9), (Equalize, 0.6, 0)],
    [(AutoContrast, 0.8, 0), (Solarize, 0.2, 8)],
    [(Brightness, 0.1, 3), (Color, 0.7, 0)],
    [(Solarize, 0.4, 5), (AutoContrast, 0.9, 0)],
    [(TranslateY, 0.9, 9), (TranslateY, 0.7, 9)],
    [(AutoContrast, 0.9, 0), (Solarize, 0.8, 3)],
    [(Equalize, 0.8, 0), (Invert, 0.1, 0)],
    [(TranslateY, 0.7, 9), (AutoContrast, 0.9, 0)],
];
const SVHN_POLICY: Policy = [
    [(ShearX, 0.9, 4), (Invert, 0.2, 0)],
    [(ShearY, 0.9, 8), (Invert, 0.7, 0)],
    [(Equalize, 0.6, 0), (Solarize, 0.6, 6)],
    [(Invert, 0.9, 0), (Equalize, 0.6, 0)],
    [(Equalize, 0.6, 0), (Rotate, 0.9, 3)],
    [(ShearX, 0.9, 4), (AutoContrast, 0.8, 0)],
    [(ShearY, 0.9, 8), (Invert, 0.4, 0)],
    [(ShearY, 0.9, 5), (Solarize, 0.2, 6)],
    [(Invert, 0.9, 0), (AutoContrast, 0.8, 0)],
    [(Equalize, 0.6, 0), (Rotate, 0.9, 3)],
    [(ShearX, 0.9, 4), (Solarize, 0.3, 3)],
    [(ShearY, 0.8, 8), (Invert, 0.7, 0)],
    [(Equalize, 0.9, 0), (TranslateY, 0.6, 6)],
    [(Invert, 0.9, 0), (Equalize, 0.6, 0)],
    [(Contrast, 0.3, 3), (Rotate, 0.8, 4)],
    [(Invert, 0.8, 0), (TranslateY, 0.0, 2)],
    [(ShearY, 0.7, 6), (Solarize, 0.4, 8)],
    [(Invert, 0.6, 0), (Rotate, 0.8, 4)],
    [(ShearY, 0.3, 7), (TranslateX, 0.9, 3)],
    [(ShearX, 0.1, 6), (Invert, 0.6, 0)],
    [(Solarize, 0.7, 2), (TranslateY, 0.6, 7)],
    [(ShearY, 0.8, 4), (Invert, 0.8, 0)],
    [(ShearX, 0.7, 9), (TranslateY, 0.8, 3)],
    [(ShearY, 0.8, 5), (AutoContrast, 0.7, 0)],
    [(ShearX, 0.7, 2), (Invert, 0.1, 0)],
];
