use image::DynamicImage;
use rand::{seq::SliceRandom, Rng, RngCore};
use rth::{Kind, Result, Tensor};

use super::functional as f;
use super::{InterpolationMode, PaddingMode, Size};

/// A callable image transform. Random transforms accept an explicit RNG for
/// reproducible augmentation and use the calling thread's RNG by default.
pub trait Transform<T = Tensor, U = T>: Send + Sync {
    fn apply_with_rng(&self, img: &T, rng: &mut dyn RngCore) -> Result<U>;

    fn apply(&self, img: &T) -> Result<U> {
        self.apply_with_rng(img, &mut rand::thread_rng())
    }
}

impl<T, U, F> Transform<T, U> for F
where
    F: Fn(&T) -> Result<U> + Send + Sync,
{
    fn apply_with_rng(&self, img: &T, _: &mut dyn RngCore) -> Result<U> {
        self(img)
    }
}

/// Applies image transforms in order, as in torchvision's Compose.
///
/// The default type is Tensor. For a stage that changes type, such as
/// `ToTensor`, use [Compose::then] to join the typed steps.
///
/// ```
/// use rth_vision::transforms::{CenterCrop, Compose, Normalize, Resize, Size, ToTensor, Transform, TransformExt};
///
/// # fn main() -> rth::Result<()> {
/// let preprocess = Compose::new(vec![
///     Box::new(Resize::new(Size::short_edge(256))),
///     Box::new(CenterCrop::new(224, 224)),
/// ])
/// .then::<rth::Tensor>(ToTensor)
/// .then(Normalize::new(vec![0.485, 0.456, 0.406], vec![0.229, 0.224, 0.225]));
/// let img = image::DynamicImage::new_rgb8(300, 256);
/// assert_eq!(preprocess.apply(&img)?.size(), [3, 224, 224]);
/// # Ok(())
/// # }
/// ```
pub struct Compose<T = Tensor> {
    transforms: Vec<Box<dyn Transform<T>>>,
}

impl<T> Compose<T> {
    pub fn new(transforms: Vec<Box<dyn Transform<T>>>) -> Self {
        Self { transforms }
    }
}

impl<T: ImageClone> Transform<T> for Compose<T> {
    fn apply_with_rng(&self, img: &T, rng: &mut dyn RngCore) -> Result<T> {
        let mut out = img.clone_image();
        for transform in &self.transforms {
            out = transform.apply_with_rng(&out, rng)?;
        }
        Ok(out)
    }
}

/// Joins transforms that may change the image representation.
pub trait TransformExt<T, U>: Transform<T, U> + Sized {
    fn then<V>(self, next: impl Transform<U, V>) -> impl Transform<T, V> {
        struct Chain<A, B, U>(A, B, std::marker::PhantomData<fn() -> U>);
        impl<A: Transform<T, U>, B: Transform<U, V>, T, U, V> Transform<T, V> for Chain<A, B, U> {
            fn apply_with_rng(&self, img: &T, rng: &mut dyn RngCore) -> Result<V> {
                self.1.apply_with_rng(&self.0.apply_with_rng(img, rng)?, rng)
            }
        }
        Chain(self, next, std::marker::PhantomData)
    }
}

impl<T, U, A: Transform<T, U>> TransformExt<T, U> for A {}

impl<T: ImageClone> Compose<T> {
    pub fn then<U>(self, next: impl Transform<T, U>) -> impl Transform<T, U> {
        TransformExt::then(self, next)
    }
}

/// Provides a working image value for a transform that may be a no-op.
pub trait ImageClone {
    fn clone_image(&self) -> Self;
}

impl ImageClone for Tensor {
    fn clone_image(&self) -> Self {
        self.shallow_clone()
    }
}

impl ImageClone for DynamicImage {
    fn clone_image(&self) -> Self {
        self.clone()
    }
}

impl ImageClone for f::PillowImage {
    fn clone_image(&self) -> Self {
        self.clone()
    }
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
        f::resize(img, self.size, self.interpolation, self.antialias)
    }
}

impl Transform<DynamicImage> for Resize {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<DynamicImage> {
        f::pil::resize(img, self.size, self.interpolation)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CenterCrop {
    pub height: i64,
    pub width: i64,
}

impl CenterCrop {
    pub fn new(height: i64, width: i64) -> Self {
        Self { height, width }
    }
}

impl Transform for CenterCrop {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::center_crop(img, self.height, self.width)
    }
}

impl Transform<DynamicImage> for CenterCrop {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<DynamicImage> {
        f::pil::center_crop(img, self.height, self.width)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Pad {
    pub padding: [i64; 4],
    pub mode: PaddingMode,
}

impl Transform for Pad {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::pad(img, self.padding, self.mode)
    }
}

impl Transform<DynamicImage> for Pad {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<DynamicImage> {
        f::pil::pad(img, self.padding, self.mode)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ToTensor;

impl<T: f::PillowSource> Transform<T, Tensor> for ToTensor {
    fn apply_with_rng(&self, img: &T, _: &mut dyn RngCore) -> Result<Tensor> {
        f::to_tensor(img)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct PilToTensor;

impl<T: f::PillowSource> Transform<T, Tensor> for PilToTensor {
    fn apply_with_rng(&self, img: &T, _: &mut dyn RngCore) -> Result<Tensor> {
        f::pil_to_tensor(img)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ConvertImageDtype(pub Kind);

impl Transform for ConvertImageDtype {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::convert_image_dtype(img, self.0)
    }
}

#[derive(Debug, Clone)]
pub struct Normalize {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

impl Normalize {
    pub fn new(mean: Vec<f64>, std: Vec<f64>) -> Self {
        Self { mean, std }
    }
}

impl Transform for Normalize {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::normalize(img, &self.mean, &self.std)
    }
}

pub(super) fn probability(p: f64, rng: &mut dyn RngCore) -> Result<bool> {
    if !(0.0..=1.0).contains(&p) {
        return Err(f::invalid("probability must be in [0, 1]"));
    }
    Ok(rng.gen_bool(p))
}

macro_rules! random_flip {
    ($name:ident, $flip:ident) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            pub p: f64,
        }

        impl Default for $name {
            fn default() -> Self {
                Self { p: 0.5 }
            }
        }

        impl Transform for $name {
            fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
                if probability(self.p, rng)? {
                    f::$flip(img)
                } else {
                    Ok(img.shallow_clone())
                }
            }
        }

        impl Transform<DynamicImage> for $name {
            fn apply_with_rng(
                &self,
                img: &DynamicImage,
                rng: &mut dyn RngCore,
            ) -> Result<DynamicImage> {
                Ok(if probability(self.p, rng)? { f::pil::$flip(img) } else { img.clone() })
            }
        }
    };
}

random_flip!(RandomHorizontalFlip, hflip);
random_flip!(RandomVerticalFlip, vflip);

#[derive(Debug, Clone, Copy)]
pub struct RandomCrop {
    pub height: i64,
    pub width: i64,
    pub padding: [i64; 4],
    pub pad_if_needed: bool,
    pub mode: PaddingMode,
}

impl RandomCrop {
    pub fn new(height: i64, width: i64) -> Self {
        Self {
            height,
            width,
            padding: [0; 4],
            pad_if_needed: false,
            mode: PaddingMode::Constant(0.0),
        }
    }
}

impl RandomCrop {
    pub(super) fn pad_needed(&self, height: i64, width: i64) -> Result<[i64; 4]> {
        if self.height <= 0 || self.width <= 0 {
            return Err(f::invalid("crop dimensions must be positive"));
        }
        let x = if self.pad_if_needed { (self.width - width).max(0) } else { 0 };
        let y = if self.pad_if_needed { (self.height - height).max(0) } else { 0 };
        Ok([x, y, x, y])
    }

    pub(super) fn origin(&self, h: i64, w: i64, rng: &mut dyn RngCore) -> Result<[i64; 2]> {
        if h < self.height || w < self.width {
            return Err(f::invalid("random crop is larger than the input image"));
        }
        Ok([rng.gen_range(0..=h - self.height), rng.gen_range(0..=w - self.width)])
    }
}

impl Transform for RandomCrop {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let mut out = f::pad(img, self.padding, self.mode)?;
        let [_, h, w] = f::dimensions(&out)?;
        let extra = self.pad_needed(h, w)?;
        if extra != [0; 4] {
            out = f::pad(&out, extra, self.mode)?;
        }
        let [_, h, w] = f::dimensions(&out)?;
        let [top, left] = self.origin(h, w, rng)?;
        f::crop(&out, top, left, self.height, self.width)
    }
}

impl Transform<DynamicImage> for RandomCrop {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        let mut out = f::pil::pad(img, self.padding, self.mode)?;
        let extra = self.pad_needed(out.height().into(), out.width().into())?;
        if extra != [0; 4] {
            out = f::pil::pad(&out, extra, self.mode)?;
        }
        let [top, left] = self.origin(out.height().into(), out.width().into(), rng)?;
        f::pil::crop(&out, top, left, self.height, self.width)
    }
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
        Self {
            size: Size::exact(height, width),
            scale: [0.08, 1.0],
            ratio: [0.75, 4.0 / 3.0],
            interpolation: InterpolationMode::Bilinear,
            antialias: true,
        }
    }

    pub(super) fn region(&self, h: i64, w: i64, rng: &mut dyn RngCore) -> Result<[i64; 4]> {
        if !matches!(self.size, Size::Exact { .. })
            || h <= 0
            || w <= 0
            || !valid_range(self.scale, 0.0, f64::MAX)
            || !valid_range(self.ratio, f64::MIN_POSITIVE, f64::MAX)
        {
            return Err(f::invalid("invalid size, scale, or ratio for random resized crop"));
        }
        let log_ratio = self.ratio.map(f64::ln);
        for _ in 0..10 {
            let area = h as f64 * w as f64 * sample(self.scale, rng);
            let aspect = sample(log_ratio, rng).exp();
            let width = (area * aspect).sqrt().round_ties_even() as i64;
            let height = (area / aspect).sqrt().round_ties_even() as i64;
            if width > 0 && height > 0 && width <= w && height <= h {
                return Ok([
                    rng.gen_range(0..=h - height),
                    rng.gen_range(0..=w - width),
                    height,
                    width,
                ]);
            }
        }
        let aspect = w as f64 / h as f64;
        let (height, width) = if aspect < self.ratio[0] {
            (((w as f64 / self.ratio[0]).round_ties_even() as i64).max(1), w)
        } else if aspect > self.ratio[1] {
            (h, ((h as f64 * self.ratio[1]).round_ties_even() as i64).max(1))
        } else {
            (h, w)
        };
        Ok([(h - height) / 2, (w - width) / 2, height, width])
    }
}

impl Transform for RandomResizedCrop {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let [_, h, w] = f::dimensions(img)?;
        let [top, left, h, w] = self.region(h, w, rng)?;
        f::resize(&f::crop(img, top, left, h, w)?, self.size, self.interpolation, self.antialias)
    }
}

impl Transform<DynamicImage> for RandomResizedCrop {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        let [top, left, h, w] = self.region(img.height().into(), img.width().into(), rng)?;
        f::pil::resize(&f::pil::crop(img, top, left, h, w)?, self.size, self.interpolation)
    }
}

pub(super) fn sample([low, high]: [f64; 2], rng: &mut dyn RngCore) -> f64 {
    if low == high {
        low
    } else {
        rng.gen_range(low..high)
    }
}

pub(super) fn valid_range([lo, hi]: [f64; 2], min: f64, max: f64) -> bool {
    lo >= min && lo <= hi && hi <= max && (hi - lo).is_finite()
}

#[derive(Debug, Clone, Copy)]
pub struct Grayscale(pub i64);

impl Transform for Grayscale {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        f::rgb_to_grayscale(img, self.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RandomGrayscale {
    pub p: f64,
}

impl Default for RandomGrayscale {
    fn default() -> Self {
        Self { p: 0.1 }
    }
}

impl Transform for RandomGrayscale {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        if probability(self.p, rng)? {
            f::rgb_to_grayscale(img, f::dimensions(img)?[0])
        } else {
            Ok(img.shallow_clone())
        }
    }
}

/// Optional ranges for torchvision's brightness, contrast, saturation and hue.
#[derive(Debug, Default, Clone, Copy)]
pub struct ColorJitter {
    pub brightness: Option<[f64; 2]>,
    pub contrast: Option<[f64; 2]>,
    pub saturation: Option<[f64; 2]>,
    pub hue: Option<[f64; 2]>,
}

type ColorAdjustment<T> = fn(&T, f64) -> Result<T>;

impl ColorJitter {
    fn adjust<T: ImageClone>(
        &self,
        img: &T,
        rng: &mut dyn RngCore,
        [brightness, contrast, saturation, hue]: [ColorAdjustment<T>; 4],
    ) -> Result<T> {
        let mut ops = [
            (self.brightness, brightness, 0.0, f64::MAX),
            (self.contrast, contrast, 0.0, f64::MAX),
            (self.saturation, saturation, 0.0, f64::MAX),
            (self.hue, hue, -0.5, 0.5),
        ];
        ops.shuffle(rng);
        let mut out = img.clone_image();
        for (range, adjust, min, max) in ops {
            if let Some(range) = range {
                if !valid_range(range, min, max) {
                    return Err(f::invalid("invalid color jitter range"));
                }
                out = adjust(&out, sample(range, rng))?;
            }
        }
        Ok(out)
    }
}

impl Transform for ColorJitter {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        self.adjust(
            img,
            rng,
            [f::adjust_brightness, f::adjust_contrast, f::adjust_saturation, f::adjust_hue],
        )
    }
}

impl Transform<DynamicImage> for ColorJitter {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        self.adjust(
            img,
            rng,
            [
                f::pil::adjust_brightness,
                f::pil::adjust_contrast,
                f::pil::adjust_saturation,
                f::pil::adjust_hue,
            ],
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GaussianBlur {
    pub kernel_size: [i64; 2],
    pub sigma: [f64; 2],
}

impl Transform for GaussianBlur {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        if !valid_range(self.sigma, f64::MIN_POSITIVE, f64::MAX) {
            return Err(f::invalid("invalid Gaussian blur sigma range"));
        }
        f::gaussian_blur(img, self.kernel_size, [sample(self.sigma, rng); 2])
    }
}

pub struct RandomApply<T = Tensor> {
    pub transforms: Compose<T>,
    pub p: f64,
}

impl<T: ImageClone> Transform<T> for RandomApply<T> {
    fn apply_with_rng(&self, img: &T, rng: &mut dyn RngCore) -> Result<T> {
        if probability(self.p, rng)? {
            self.transforms.apply_with_rng(img, rng)
        } else {
            Ok(img.clone_image())
        }
    }
}

#[derive(Debug, Clone)]
pub struct RandomRotation {
    pub degrees: [f64; 2],
    pub interpolation: InterpolationMode,
    pub expand: bool,
    pub center: Option<[f64; 2]>,
    pub fill: Option<Vec<f64>>,
}

impl RandomRotation {
    pub fn new(degrees: [f64; 2]) -> Self {
        Self {
            degrees,
            interpolation: InterpolationMode::Nearest,
            expand: false,
            center: None,
            fill: Some(vec![0.0]),
        }
    }
}

impl RandomRotation {
    pub(super) fn angle(&self, rng: &mut dyn RngCore) -> Result<f64> {
        if !valid_range(self.degrees, -f64::MAX, f64::MAX) {
            return Err(f::invalid("invalid rotation angle range"));
        }
        Ok(sample(self.degrees, rng))
    }
}

impl Transform for RandomRotation {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        f::rotate(
            img,
            self.angle(rng)?,
            self.interpolation,
            self.expand,
            self.center,
            self.fill.as_deref(),
        )
    }
}

#[derive(Debug, Clone)]
pub struct RandomAffine {
    pub degrees: [f64; 2],
    /// Maximum horizontal and vertical translations as fractions of image size.
    pub translate: [f64; 2],
    pub scale: [f64; 2],
    pub shear: [[f64; 2]; 2],
    pub interpolation: InterpolationMode,
    pub center: Option<[f64; 2]>,
    pub fill: Option<Vec<f64>>,
}

impl RandomAffine {
    pub fn new(degrees: [f64; 2]) -> Self {
        Self {
            degrees,
            translate: [0.0; 2],
            scale: [1.0; 2],
            shear: [[0.0; 2]; 2],
            interpolation: InterpolationMode::Nearest,
            center: None,
            fill: Some(vec![0.0]),
        }
    }
}

impl RandomAffine {
    pub(crate) fn parameters(&self, h: i64, w: i64, rng: &mut dyn RngCore) -> Result<f::Affine> {
        if !valid_range(self.degrees, -f64::MAX, f64::MAX)
            || !valid_range(self.scale, f64::MIN_POSITIVE, f64::MAX)
            || self.shear.iter().any(|&r| !valid_range(r, -f64::MAX, f64::MAX))
            || self.translate.iter().any(|v| !(0.0..=1.0).contains(v))
        {
            return Err(f::invalid("invalid random affine parameter range"));
        }
        let angle = sample(self.degrees, rng);
        let dx = self.translate[0] * w as f64;
        let dy = self.translate[1] * h as f64;
        Ok(f::Affine {
            angle,
            translate: [
                sample([-dx, dx], rng).round_ties_even(),
                sample([-dy, dy], rng).round_ties_even(),
            ],
            scale: sample(self.scale, rng),
            shear: self.shear.map(|range| sample(range, rng)),
            center: self.center,
        })
    }
}

impl Transform for RandomAffine {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let [_, h, w] = f::dimensions(img)?;
        f::affine(img, self.parameters(h, w, rng)?, self.interpolation, self.fill.as_deref())
    }
}

impl Transform<DynamicImage> for RandomAffine {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        let params = self.parameters(i64::from(img.height()), i64::from(img.width()), rng)?;
        f::pil::affine(img, params, self.interpolation, self.fill.as_deref())
    }
}

#[derive(Debug, Clone)]
pub enum ErasingValue {
    Constant(Vec<f64>),
    RandomNormal,
}

#[derive(Debug, Clone)]
pub struct RandomErasing {
    pub p: f64,
    pub scale: [f64; 2],
    pub ratio: [f64; 2],
    pub value: ErasingValue,
}

impl Default for RandomErasing {
    fn default() -> Self {
        Self {
            p: 0.5,
            scale: [0.02, 0.33],
            ratio: [0.3, 3.3],
            value: ErasingValue::Constant(vec![0.0]),
        }
    }
}

impl Transform for RandomErasing {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let [c, h, w] = f::dimensions(img)?;
        if !valid_range(self.scale, 0.0, 1.0)
            || !valid_range(self.ratio, f64::MIN_POSITIVE, f64::MAX)
        {
            return Err(f::invalid("invalid random erasing scale or ratio"));
        }
        if let ErasingValue::Constant(value) = &self.value {
            if value.len() != 1 && value.len() != c as usize {
                return Err(f::invalid("erase value must have one value or one value per channel"));
            }
        }
        if !probability(self.p, rng)? {
            return Ok(img.shallow_clone());
        }
        for _ in 0..10 {
            let area = h as f64 * w as f64 * sample(self.scale, rng);
            let aspect = sample(self.ratio.map(f64::ln), rng).exp();
            let height = (area * aspect).sqrt().round_ties_even() as i64;
            let width = (area / aspect).sqrt().round_ties_even() as i64;
            if height > 0 && height < h && width > 0 && width < w {
                let value = match &self.value {
                    ErasingValue::Constant(values) => {
                        Tensor::f_from_slice(values)?.f_view([-1, 1, 1])?
                    }
                    ErasingValue::RandomNormal => {
                        use rand::distributions::{Distribution, Open01};
                        let count =
                            [c, height, width].into_iter().try_fold(1usize, |count, dim| {
                                count
                                    .checked_mul(dim as usize)
                                    .ok_or_else(|| f::invalid("erase size overflow"))
                            })?;
                        let mut values = Vec::with_capacity(count);
                        while values.len() < count {
                            let u: f64 = Open01.sample(rng);
                            let v: f64 = Open01.sample(rng);
                            let radius = (-2.0 * u.ln()).sqrt();
                            let angle = std::f64::consts::TAU * v;
                            values.push((radius * angle.cos()) as f32);
                            if values.len() < count {
                                values.push((radius * angle.sin()) as f32);
                            }
                        }
                        Tensor::f_from_slice(&values)?.f_view([c, height, width])?
                    }
                };
                let top = rng.gen_range(0..=h - height);
                let left = rng.gen_range(0..=w - width);
                return f::erase(img, top, left, height, width, &value);
            }
        }
        Ok(img.shallow_clone())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct FiveCrop(pub i64, pub i64);

impl Transform<Tensor, [Tensor; 5]> for FiveCrop {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<[Tensor; 5]> {
        f::five_crop(img, self.0, self.1)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TenCrop {
    pub height: i64,
    pub width: i64,
    pub vertical_flip: bool,
}

impl Transform<Tensor, [Tensor; 10]> for TenCrop {
    fn apply_with_rng(&self, img: &Tensor, _: &mut dyn RngCore) -> Result<[Tensor; 10]> {
        f::ten_crop(img, self.height, self.width, self.vertical_flip)
    }
}

#[derive(Debug, Clone)]
pub struct RandomPerspective {
    pub distortion_scale: f64,
    pub p: f64,
    pub interpolation: InterpolationMode,
    pub fill: Option<Vec<f64>>,
}

impl Default for RandomPerspective {
    fn default() -> Self {
        Self {
            distortion_scale: 0.5,
            p: 0.5,
            interpolation: InterpolationMode::Bilinear,
            fill: Some(vec![0.0]),
        }
    }
}

type PerspectiveCorners = ([[f64; 2]; 4], [[f64; 2]; 4]);

impl RandomPerspective {
    pub(crate) fn parameters(
        &self,
        h: i64,
        w: i64,
        rng: &mut dyn RngCore,
    ) -> Result<Option<PerspectiveCorners>> {
        if !(0.0..=1.0).contains(&self.distortion_scale) {
            return Err(f::invalid("perspective distortion scale must be in [0, 1]"));
        }
        if !probability(self.p, rng)? || h < 2 || w < 2 || self.distortion_scale == 0.0 {
            return Ok(None);
        }
        let dx = (self.distortion_scale * (w / 2) as f64) as i64;
        let dy = (self.distortion_scale * (h / 2) as f64) as i64;
        let start = [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]];
        let end = start.map(|[x, y]| {
            let x = if x == 0 { rng.gen_range(0..=dx) } else { rng.gen_range(w - 1 - dx..w) };
            let y = if y == 0 { rng.gen_range(0..=dy) } else { rng.gen_range(h - 1 - dy..h) };
            [x, y]
        });
        // Some random draws coincide at the maximum distortion on small images.
        let convex = (0..4).all(|i| {
            let [a, b, c] = [end[i], end[(i + 1) % 4], end[(i + 2) % 4]];
            i128::from(b[0] - a[0]) * i128::from(c[1] - b[1])
                > i128::from(b[1] - a[1]) * i128::from(c[0] - b[0])
        });
        if !convex {
            return Ok(None);
        }
        let points = |points: [[i64; 2]; 4]| points.map(|p| p.map(|n| n as f64));
        Ok(Some((points(start), points(end))))
    }
}

impl Transform for RandomPerspective {
    fn apply_with_rng(&self, img: &Tensor, rng: &mut dyn RngCore) -> Result<Tensor> {
        let [_, h, w] = f::dimensions(img)?;
        match self.parameters(h, w, rng)? {
            Some((start, end)) => {
                f::perspective(img, start, end, self.interpolation, self.fill.as_deref())
            }
            None => Ok(img.shallow_clone()),
        }
    }
}

impl Transform<DynamicImage> for RandomPerspective {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        match self.parameters(i64::from(img.height()), i64::from(img.width()), rng)? {
            Some((start, end)) => {
                f::pil::perspective(img, start, end, self.interpolation, self.fill.as_deref())
            }
            None => Ok(img.clone()),
        }
    }
}

impl Transform<DynamicImage> for Grayscale {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<DynamicImage> {
        f::pil::rgb_to_grayscale(img, self.0)
    }
}

impl Transform<DynamicImage> for RandomGrayscale {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        if probability(self.p, rng)? {
            f::pil::rgb_to_grayscale(img, i64::from(img.color().channel_count()))
        } else {
            Ok(img.clone())
        }
    }
}

impl Transform<DynamicImage> for GaussianBlur {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        if !valid_range(self.sigma, f64::MIN_POSITIVE, f64::MAX) {
            return Err(f::invalid("invalid Gaussian blur sigma range"));
        }
        f::pil::gaussian_blur(img, self.kernel_size, [sample(self.sigma, rng); 2])
    }
}

impl Transform<DynamicImage> for RandomRotation {
    fn apply_with_rng(&self, img: &DynamicImage, rng: &mut dyn RngCore) -> Result<DynamicImage> {
        if !valid_range(self.degrees, -f64::MAX, f64::MAX) {
            return Err(f::invalid("invalid rotation angle range"));
        }
        f::pil::rotate(
            img,
            sample(self.degrees, rng),
            self.interpolation,
            self.expand,
            self.center,
            self.fill.as_deref(),
        )
    }
}

impl Transform<DynamicImage, [DynamicImage; 5]> for FiveCrop {
    fn apply_with_rng(&self, img: &DynamicImage, _: &mut dyn RngCore) -> Result<[DynamicImage; 5]> {
        f::pil::five_crop(img, self.0, self.1)
    }
}

impl Transform<DynamicImage, [DynamicImage; 10]> for TenCrop {
    fn apply_with_rng(
        &self,
        img: &DynamicImage,
        _: &mut dyn RngCore,
    ) -> Result<[DynamicImage; 10]> {
        f::pil::ten_crop(img, self.height, self.width, self.vertical_flip)
    }
}
