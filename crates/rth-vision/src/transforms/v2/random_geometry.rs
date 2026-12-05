//! Random spatial transforms that share one parameter draw across a structured sample.

use std::io;

use image::DynamicImage;
use rand::{
    Rng, RngExt,
    seq::{IndexedRandom, SliceRandom},
};
use rth::{Kind, Result, Tensor};

use super::{InterpolationMode, PaddingMode, Size, Transform};
use crate::transforms::functional as f;
use crate::transforms::transforms::{probability, sample, valid_range};
use crate::tv_tensors::{BoxFormat, Sample, Video};

trait SpatialInput: Sized {
    fn spatial_size(&self) -> Result<[i64; 2]>;
    fn resized(&self, size: Size, filter: InterpolationMode, antialias: bool) -> Result<Self>;
    fn padded(&self, padding: [i64; 4], mode: PaddingMode) -> Result<Self>;
}

impl SpatialInput for Tensor {
    fn spatial_size(&self) -> Result<[i64; 2]> {
        let [_, h, w] = f::dimensions(self)?;
        Ok([h, w])
    }

    fn resized(&self, size: Size, filter: InterpolationMode, antialias: bool) -> Result<Self> {
        f::resize_v2(self, size, filter, antialias)
    }

    fn padded(&self, padding: [i64; 4], mode: PaddingMode) -> Result<Self> {
        if padding == [0; 4] {
            return Ok(self.shallow_clone());
        }
        f::pad(self, padding, mode)
    }
}

impl SpatialInput for DynamicImage {
    fn spatial_size(&self) -> Result<[i64; 2]> {
        if self.width() == 0 || self.height() == 0 {
            return Err(f::invalid("expected nonempty image dimensions"));
        }
        Ok([self.height().into(), self.width().into()])
    }

    fn resized(&self, size: Size, filter: InterpolationMode, _: bool) -> Result<Self> {
        f::pil::resize(self, size, filter)
    }

    fn padded(&self, padding: [i64; 4], mode: PaddingMode) -> Result<Self> {
        f::pil::pad(self, padding, mode)
    }
}

impl SpatialInput for Video {
    fn spatial_size(&self) -> Result<[i64; 2]> {
        Ok(self.canvas_size())
    }

    fn resized(&self, size: Size, filter: InterpolationMode, antialias: bool) -> Result<Self> {
        Self::new(self.tensor().resized(size, filter, antialias)?)
    }

    fn padded(&self, padding: [i64; 4], mode: PaddingMode) -> Result<Self> {
        Self::new(self.tensor().padded(padding, mode)?)
    }
}

impl SpatialInput for Sample {
    fn spatial_size(&self) -> Result<[i64; 2]> {
        Ok(self.canvas_size())
    }

    fn resized(&self, size: Size, filter: InterpolationMode, antialias: bool) -> Result<Self> {
        self.resize(size, filter, antialias)
    }

    fn padded(&self, padding: [i64; 4], mode: PaddingMode) -> Result<Self> {
        self.pad(padding, mode)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RandomResize {
    pub min_size: i64,
    /// Exclusive upper bound on the sampled short edge.
    pub max_size: i64,
    pub interpolation: InterpolationMode,
    pub antialias: bool,
}

impl RandomResize {
    pub fn new(min_size: i64, max_size: i64) -> Self {
        Self { min_size, max_size, interpolation: InterpolationMode::Bilinear, antialias: true }
    }
}

impl<I: SpatialInput> Transform<I> for RandomResize {
    fn apply_with_rng(&self, input: &I, rng: &mut dyn Rng) -> Result<I> {
        if self.min_size <= 0 || self.min_size >= self.max_size {
            return Err(f::invalid("random resize requires 0 < min_size < max_size"));
        }
        input.resized(
            Size::short_edge(rng.random_range(self.min_size..self.max_size)),
            self.interpolation,
            self.antialias,
        )
    }
}

#[derive(Debug, Clone)]
pub struct RandomShortestSize {
    pub min_sizes: Vec<i64>,
    pub max_size: Option<i64>,
    pub interpolation: InterpolationMode,
    pub antialias: bool,
}

impl RandomShortestSize {
    pub fn new(min_sizes: Vec<i64>, max_size: Option<i64>) -> Self {
        Self { min_sizes, max_size, interpolation: InterpolationMode::Bilinear, antialias: true }
    }
}

impl<I: SpatialInput> Transform<I> for RandomShortestSize {
    fn apply_with_rng(&self, input: &I, rng: &mut dyn Rng) -> Result<I> {
        if self.min_sizes.iter().any(|&size| size <= 0)
            || self.max_size.is_some_and(|size| size <= 0)
        {
            return Err(f::invalid("random shortest size requires positive sizes"));
        }
        let short = *self
            .min_sizes
            .choose(rng)
            .ok_or_else(|| f::invalid("provide at least one short edge"))?;
        let [h, w] = input.spatial_size()?;
        let mut scale = short as f64 / h.min(w) as f64;
        if let Some(max) = self.max_size {
            scale = scale.min(max as f64 / h.max(w) as f64);
        }
        input.resized(scaled_size([h, w], scale)?, self.interpolation, self.antialias)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ScaleJitter {
    pub target_size: [i64; 2],
    pub scale_range: [f64; 2],
    pub interpolation: InterpolationMode,
    pub antialias: bool,
}

impl ScaleJitter {
    pub fn new(target_size: [i64; 2]) -> Self {
        Self {
            target_size,
            scale_range: [0.1, 2.0],
            interpolation: InterpolationMode::Bilinear,
            antialias: true,
        }
    }
}

impl<I: SpatialInput> Transform<I> for ScaleJitter {
    fn apply_with_rng(&self, input: &I, rng: &mut dyn Rng) -> Result<I> {
        if self.target_size.iter().any(|&size| size <= 0)
            || !valid_range(self.scale_range, f64::MIN_POSITIVE, f64::MAX)
        {
            return Err(f::invalid("invalid scale jitter target or scale range"));
        }
        let [h, w] = input.spatial_size()?;
        let [target_h, target_w] = self.target_size;
        // Match the axis ordering used by torchvision's ScaleJitter.
        let ratio = (target_w as f64 / h as f64).min(target_h as f64 / w as f64);
        let out = scaled_size([h, w], ratio * sample(self.scale_range, rng))?;
        input.resized(out, self.interpolation, self.antialias)
    }
}

fn scaled_size([h, w]: [i64; 2], factor: f64) -> Result<Size> {
    let dimensions = [h as f64 * factor, w as f64 * factor];
    if dimensions.iter().any(|&x| !x.is_finite() || x < 1.0 || x >= i64::MAX as f64) {
        return Err(f::invalid("scaled dimensions must be positive and fit i64"));
    }
    Ok(Size::exact(dimensions[0] as i64, dimensions[1] as i64))
}

#[derive(Debug, Clone, Copy)]
pub struct RandomZoomOut {
    pub side_range: [f64; 2],
    pub p: f64,
    pub fill: f64,
}

impl Default for RandomZoomOut {
    fn default() -> Self {
        Self { side_range: [1.0, 4.0], p: 0.5, fill: 0.0 }
    }
}

impl<I: SpatialInput> Transform<I> for RandomZoomOut {
    fn apply_with_rng(&self, input: &I, rng: &mut dyn Rng) -> Result<I> {
        if !valid_range(self.side_range, 1.0, f64::MAX) || !self.fill.is_finite() {
            return Err(f::invalid("invalid zoom-out range or fill"));
        }
        let padding = if probability(self.p, rng)? {
            let [h, w] = input.spatial_size()?;
            let Size::Exact { height, width } = scaled_size([h, w], sample(self.side_range, rng))?
            else {
                unreachable!();
            };
            let (extra_x, extra_y) = (width - w, height - h);
            let x = (rng.random_range(0.0..1.0) * extra_x as f64) as i64;
            let y = (rng.random_range(0.0..1.0) * extra_y as f64) as i64;
            [x, y, extra_x - x, extra_y - y]
        } else {
            [0; 4]
        };
        input.padded(padding, PaddingMode::Constant(self.fill))
    }
}

/// Pads the right and bottom edges until both spatial dimensions reach `size`.
#[derive(Debug, Clone, Copy)]
pub struct PadToShortEdge {
    pub size: i64,
    pub mode: PaddingMode,
}

impl<I: SpatialInput> Transform<I> for PadToShortEdge {
    fn apply_with_rng(&self, input: &I, _: &mut dyn Rng) -> Result<I> {
        if self.size <= 0 {
            return Err(f::invalid("pad-to-short-edge size must be positive"));
        }
        let [h, w] = input.spatial_size()?;
        input.padded([0, 0, (self.size - w).max(0), (self.size - h).max(0)], self.mode)
    }
}

/// Applies normalized source-coordinate offsets in `[1, H, W, 2]` layout.
pub fn elastic_transform(
    input: &Tensor,
    displacement: &Tensor,
    interpolation: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<Tensor> {
    let [_, h, w] = f::dimensions(input)?;
    if displacement.size() != [1, h, w, 2] || !f::float_kind(displacement.f_kind()?) {
        return Err(f::invalid("elastic displacement must be a float [1, H, W, 2] tensor"));
    }
    let kind = if input.f_kind()? == Kind::Double { Kind::Double } else { Kind::Float };
    let options = (kind, input.device());
    let axis = |len: i64| {
        Tensor::f_arange(len, options)?
            .f_add_scalar(0.5)?
            .f_mul_scalar(2.0 / len as f64)?
            .f_sub_scalar(1.0)
    };
    let x = axis(w)?.f_view([1, w])?.f_expand([h, w], true)?;
    let y = axis(h)?.f_view([h, 1])?.f_expand([h, w], true)?;
    let grid = Tensor::f_stack(&[x, y], -1)?;
    let displacement = displacement.f_to_device(options.1)?.f_to_kind(kind)?.f_squeeze_dim(0)?;
    f::sample_grid(input, grid.f_add(&displacement)?, interpolation, fill)
}

#[derive(Debug, Clone)]
pub struct ElasticTransform {
    /// Horizontal and vertical displacement strengths.
    pub alpha: [f64; 2],
    /// Horizontal and vertical smoothing sigmas.
    pub sigma: [f64; 2],
    pub interpolation: InterpolationMode,
    pub fill: Option<Vec<f64>>,
}

impl Default for ElasticTransform {
    fn default() -> Self {
        Self {
            alpha: [50.0; 2],
            sigma: [5.0; 2],
            interpolation: InterpolationMode::Bilinear,
            fill: Some(vec![0.0]),
        }
    }
}

impl ElasticTransform {
    pub fn displacement(&self, [h, w]: [i64; 2], rng: &mut dyn Rng) -> Result<Tensor> {
        if h <= 0
            || w <= 0
            || self.alpha.into_iter().chain(self.sigma).any(|v| !v.is_finite() || v < 0.0)
        {
            return Err(f::invalid("invalid elastic displacement parameters"));
        }
        let len = usize::try_from(i128::from(h) * i128::from(w))
            .map_err(|_| f::invalid("elastic image dimensions overflow"))?;
        let mut fields = Vec::with_capacity(2);
        for axis in 0..2 {
            let mut noise = Vec::new();
            noise.try_reserve_exact(len).map_err(io::Error::other)?;
            noise.extend((0..len).map(|_| rng.random_range(-1.0f32..1.0)));
            let noise = Tensor::f_from_slice(&noise)?.f_view([1, 1, h, w])?;
            let sigma = self.sigma[axis];
            let noise = if sigma > 0.0 {
                let kernel = (8.0 * sigma + 1.0) as i64 | 1;
                let [sx, sy] = self.sigma;
                f::gaussian_blur(
                    &noise,
                    [if sy > 0.0 { kernel } else { 1 }, if sx > 0.0 { kernel } else { 1 }],
                    [if sy > 0.0 { sy } else { 1.0 }, if sx > 0.0 { sx } else { 1.0 }],
                )?
            } else {
                noise
            };
            let dimension = if axis == 0 { w } else { h };
            fields.push(noise.f_mul_scalar(self.alpha[axis] / dimension as f64)?);
        }
        Tensor::f_cat(&fields, 1)?.f_permute([0, 2, 3, 1])
    }
}

impl Transform for ElasticTransform {
    fn apply_with_rng(&self, input: &Tensor, rng: &mut dyn Rng) -> Result<Tensor> {
        let displacement = self.displacement(input.spatial_size()?, rng)?;
        elastic_transform(input, &displacement, self.interpolation, self.fill.as_deref())
    }
}

impl Transform<Video> for ElasticTransform {
    fn apply_with_rng(&self, input: &Video, rng: &mut dyn Rng) -> Result<Video> {
        Video::new(self.apply_with_rng(input.tensor(), rng)?)
    }
}

impl Transform<DynamicImage> for ElasticTransform {
    fn apply_with_rng(&self, input: &DynamicImage, rng: &mut dyn Rng) -> Result<DynamicImage> {
        use f::PilImageMode;
        let img = f::pil_to_tensor(input)?;
        let result = self.apply_with_rng(&img, rng)?;
        let mode = match input {
            DynamicImage::ImageRgb32F(_) => Some(PilImageMode::Rgb32F),
            DynamicImage::ImageRgba32F(_) => Some(PilImageMode::Rgba32F),
            _ => None,
        };
        f::to_pil_image(&result, mode)
    }
}

impl Transform<Sample> for ElasticTransform {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn Rng) -> Result<Sample> {
        let displacement = self.displacement(input.canvas_size(), rng)?;
        input.elastic_transform(&displacement, self.interpolation, self.fill.as_deref())
    }
}

#[derive(Debug, Clone)]
pub struct RandomIoUCrop {
    pub scale: [f64; 2],
    pub aspect_ratio: [f64; 2],
    pub sampler_options: Vec<f64>,
    pub trials: usize,
}

impl Default for RandomIoUCrop {
    fn default() -> Self {
        Self {
            scale: [0.3, 1.0],
            aspect_ratio: [0.5, 2.0],
            sampler_options: vec![0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0],
            trials: 40,
        }
    }
}

impl Transform<Sample> for RandomIoUCrop {
    fn apply_with_rng(&self, input: &Sample, rng: &mut dyn Rng) -> Result<Sample> {
        if !valid_range(self.scale, f64::MIN_POSITIVE, 1.0)
            || !valid_range(self.aspect_ratio, f64::MIN_POSITIVE, f64::MAX)
            || self.sampler_options.is_empty()
            || self.sampler_options.iter().any(|n| !(0.0..=1.0).contains(n))
            || self.trials == 0
        {
            return Err(f::invalid("invalid RandomIoUCrop configuration"));
        }
        let bboxes =
            input.boxes().ok_or_else(|| f::invalid("RandomIoUCrop requires bounding boxes"))?;
        let boxes = bboxes.convert(BoxFormat::Xyxy)?;
        let boxes = boxes
            .tensor()
            .f_to_device(rth::Device::Cpu)?
            .f_to_kind(Kind::Double)?
            .f_reshape([-1])?;
        let values: Vec<f64> = boxes.try_into()?;
        if values.is_empty() {
            return Ok(input.shallow_clone());
        }
        let [h, w] = input.canvas_size();
        let mut options = self.sampler_options.clone();
        options.shuffle(rng);
        // Try each threshold once. This bounds the retry cost even when all
        // configured thresholds are impossible for a sample.
        for threshold in options {
            if threshold == 1.0 {
                break;
            }
            for _ in 0..self.trials {
                let cw = (w as f64 * sample(self.scale, rng)) as i64;
                let ch = (h as f64 * sample(self.scale, rng)) as i64;
                if cw <= 0
                    || ch <= 0
                    || !(self.aspect_ratio[0]..=self.aspect_ratio[1])
                        .contains(&(cw as f64 / ch as f64))
                {
                    continue;
                }
                let left = (rng.random_range(0.0..1.0) * (w - cw) as f64) as i64;
                let top = (rng.random_range(0.0..1.0) * (h - ch) as f64) as i64;
                let crop = [left as f64, top as f64, (left + cw) as f64, (top + ch) as f64];
                let mut best = 0.0f64;
                let selected: Vec<i64> = values
                    .chunks_exact(4)
                    .enumerate()
                    .filter_map(|(i, bbox)| {
                        let [x1, y1, x2, y2] = [bbox[0], bbox[1], bbox[2], bbox[3]];
                        let (cx, cy) = ((x1 + x2) / 2.0, (y1 + y2) / 2.0);
                        if !(crop[0] < cx && cx < crop[2] && crop[1] < cy && cy < crop[3]) {
                            return None;
                        }
                        let width = (crop[2].min(x2) - crop[0].max(x1)).max(0.0);
                        let height = (crop[3].min(y2) - crop[1].max(y1)).max(0.0);
                        let intersection = width * height;
                        let union = cw as f64 * ch as f64 + (x2 - x1).max(0.0) * (y2 - y1).max(0.0)
                            - intersection;
                        best = best.max(intersection / union);
                        Some(i as i64)
                    })
                    .collect();
                if !selected.is_empty() && best >= threshold {
                    let indices = Tensor::f_from_slice(&selected)?;
                    return input.select_instances(&indices)?.crop(top, left, ch, cw);
                }
            }
        }
        Ok(input.shallow_clone())
    }
}
