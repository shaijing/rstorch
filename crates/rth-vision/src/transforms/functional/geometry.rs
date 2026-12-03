use rth::{Kind, Result, Tensor};

use super::{dimensions, float_kind, invalid};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Size {
    Exact { height: i64, width: i64 },
    ShortEdge { size: i64, max_size: Option<i64> },
}

impl Size {
    pub const fn exact(height: i64, width: i64) -> Self {
        Self::Exact { height, width }
    }

    pub const fn short_edge(size: i64) -> Self {
        Self::ShortEdge { size, max_size: None }
    }

    pub(super) fn output(self, height: i64, width: i64) -> Result<[i64; 2]> {
        let target = match self {
            Self::Exact { height, width } => [height, width],
            Self::ShortEdge { size, max_size } => {
                if size <= 0 || max_size.is_some_and(|max| max <= size) || height <= 0 || width <= 0
                {
                    return Err(invalid("invalid short edge, max size, or input dimensions"));
                }
                let (short, long) = (i128::from(height.min(width)), i128::from(height.max(width)));
                let mut new_short = i128::from(size);
                let mut new_long = new_short * long / short;
                if let Some(max) = max_size.map(i128::from).filter(|&max| new_long > max) {
                    new_short = max * new_short / new_long;
                    new_long = max;
                }
                let short =
                    i64::try_from(new_short).map_err(|_| invalid("resize size overflow"))?;
                let long = i64::try_from(new_long).map_err(|_| invalid("resize size overflow"))?;
                if height <= width {
                    [short, long]
                } else {
                    [long, short]
                }
            }
        };
        if target.iter().any(|&n| n <= 0) {
            return Err(invalid("resized height and width must be positive"));
        }
        Ok(target)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum InterpolationMode {
    Nearest,
    NearestExact,
    #[default]
    Bilinear,
    Bicubic,
    Box,
    Hamming,
    Lanczos,
}

/// Resizes a tensor with torchvision's tensor interpolation conventions.
pub fn resize(
    img: &Tensor,
    size: Size,
    mode: InterpolationMode,
    antialias: bool,
) -> Result<Tensor> {
    resize_impl(img, size, mode, antialias, false)
}

pub(crate) fn resize_v2(
    img: &Tensor,
    size: Size,
    mode: InterpolationMode,
    antialias: bool,
) -> Result<Tensor> {
    resize_impl(img, size, mode, antialias, true)
}

fn resize_impl(
    img: &Tensor,
    size: Size,
    mode: InterpolationMode,
    antialias: bool,
    v2: bool,
) -> Result<Tensor> {
    let [channels, height, width] = dimensions(img)?;
    use InterpolationMode::*;
    if matches!(mode, Box | Hamming) || (!v2 && mode == Lanczos) {
        return Err(invalid("unsupported interpolation mode for tensor resize"));
    }
    if mode == Lanczos && !antialias {
        return Err(invalid("Lanczos tensor resize requires antialiasing"));
    }
    let target = size.output(height, width)?;
    if target == [height, width] {
        return Ok(img.shallow_clone());
    }
    let mut shape = img.size();
    let rank = shape.len();
    shape[rank - 2..].copy_from_slice(&target);
    let kind = img.f_kind()?;
    if img.numel() == 0 {
        return Tensor::f_empty(shape, (kind, img.device()));
    }
    let input = img.f_reshape([-1, channels, height, width])?;
    let native_u8 = v2
        && kind == Kind::Uint8
        && (matches!(mode, Nearest | NearestExact)
            || (img.device() == rth::Device::Cpu
                && (matches!(mode, Bicubic | Lanczos)
                    || (mode == Bilinear && native_bilinear_u8()))));
    let native = matches!(kind, Kind::Float | Kind::Double) || native_u8;
    let input = if native { input } else { input.f_to_kind(Kind::Float)? };
    let result = match mode {
        Nearest => input.f_upsample_nearest2d(target, None, None)?,
        NearestExact => input.f_internal_upsample_nearest_exact2d(target, None, None)?,
        Bilinear if antialias => {
            input.f_internal_upsample_bilinear2d_aa(target, false, None, None)?
        }
        Bicubic if antialias => {
            input.f_internal_upsample_bicubic2d_aa(target, false, None, None)?
        }
        Bilinear => input.f_upsample_bilinear2d(target, false, None, None)?,
        Bicubic => input.f_upsample_bicubic2d(target, false, None, None)?,
        Lanczos => input.f_internal_upsample_lanczos2d_aa(target, false, None, None)?,
        _ => unreachable!(),
    };
    let result = if !native && !float_kind(kind) { result.f_round()? } else { result };
    let result = if kind == Kind::Uint8 && !native { result.f_clamp(0, 255)? } else { result };
    result.f_to_kind(kind)?.f_reshape(shape)
}

fn native_bilinear_u8() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        cfg!(target_arch = "aarch64")
    }
}

pub fn horizontal_flip(img: &Tensor) -> Result<Tensor> {
    dimensions(img)?;
    img.f_flip([-1])
}

pub fn vertical_flip(img: &Tensor) -> Result<Tensor> {
    dimensions(img)?;
    img.f_flip([-2])
}

pub use horizontal_flip as hflip;
pub use vertical_flip as vflip;

pub(super) fn crop_axis(start: i64, size: i64, limit: i64) -> Result<(i64, i64, i64, i64)> {
    if size <= 0 {
        return Err(invalid("crop dimensions must be positive"));
    }
    let end = start.checked_add(size).ok_or_else(|| invalid("crop position overflow"))?;
    let before = start.saturating_neg().min(size).max(0);
    let first = start.clamp(0, limit);
    let len = end.clamp(0, limit) - first;
    Ok((first, len, before, size - before - len))
}

/// Crops a rectangle, filling regions outside the image with zeros.
pub fn crop(img: &Tensor, top: i64, left: i64, height: i64, width: i64) -> Result<Tensor> {
    let [_, h, w] = dimensions(img)?;
    let (y, dy, pad_top, bottom) = crop_axis(top, height, h)?;
    let (x, dx, pad_left, right) = crop_axis(left, width, w)?;
    if dy == 0 || dx == 0 {
        let mut shape = img.size();
        let rank = shape.len();
        shape[rank - 2..].copy_from_slice(&[height, width]);
        return Tensor::f_zeros(shape, (img.f_kind()?, img.device()));
    }
    let out = img.f_narrow(-2, y, dy)?.f_narrow(-1, x, dx)?;
    if [pad_left, right, pad_top, bottom] == [0; 4] {
        Ok(out)
    } else {
        out.f_constant_pad_nd([pad_left, right, pad_top, bottom])
    }
}

// Python round() applies ties-to-even to positive half-pixel offsets.
// Oversized center crops first pad the smaller image on both sides.
pub(crate) fn center_offset(input: i64, output: i64) -> i64 {
    let diff = input - output;
    if diff < 0 {
        diff / 2
    } else {
        diff / 2 + i64::from(diff % 4 == 3)
    }
}

pub fn center_crop(img: &Tensor, height: i64, width: i64) -> Result<Tensor> {
    let [_, h, w] = dimensions(img)?;
    if height <= 0 || width <= 0 {
        return Err(invalid("crop dimensions must be positive"));
    }
    crop(img, center_offset(h, height), center_offset(w, width), height, width)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PaddingMode {
    Constant(f64),
    Edge,
    Reflect,
    Symmetric,
}

pub(super) fn padding_axis(before: i64, after: i64, len: i64) -> Result<(i64, i64, i64, i64)> {
    let start = before.saturating_neg().max(0);
    let end = len.saturating_sub(after.saturating_neg().max(0));
    if start >= end {
        return Err(invalid("negative padding removes the entire image dimension"));
    }
    let kept = end - start;
    let (before, after) = (before.max(0), after.max(0));
    before
        .checked_add(kept)
        .and_then(|n| n.checked_add(after))
        .ok_or_else(|| invalid("padding size overflow"))?;
    Ok((start, kept, before, after))
}

/// Pads in `[left, top, right, bottom]` order. Negative values remove pixels.
pub fn pad(img: &Tensor, padding: [i64; 4], mode: PaddingMode) -> Result<Tensor> {
    let [_, h, w] = dimensions(img)?;
    let [left, top, right, bottom] = padding;
    let (x, w, left, right) = padding_axis(left, right, w)?;
    let (y, h, top, bottom) = padding_axis(top, bottom, h)?;
    let img = img.f_narrow(-2, y, h)?.f_narrow(-1, x, w)?;
    if let PaddingMode::Constant(fill) = mode {
        return img.f_pad([left, right, top, bottom], "constant", fill);
    }
    let indices = |before: i64, after: i64, len: i64| {
        let end = len.checked_add(after).ok_or_else(|| invalid("padding size overflow"))?;
        end.checked_add(before).ok_or_else(|| invalid("padding size overflow"))?;
        if mode == PaddingMode::Reflect && (before >= len || after >= len) {
            return Err(invalid("reflect padding must be smaller than the image dimension"));
        }
        let positions = Tensor::f_arange_start(-before, end, (Kind::Int64, img.device()))?;
        match mode {
            PaddingMode::Edge => positions.f_clamp(0, len - 1),
            PaddingMode::Reflect => {
                let pos = positions.f_abs()?;
                let high = pos.f_gt(len - 1)?;
                pos.f_rsub_scalar(len - 1)?.f_add_scalar(len - 1)?.f_where_self(&high, &pos)
            }
            PaddingMode::Symmetric => {
                let period = len.checked_mul(2).ok_or_else(|| invalid("padding size overflow"))?;
                let pos = positions.f_remainder(period)?;
                pos.f_rsub_scalar(period - 1)?.f_minimum(&pos)
            }
            PaddingMode::Constant(_) => unreachable!(),
        }
    };
    img.f_index_select(-2, &indices(top, bottom, h)?)?.f_index_select(-1, &indices(left, right, w)?)
}

pub fn resized_crop(
    img: &Tensor,
    top: i64,
    left: i64,
    height: i64,
    width: i64,
    size: Size,
    mode: InterpolationMode,
    antialias: bool,
) -> Result<Tensor> {
    resize(&crop(img, top, left, height, width)?, size, mode, antialias)
}

pub fn five_crop(img: &Tensor, height: i64, width: i64) -> Result<[Tensor; 5]> {
    let [_, h, w] = dimensions(img)?;
    if height <= 0 || width <= 0 || height > h || width > w {
        return Err(invalid("five_crop requires a positive crop that fits the image"));
    }
    Ok([
        crop(img, 0, 0, height, width)?,
        crop(img, 0, w - width, height, width)?,
        crop(img, h - height, 0, height, width)?,
        crop(img, h - height, w - width, height, width)?,
        center_crop(img, height, width)?,
    ])
}

pub fn ten_crop(img: &Tensor, height: i64, width: i64, vertical: bool) -> Result<[Tensor; 10]> {
    let [a, b, c, d, e] = five_crop(img, height, width)?;
    let img = if vertical { vflip(img)? } else { hflip(img)? };
    let [f, g, h, i, j] = five_crop(&img, height, width)?;
    Ok([a, b, c, d, e, f, g, h, i, j])
}

/// Replaces the rectangle with a broadcastable tensor, leaving the source unchanged.
pub fn erase(
    img: &Tensor,
    top: i64,
    left: i64,
    height: i64,
    width: i64,
    value: &Tensor,
) -> Result<Tensor> {
    let [_, h, w] = dimensions(img)?;
    if top < 0 || left < 0 || height <= 0 || width <= 0 || top > h - height || left > w - width {
        return Err(invalid("erase rectangle must fit inside the image"));
    }
    let slice = img.f_narrow(-2, top, height)?;
    let patch = slice.f_narrow(-1, left, width)?;
    let value = value.f_to_device(img.device())?.f_to_kind(img.f_kind()?)?.f_expand_as(&patch)?;
    let slice = slice.f_slice_scatter(&value, -1, left, left + width, 1)?;
    img.f_slice_scatter(&slice, -2, top, top + height, 1)
}
