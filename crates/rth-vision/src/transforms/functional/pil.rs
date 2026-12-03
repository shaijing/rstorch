//! Transforms on decoded 8-bit images with Pillow-style sampling and rounding.

use image::DynamicImage;
use rth::Result;

use super::{center_offset, crop_axis, invalid, InterpolationMode, Size};
mod color;
mod warp;
pub use color::*;
pub use warp::*;

pub fn resize(img: &DynamicImage, size: Size, mode: InterpolationMode) -> Result<DynamicImage> {
    if !byte_image(img) {
        use image::imageops::FilterType;
        let [height, width] = size.output(i64::from(img.height()), i64::from(img.width()))?;
        let width = u32::try_from(width).map_err(|_| invalid("resize width exceeds u32"))?;
        let height = u32::try_from(height).map_err(|_| invalid("resize height exceeds u32"))?;
        let filter = match mode {
            InterpolationMode::Nearest | InterpolationMode::NearestExact => FilterType::Nearest,
            InterpolationMode::Bilinear => FilterType::Triangle,
            InterpolationMode::Bicubic => FilterType::CatmullRom,
            InterpolationMode::Lanczos => FilterType::Lanczos3,
            _ => return Err(invalid("this filter requires an 8-bit decoded image")),
        };
        return Ok(img.resize_exact(width, height, filter));
    }
    let (w, h, channels) = layout(img)?;
    let [out_h, out_w] = size.output(h as i64, w as i64)?;
    let ow = u32::try_from(out_w).map_err(|_| invalid("resize width exceeds u32"))? as usize;
    let oh = u32::try_from(out_h).map_err(|_| invalid("resize height exceeds u32"))? as usize;
    if (w, h) == (ow, oh) {
        return Ok(img.clone());
    }

    // Pillow premultiplies alpha while interpolating LA and RGBA images.
    let alpha = channels == 2 || channels == 4;
    let nearest = matches!(mode, InterpolationMode::Nearest | InterpolationMode::NearestExact);
    let mut output = allocate(ow, oh, channels)?;
    if nearest {
        let xs = nearest_positions(w, ow);
        for (row, y) in output.chunks_exact_mut(ow * channels).zip(nearest_positions(h, oh)) {
            for (pixel, &x) in row.chunks_exact_mut(channels).zip(&xs) {
                let src = (y * w + x) * channels;
                pixel.copy_from_slice(&img.as_bytes()[src..src + channels]);
            }
        }
    } else {
        let mut premultiplied;
        let source = if alpha {
            premultiplied = img.as_bytes().to_vec();
            premultiply(&mut premultiplied, channels);
            &premultiplied[..]
        } else {
            img.as_bytes()
        };
        let mut horizontal;
        let source = if w != ow {
            let weights = coefficients(w, ow, mode);
            horizontal = allocate(ow, h, channels)?;
            for (row, dst) in horizontal.chunks_exact_mut(ow * channels).enumerate() {
                for (x, (start, weights)) in weights.iter().enumerate() {
                    for c in 0..channels {
                        let start = (row * w + start) * channels + c;
                        dst[x * channels + c] = weighted(source, start, channels, weights);
                    }
                }
            }
            &horizontal[..]
        } else {
            source
        };
        if h == oh {
            output.copy_from_slice(source);
        } else {
            for (row, (start, weights)) in
                output.chunks_exact_mut(ow * channels).zip(coefficients(h, oh, mode))
            {
                for (x, value) in row.iter_mut().enumerate() {
                    *value = weighted(source, start * ow * channels + x, ow * channels, &weights);
                }
            }
        }
        if alpha {
            unpremultiply(&mut output, channels);
        }
    }
    from_raw(ow as u32, oh as u32, channels, output)
}

pub fn crop(
    img: &DynamicImage,
    top: i64,
    left: i64,
    height: i64,
    width: i64,
) -> Result<DynamicImage> {
    if !byte_image(img) {
        let input = super::pil_to_tensor(img)?;
        return restore_tensor(img, &super::crop(&input, top, left, height, width)?);
    }
    let (w, h, channels) = layout(img)?;
    let (x, dx, pad_left, _) = crop_axis(left, width, w as i64)?;
    let (y, dy, pad_top, _) = crop_axis(top, height, h as i64)?;
    let ow = u32::try_from(width).map_err(|_| invalid("crop width exceeds u32"))?;
    let oh = u32::try_from(height).map_err(|_| invalid("crop height exceeds u32"))?;
    let mut output = allocate(ow as usize, oh as usize, channels)?;
    if dx != 0 {
        let span = dx as usize * channels;
        for row in 0..dy as usize {
            let src = ((row + y as usize) * w + x as usize) * channels;
            let dst = ((row + pad_top as usize) * ow as usize + pad_left as usize) * channels;
            output[dst..dst + span].copy_from_slice(&img.as_bytes()[src..src + span]);
        }
    }
    from_raw(ow, oh, channels, output)
}

pub fn center_crop(img: &DynamicImage, height: i64, width: i64) -> Result<DynamicImage> {
    if height <= 0 || width <= 0 {
        return Err(invalid("crop dimensions must be positive"));
    }
    crop(
        img,
        center_offset(i64::from(img.height()), height),
        center_offset(i64::from(img.width()), width),
        height,
        width,
    )
}

pub fn five_crop(img: &DynamicImage, height: i64, width: i64) -> Result<[DynamicImage; 5]> {
    let (h, w) = (i64::from(img.height()), i64::from(img.width()));
    if height <= 0 || width <= 0 || height > h || width > w {
        return Err(invalid("crop dimensions must fit the input image"));
    }
    Ok([
        crop(img, 0, 0, height, width)?,
        crop(img, 0, w - width, height, width)?,
        crop(img, h - height, 0, height, width)?,
        crop(img, h - height, w - width, height, width)?,
        center_crop(img, height, width)?,
    ])
}

pub fn ten_crop(
    img: &DynamicImage,
    height: i64,
    width: i64,
    vertical_flip: bool,
) -> Result<[DynamicImage; 10]> {
    let [a, b, c, d, e] = five_crop(img, height, width)?;
    let flipped = if vertical_flip { vflip(img) } else { hflip(img) };
    let [f, g, h, i, j] = five_crop(&flipped, height, width)?;
    Ok([a, b, c, d, e, f, g, h, i, j])
}

pub fn hflip(img: &DynamicImage) -> DynamicImage {
    img.fliph()
}

pub fn vflip(img: &DynamicImage) -> DynamicImage {
    img.flipv()
}

fn premultiply(bytes: &mut [u8], channels: usize) {
    for pixel in bytes.chunks_exact_mut(channels) {
        let (colors, alpha) = pixel.split_at_mut(channels - 1);
        let alpha = u16::from(alpha[0]);
        for value in colors {
            *value = ((u16::from(*value) * alpha + 127) / 255) as u8;
        }
    }
}

fn unpremultiply(bytes: &mut [u8], channels: usize) {
    for pixel in bytes.chunks_exact_mut(channels) {
        let (colors, alpha) = pixel.split_at_mut(channels - 1);
        let alpha = u16::from(alpha[0]);
        if alpha != 0 && alpha != 255 {
            for value in colors {
                *value = (u16::from(*value) * 255 / alpha).min(255) as u8;
            }
        }
    }
}

fn byte_image(img: &DynamicImage) -> bool {
    img.color().bytes_per_pixel() == img.color().channel_count()
}

fn layout(img: &DynamicImage) -> Result<(usize, usize, usize)> {
    let channels = img.color().channel_count();
    if !byte_image(img) || img.width() == 0 || img.height() == 0 {
        return Err(invalid("expected a nonempty 8-bit image"));
    }
    Ok((img.width() as usize, img.height() as usize, channels as usize))
}

fn allocate(width: usize, height: usize, channels: usize) -> Result<Vec<u8>> {
    let size = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
        .ok_or_else(|| invalid("image dimensions overflow"))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(size).map_err(|_| invalid("image exceeds allocation limits"))?;
    bytes.resize(size, 0);
    Ok(bytes)
}

pub(crate) fn from_raw(
    width: u32,
    height: u32,
    channels: usize,
    bytes: Vec<u8>,
) -> Result<DynamicImage> {
    match channels {
        1 => image::GrayImage::from_raw(width, height, bytes).map(DynamicImage::ImageLuma8),
        2 => image::GrayAlphaImage::from_raw(width, height, bytes).map(DynamicImage::ImageLumaA8),
        3 => image::RgbImage::from_raw(width, height, bytes).map(DynamicImage::ImageRgb8),
        4 => image::RgbaImage::from_raw(width, height, bytes).map(DynamicImage::ImageRgba8),
        _ => None,
    }
    .ok_or_else(|| invalid("expected a valid image with one to four channels"))
}

fn nearest_positions(input: usize, output: usize) -> Vec<usize> {
    let step = input as f64 / output as f64;
    let mut position = step * 0.5;
    (0..output)
        .map(|_| {
            let index = (position as usize).min(input - 1);
            position += step;
            index
        })
        .collect()
}

// Pillow quantizes each pass to u8 using signed 22-bit coefficients.
const PRECISION: i64 = 1 << 22;

fn weighted(source: &[u8], start: usize, stride: usize, weights: &[i32]) -> u8 {
    let sum: i64 = weights
        .iter()
        .enumerate()
        .map(|(i, &weight)| i64::from(source[start + i * stride]) * i64::from(weight))
        .sum();
    ((sum + PRECISION / 2) >> 22).clamp(0, 255) as u8
}

fn coefficients(input: usize, output: usize, mode: InterpolationMode) -> Vec<(usize, Vec<i32>)> {
    use InterpolationMode::*;
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale
        * match mode {
            Box => 0.5,
            Hamming | Bilinear => 1.0,
            Bicubic => 2.0,
            Lanczos => 3.0,
            _ => unreachable!(),
        };
    (0..output)
        .map(|index| {
            let center = (index as f64 + 0.5) * scale;
            let start = (center - support + 0.5) as usize;
            let end = ((center + support + 0.5) as usize).min(input);
            let weights: Vec<_> = (start..end)
                .map(|x| filter(mode, (x as f64 - center + 0.5) / filter_scale))
                .collect();
            let sum: f64 = weights.iter().sum();
            let weights = weights
                .into_iter()
                .map(|w| {
                    let w = if sum == 0.0 { w } else { w / sum };
                    (w * PRECISION as f64).round() as i32
                })
                .collect();
            (start, weights)
        })
        .collect()
}

fn filter(mode: InterpolationMode, x: f64) -> f64 {
    use std::f64::consts::PI;
    use InterpolationMode::*;
    if mode == Box {
        return f64::from(x > -0.5 && x <= 0.5);
    }
    let x = x.abs();
    let sinc = |x: f64| {
        if x == 0.0 {
            1.0
        } else {
            (x * PI).sin() / (x * PI)
        }
    };
    match mode {
        Hamming if x < 1.0 => sinc(x) * (f64::from(0.54f32) + f64::from(0.46f32) * (x * PI).cos()),
        Bilinear => (1.0 - x).max(0.0),
        Bicubic if x < 1.0 => (1.5 * x - 2.5) * x * x + 1.0,
        Bicubic if x < 2.0 => (((x - 5.0) * x + 8.0) * x - 4.0) * -0.5,
        Lanczos if x < 3.0 => sinc(x) * sinc(x / 3.0),
        _ => 0.0,
    }
}

/// Pads in `[left, top, right, bottom]` order. Negative values remove pixels.
pub fn pad(
    img: &DynamicImage,
    padding: [i64; 4],
    mode: super::PaddingMode,
) -> Result<DynamicImage> {
    use super::{padding_axis, PaddingMode::*};
    if !byte_image(img) {
        let input = super::pil_to_tensor(img)?;
        return restore_tensor(img, &super::pad(&input, padding, mode)?);
    }
    let (input_w, input_h, channels) = layout(img)?;
    if padding == [0; 4] {
        return Ok(img.clone());
    }
    let [left, top, right, bottom] = padding;
    let (x, w, left, right) = padding_axis(left, right, input_w as i64)?;
    let (y, h, top, bottom) = padding_axis(top, bottom, input_h as i64)?;
    let ow = u32::try_from(left + w + right).map_err(|_| invalid("padding width exceeds u32"))?;
    let oh = u32::try_from(top + h + bottom).map_err(|_| invalid("padding height exceeds u32"))?;
    let index = |pos: i64, len: i64| match mode {
        Constant(_) => (0..len).contains(&pos).then_some(pos),
        Edge => Some(pos.clamp(0, len - 1)),
        Reflect if len == 1 => Some(0),
        Reflect => {
            let period = 2 * (len - 1);
            let pos = pos.rem_euclid(period);
            Some(pos.min(period - pos))
        }
        Symmetric => {
            let period = 2 * len;
            let pos = pos.rem_euclid(period);
            Some(pos.min(period - 1 - pos))
        }
    };
    let xs: Vec<_> = (0..ow).map(|i| index(i64::from(i) - left, w)).collect();
    let mut output = allocate(ow as usize, oh as usize, channels)?;
    let fill = if let Constant(value) = mode { value as u8 } else { 0 };
    for (row, dst) in output.chunks_exact_mut(ow as usize * channels).enumerate() {
        let Some(src_y) = index(row as i64 - top, h) else {
            dst.fill(fill);
            continue;
        };
        for (pixel, &src_x) in dst.chunks_exact_mut(channels).zip(&xs) {
            if let Some(src_x) = src_x {
                let offset = ((y + src_y) as usize * input_w + (x + src_x) as usize) * channels;
                pixel.copy_from_slice(&img.as_bytes()[offset..offset + channels]);
            } else {
                pixel.fill(fill);
            }
        }
    }
    from_raw(ow, oh, channels, output)
}

fn restore_tensor(original: &DynamicImage, tensor: &rth::Tensor) -> Result<DynamicImage> {
    use crate::transforms::functional::{to_pil_image, PilImageMode};
    let mode = match original {
        DynamicImage::ImageRgb32F(_) => Some(PilImageMode::Rgb32F),
        DynamicImage::ImageRgba32F(_) => Some(PilImageMode::Rgba32F),
        _ => None,
    };
    to_pil_image(tensor, mode)
}
