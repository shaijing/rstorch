use image::DynamicImage;
use rth::Result;

use super::{from_raw, invalid, layout};

/// Converts to RGB, replicating grayscale and removing alpha without
/// compositing. The original sample depth is retained.
pub fn rgb(img: &DynamicImage) -> DynamicImage {
    match img {
        DynamicImage::ImageLuma16(_)
        | DynamicImage::ImageLumaA16(_)
        | DynamicImage::ImageRgb16(_)
        | DynamicImage::ImageRgba16(_) => DynamicImage::ImageRgb16(img.to_rgb16()),
        DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_) => {
            DynamicImage::ImageRgb32F(img.to_rgb32f())
        }
        _ => DynamicImage::ImageRgb8(img.to_rgb8()),
    }
}

/// Converts to one grayscale channel or three identical channels.
pub fn rgb_to_grayscale(img: &DynamicImage, output_channels: i64) -> Result<DynamicImage> {
    let (width, height, channels) = layout(img)?;
    if !matches!(output_channels, 1 | 3) {
        return Err(invalid("grayscale output must have one or three channels"));
    }
    let mut pixels = super::allocate(width, height, output_channels as usize)?;
    for (input, output) in
        img.as_bytes().chunks_exact(channels).zip(pixels.chunks_exact_mut(output_channels as usize))
    {
        output.fill(luma(input));
    }
    from_raw(width as u32, height as u32, output_channels as usize, pixels)
}

fn luma(pixel: &[u8]) -> u8 {
    match pixel {
        [r, g, b, ..] => {
            ((19595 * u32::from(*r) + 38470 * u32::from(*g) + 7471 * u32::from(*b) + 32768) >> 16)
                as u8
        }
        _ => pixel[0],
    }
}

fn blend(
    img: &DynamicImage,
    factor: f64,
    base: impl Fn(usize, &[u8], usize) -> u8,
) -> Result<DynamicImage> {
    let (width, height, channels) = layout(img)?;
    if !factor.is_finite() || factor < 0.0 || !(factor as f32).is_finite() {
        return Err(invalid("color adjustment factor must be finite and nonnegative"));
    }
    let mut pixels = img.as_bytes().to_vec();
    let color_channels = if channels % 2 == 0 { channels - 1 } else { channels };
    for (index, pixel) in pixels.chunks_exact_mut(channels).enumerate() {
        let original = &img.as_bytes()[index * channels..][..channels];
        for (c, value) in pixel[..color_channels].iter_mut().enumerate() {
            let base = f32::from(base(index, original, c));
            *value = (base + (f32::from(*value) - base) * factor as f32) as u8;
        }
    }
    from_raw(width as u32, height as u32, channels, pixels)
}

pub fn adjust_brightness(img: &DynamicImage, factor: f64) -> Result<DynamicImage> {
    blend(img, factor, |_, _, _| 0)
}

pub fn adjust_contrast(img: &DynamicImage, factor: f64) -> Result<DynamicImage> {
    let (width, height, channels) = layout(img)?;
    let sum: u64 = img.as_bytes().chunks_exact(channels).map(|p| u64::from(luma(p))).sum();
    let mean = (sum as f64 / (width * height) as f64).round() as u8;
    blend(img, factor, |_, _, _| mean)
}

pub fn adjust_saturation(img: &DynamicImage, factor: f64) -> Result<DynamicImage> {
    blend(img, factor, |_, pixel, _| luma(pixel))
}

pub fn adjust_sharpness(img: &DynamicImage, factor: f64) -> Result<DynamicImage> {
    let (width, height, channels) = layout(img)?;
    let pixels = img.as_bytes();
    blend(img, factor, |index, pixel, c| {
        let (x, y) = (index % width, index / width);
        if x == 0 || y == 0 || x + 1 == width || y + 1 == height {
            return pixel[c];
        }
        let mut sum = 4 * u32::from(pixel[c]);
        for row in y - 1..=y + 1 {
            for column in x - 1..=x + 1 {
                sum += u32::from(pixels[(row * width + column) * channels + c]);
            }
        }
        ((sum + 6) / 13) as u8
    })
}

pub fn adjust_hue(img: &DynamicImage, factor: f64) -> Result<DynamicImage> {
    let (width, height, channels) = layout(img)?;
    if !(-0.5..=0.5).contains(&factor) {
        return Err(invalid("hue factor must lie in [-0.5, 0.5]"));
    }
    if channels == 1 {
        return Ok(img.clone());
    }
    let shift = (factor * 255.0) as i32 as u8;
    let mut pixels = img.as_bytes().to_vec();
    for pixel in pixels.chunks_exact_mut(channels) {
        if channels == 2 {
            pixel[1] = 255;
            continue;
        }
        let [r, g, b] = [f32::from(pixel[0]), f32::from(pixel[1]), f32::from(pixel[2])];
        let value = r.max(g).max(b);
        let span = value - r.min(g).min(b);
        if span > 0.0 {
            let rc = (value - r) / span;
            let gc = (value - g) / span;
            let bc = (value - b) / span;
            let sector = if value == r {
                bc - gc
            } else if value == g {
                (2.0 + f64::from(rc) - f64::from(bc)) as f32
            } else {
                (4.0 + f64::from(gc) - f64::from(rc)) as f32
            };
            let hue = ((f64::from(sector) / 6.0 + 1.0) % 1.0) as f32;
            let hue = (f64::from(hue) * 255.0) as u8;
            let sat = (255.0 * f64::from(span / value)) as u8;
            let sector = f64::from(hue.wrapping_add(shift)) * 6.0 / 255.0;
            let part = sector.fract() as f32;
            let s = f32::from(sat) / 255.0;
            let p = (f64::from(value) * (1.0 - f64::from(s))).round() as u8;
            let q = (f64::from(value) * (1.0 - f64::from(s * part))).round() as u8;
            let t =
                (f64::from(value) * (1.0 - f64::from(s) * (1.0 - f64::from(part)))).round() as u8;
            let v = value as u8;
            let rgb = match sector as u8 % 6 {
                0 => [v, t, p],
                1 => [q, v, p],
                2 => [p, v, t],
                3 => [p, q, v],
                4 => [t, p, v],
                _ => [v, p, q],
            };
            pixel[..3].copy_from_slice(&rgb);
        }
        if channels == 4 {
            pixel[3] = 255;
        }
    }
    from_raw(width as u32, height as u32, channels, pixels)
}

pub fn adjust_gamma(img: &DynamicImage, gamma: f64, gain: f64) -> Result<DynamicImage> {
    let (width, height, channels) = layout(img)?;
    if !gamma.is_finite() || gamma < 0.0 || !gain.is_finite() {
        return Err(invalid("gamma must be finite and nonnegative and gain must be finite"));
    }
    let lookup = table(|v| ((256.0 - 1e-3) * gain * (f64::from(v) / 255.0).powf(gamma)) as u8);
    let mut pixels = img.as_bytes().to_vec();
    for pixel in pixels.chunks_exact_mut(channels) {
        let n = if channels % 2 == 0 { channels - 1 } else { channels };
        pixel[..n].iter_mut().for_each(|value| *value = lookup[*value as usize]);
        if n != channels {
            pixel[n] = 255;
        }
    }
    from_raw(width as u32, height as u32, channels, pixels)
}

fn table(f: impl Fn(u8) -> u8) -> [u8; 256] {
    std::array::from_fn(|i| f(i as u8))
}

fn lookup(img: &DynamicImage, lut: &[[u8; 256]]) -> Result<DynamicImage> {
    let (width, height, channels) = layout(img)?;
    if !matches!(channels, 1 | 3) {
        return Err(invalid("Pillow lookup operations support L and RGB image modes"));
    }
    let samples = img
        .as_bytes()
        .iter()
        .enumerate()
        .map(|(i, &value)| lut[(i % channels) % lut.len()][value as usize])
        .collect();
    from_raw(width as u32, height as u32, channels, samples)
}

pub fn invert(img: &DynamicImage) -> Result<DynamicImage> {
    lookup(img, &[table(|v| 255 - v)])
}

pub fn posterize(img: &DynamicImage, bits: u8) -> Result<DynamicImage> {
    if bits > 8 {
        return Err(invalid("posterize bits must lie in [0, 8]"));
    }
    let mask = ((255u16 << (8 - bits)) & 255) as u8;
    lookup(img, &[table(|v| v & mask)])
}

pub fn solarize(img: &DynamicImage, threshold: u16) -> Result<DynamicImage> {
    lookup(img, &[table(|v| if u16::from(v) >= threshold { 255 - v } else { v })])
}

fn histogram(img: &DynamicImage) -> Result<Vec<[u64; 256]>> {
    let (_, _, channels) = layout(img)?;
    if !matches!(channels, 1 | 3) {
        return Err(invalid("Pillow histogram operations support L and RGB image modes"));
    }
    let mut hist = vec![[0; 256]; channels];
    for (i, &value) in img.as_bytes().iter().enumerate() {
        hist[i % channels][value as usize] += 1;
    }
    Ok(hist)
}

pub fn autocontrast(img: &DynamicImage) -> Result<DynamicImage> {
    let tables: Vec<_> = histogram(img)?
        .into_iter()
        .map(|counts| {
            let low = counts.iter().position(|&n| n != 0).unwrap_or(0) as f64;
            let high = counts.iter().rposition(|&n| n != 0).unwrap_or(0) as f64;
            if low == high {
                table(|v| v)
            } else {
                let scale = 255.0 / (high - low);
                let offset = -low * scale;
                table(|v| (f64::from(v) * scale + offset) as u8)
            }
        })
        .collect();
    lookup(img, &tables)
}

pub fn equalize(img: &DynamicImage) -> Result<DynamicImage> {
    let tables: Vec<_> = histogram(img)?
        .into_iter()
        .map(|counts| {
            let largest = counts.iter().rposition(|&n| n > 0).unwrap_or(0);
            let step = counts[..largest].iter().sum::<u64>() / 255;
            if step == 0 {
                table(|v| v)
            } else {
                let mut total = step / 2;
                counts.map(|count| {
                    let value = (total / step).min(255) as u8;
                    total += count;
                    value
                })
            }
        })
        .collect();
    lookup(img, &tables)
}

/// Uses the same tensor convolution as Torchvision's decoded-image path.
/// Both arrays are in height, width order.
pub fn gaussian_blur(
    img: &DynamicImage,
    kernel_size: [i64; 2],
    sigma: [f64; 2],
) -> Result<DynamicImage> {
    let tensor = crate::transforms::functional::pil_to_tensor(img)?;
    let blurred = crate::transforms::functional::gaussian_blur(&tensor, kernel_size, sigma)?;
    super::restore_tensor(img, &blurred)
}
