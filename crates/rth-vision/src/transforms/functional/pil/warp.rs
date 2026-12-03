use image::DynamicImage;
use rth::Result;

use crate::transforms::functional::{self as f, Affine, InterpolationMode};

use super::{
    allocate, byte_image, from_raw, invalid, layout, premultiply, restore_tensor, unpremultiply,
};

/// Applies a decoded-image affine transform with Pillow's boundary sampling.
pub fn affine(
    img: &DynamicImage,
    params: Affine,
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<DynamicImage> {
    if !byte_image(img) {
        return restore_tensor(img, &f::affine(&f::pil_to_tensor(img)?, params, mode, fill)?);
    }
    let matrix = f::inverse_matrix(params, i64::from(img.height()), i64::from(img.width()))?;
    let center = [f64::from(img.width()) / 2.0, f64::from(img.height()) / 2.0];
    affine_warp(img, matrix, center, [img.width(), img.height()], mode, fill)
}

/// Rotates counterclockwise by an angle in degrees.
pub fn rotate(
    img: &DynamicImage,
    angle: f64,
    mode: InterpolationMode,
    expand: bool,
    center: Option<[f64; 2]>,
    fill: Option<&[f64]>,
) -> Result<DynamicImage> {
    if !angle.is_finite() || center.is_some_and(|c| c.iter().any(|v| !v.is_finite())) {
        return Err(invalid("invalid rotation angle or center"));
    }
    let angle = angle.rem_euclid(360.0);
    if center.is_none() {
        match angle {
            0.0 => return Ok(img.clone()),
            180.0 => return Ok(img.rotate180()),
            90.0 if expand || img.width() == img.height() => return Ok(img.rotate270()),
            270.0 if expand || img.width() == img.height() => return Ok(img.rotate90()),
            _ => {}
        }
    }
    if !byte_image(img) {
        return restore_tensor(
            img,
            &f::rotate(&f::pil_to_tensor(img)?, angle, mode, expand, center, fill)?,
        );
    }
    let size = [img.width(), img.height()];
    let center_image = size.map(|n| f64::from(n) / 2.0);
    let pivot = center.unwrap_or(center_image);
    let [cx, cy] = [pivot[0] - center_image[0], pivot[1] - center_image[1]];
    let (s, c) = (-angle.to_radians()).sin_cos();
    let round = |v: f64| (v * 1e15).round() / 1e15;
    let (s, c) = (round(s), round(c));
    let matrix = [[c, s, cx - c * cx - s * cy], [-s, c, cy + s * cx - c * cy]];
    let output = if expand {
        let extent = |[a, b, c]: [f64; 3], origin: f64| -> Result<u32> {
            let delta = a.abs() * center_image[0] + b.abs() * center_image[1];
            let start = origin + c;
            let size = (start + delta).ceil() - (start - delta).floor();
            if !(1.0..=f64::from(u32::MAX)).contains(&size) {
                return Err(invalid("rotation output size exceeds its supported range"));
            }
            Ok(size as u32)
        };
        [extent(matrix[0], center_image[0])?, extent(matrix[1], center_image[1])?]
    } else {
        size
    };
    affine_warp(img, matrix, center_image, output, mode, fill)
}

fn affine_warp(
    img: &DynamicImage,
    matrix: [[f64; 3]; 2],
    center: [f64; 2],
    output: [u32; 2],
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<DynamicImage> {
    let half = output.map(|value| f64::from(value) / 2.0);
    let absolute: [[f64; 3]; 2] = std::array::from_fn(|i| {
        let [a, b, c] = matrix[i];
        [a, b, c + center[i] - a * half[0] - b * half[1]]
    });
    if matches!(mode, InterpolationMode::Nearest | InterpolationMode::NearestExact) {
        if absolute[0][1] == 0.0 && absolute[1][0] == 0.0 {
            let positions = |[a, b, c]: [f64; 3], count: u32, step: f64| {
                let mut value = c + a * 0.5 + b * 0.5;
                (0..count)
                    .map(|_| {
                        let previous = value;
                        value += step;
                        previous
                    })
                    .collect::<Vec<_>>()
            };
            let xs = positions(absolute[0], output[0], absolute[0][0]);
            let ys = positions(absolute[1], output[1], absolute[1][1]);
            return warp(img, output, mode, fill, |x, y| [xs[x as usize], ys[y as usize]]);
        }
        let [w, h] = output.map(f64::from);
        let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)];
        if absolute
            .iter()
            .all(|&[a, b, c]| corners.iter().all(|&(x, y)| (a * x + b * y + c).abs() < 32768.0))
        {
            // Pillow rounds the affine coefficients to 16.16 fixed point
            // before walking the output pixels in its nearest-neighbor path.
            let fixed = |value: f64| (value * 65536.0 + 0.5).floor() as i64;
            let quantized =
                absolute.map(|[a, b, c]| [fixed(a), fixed(b), fixed(c + a * 0.5 + b * 0.5)]);
            return warp(img, output, mode, fill, |x, y| {
                quantized.map(|[a, b, c]| ((a * x as i64 + b * y as i64 + c) >> 16) as f64)
            });
        }
    }
    warp(img, output, mode, fill, |x, y| absolute.map(|[a, b, c]| a * x + b * y + c))
}

/// Applies a projective transform using source and destination corners in xy order.
pub fn perspective(
    img: &DynamicImage,
    start: [[f64; 2]; 4],
    end: [[f64; 2]; 4],
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<DynamicImage> {
    if !byte_image(img) {
        return restore_tensor(
            img,
            &f::perspective(&f::pil_to_tensor(img)?, start, end, mode, fill)?,
        );
    }
    let [a, b, c, d, e, f, g, i] = f::perspective_coefficients(start, end)?.map(f64::from);
    warp(img, [img.width(), img.height()], mode, fill, |x, y| {
        let denominator = g * x + i * y + 1.0;
        [(a * x + b * y + c) / denominator, (d * x + e * y + f) / denominator]
    })
}

fn warp(
    img: &DynamicImage,
    output: [u32; 2],
    mode: InterpolationMode,
    fill: Option<&[f64]>,
    point: impl Fn(f64, f64) -> [f64; 2],
) -> Result<DynamicImage> {
    use InterpolationMode::*;
    let (width, height, channels) = layout(img)?;
    let alpha = channels % 2 == 0;
    let nearest = matches!(mode, Nearest | NearestExact);
    if !matches!(mode, Nearest | NearestExact | Bilinear | Bicubic) {
        return Err(invalid("decoded image warps require nearest, bilinear or bicubic sampling"));
    }
    let fill = fill.unwrap_or(&[0.0]);
    if fill.len() != 1 && fill.len() != channels {
        return Err(invalid("fill must have one value or one value per channel"));
    }
    if fill.iter().any(|v| !v.is_finite()) {
        return Err(invalid("fill values must be finite"));
    }
    let fill: Vec<_> = (0..channels).map(|i| fill[i % fill.len()] as u8).collect();
    let mut premultiplied;
    let bytes = if alpha && !nearest {
        premultiplied = img.as_bytes().to_vec();
        premultiply(&mut premultiplied, channels);
        &premultiplied
    } else {
        img.as_bytes()
    };
    let [ow, oh] = output;
    let mut pixels = allocate(ow as usize, oh as usize, channels)?;
    let sample = |x: i64, y: i64, c| {
        let x = x.clamp(0, width as i64 - 1) as usize;
        let y = y.clamp(0, height as i64 - 1) as usize;
        f64::from(bytes[(y * width + x) * channels + c])
    };
    for (index, pixel) in pixels.chunks_exact_mut(channels).enumerate() {
        let x = (index % ow as usize) as f64 + 0.5;
        let y = (index / ow as usize) as f64 + 0.5;
        let [x, y] = point(x, y);
        if !(0.0..width as f64).contains(&x) || !(0.0..height as f64).contains(&y) {
            pixel.copy_from_slice(&fill);
            continue;
        }
        if nearest {
            let offset = (y as usize * width + x as usize) * channels;
            pixel.copy_from_slice(&bytes[offset..offset + channels]);
            continue;
        }
        let (x, y) = (x - 0.5, y - 0.5);
        let (xi, yi) = (x.floor() as i64, y.floor() as i64);
        let (dx, dy) = (x - xi as f64, y - yi as f64);
        for (c, value) in pixel.iter_mut().enumerate() {
            let n = if mode == Bilinear {
                let row = |r| lerp(sample(xi, r, c), sample(xi + 1, r, c), dx);
                lerp(row(yi), row(yi + 1), dy)
            } else {
                let row = |r| cubic(std::array::from_fn(|i| sample(xi - 1 + i as i64, r, c)), dx);
                cubic(std::array::from_fn(|i| row(yi - 1 + i as i64)), dy)
            };
            *value = n as u8;
        }
    }
    if alpha && !nearest {
        unpremultiply(&mut pixels, channels);
    }
    from_raw(ow, oh, channels, pixels)
}

fn lerp(start: f64, end: f64, fraction: f64) -> f64 {
    start + (end - start) * fraction
}

fn cubic([a, b, c, d]: [f64; 4], fraction: f64) -> f64 {
    let slope = c - a;
    let bend = 2.0 * (a - b) + c - d;
    let third = b - a + d - c;
    b + fraction * (slope + fraction * (bend + fraction * third))
}
