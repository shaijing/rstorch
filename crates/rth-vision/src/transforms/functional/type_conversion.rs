use rth::{Kind, Result, Tensor};

use super::{dimensions, float_kind, invalid};

/// Converts a decoded image to CHW without scaling its samples.
///
/// The unsigned 16-bit modes use an Int32 tensor to retain the full 0–65535
/// range. Float RGB and RGBA images retain their original Float samples.
pub fn pil_to_tensor(img: &image::DynamicImage) -> Result<Tensor> {
    use image::DynamicImage::*;
    let tensor = match img {
        ImageLuma8(_) | ImageLumaA8(_) | ImageRgb8(_) | ImageRgba8(_) => {
            Tensor::f_from_slice(img.as_bytes())?
        }
        ImageLuma16(v) => unsigned_samples(v.as_raw())?,
        ImageLumaA16(v) => unsigned_samples(v.as_raw())?,
        ImageRgb16(v) => unsigned_samples(v.as_raw())?,
        ImageRgba16(v) => unsigned_samples(v.as_raw())?,
        ImageRgb32F(v) => Tensor::f_from_slice(v.as_raw())?,
        ImageRgba32F(v) => Tensor::f_from_slice(v.as_raw())?,
        _ => return Err(invalid("unsupported decoded image type")),
    };
    tensor
        .f_view([
            i64::from(img.height()),
            i64::from(img.width()),
            i64::from(img.color().channel_count()),
        ])?
        .f_permute([2, 0, 1])
}

fn unsigned_samples(values: &[u16]) -> Result<Tensor> {
    Tensor::f_from_slice(&values.iter().copied().map(i32::from).collect::<Vec<_>>())
}

/// Converts decoded images to contiguous CHW tensors. Byte images are scaled
/// to Float in `[0, 1]`. A 16-bit grayscale image uses signed Int16 for
/// compatibility with the legacy Pillow `I;16` conversion.
pub fn to_tensor(img: &image::DynamicImage) -> Result<Tensor> {
    let tensor = pil_to_tensor(img)?.f_contiguous()?;
    match img {
        image::DynamicImage::ImageLuma16(_) => tensor.f_to_kind(Kind::Int16),
        _ if tensor.f_kind()? == Kind::Uint8 => to_dtype(&tensor, Kind::Float, true),
        _ => Ok(tensor),
    }
}

/// Color and sample modes represented by `image::DynamicImage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PilImageMode {
    L,
    La,
    Rgb,
    Rgba,
    L16,
    La16,
    Rgb16,
    Rgba16,
    Rgb32F,
    Rgba32F,
}

/// Converts a single HW or CHW tensor to an owned decoded image.
///
/// By default byte and floating-point inputs produce 8-bit images; floating
/// samples are multiplied by 255 before casting, as in Torchvision.
/// Int16 values retain their original 16 bits. A nonnegative Int32 tensor
/// can represent unsigned 16-bit samples without wrapping.
pub fn to_pil_image(img: &Tensor, mode: Option<PilImageMode>) -> Result<image::DynamicImage> {
    use image::DynamicImage;
    use PilImageMode::*;
    let (channels, height, width) = match img.size().as_slice() {
        [h, w] => (1, *h, *w),
        [c, h, w] => (*c, *h, *w),
        _ => return Err(invalid("expected a single HW or CHW tensor")),
    };
    let width = u32::try_from(width).map_err(|_| invalid("image width exceeds u32"))?;
    let height = u32::try_from(height).map_err(|_| invalid("image height exceeds u32"))?;
    if width == 0 || height == 0 || !(1..=4).contains(&channels) {
        return Err(invalid("expected a nonempty image with one to four channels"));
    }
    let kind = img.f_kind()?;
    let pixels = img
        .f_reshape([channels, i64::from(height), i64::from(width)])?
        .f_permute([1, 2, 0])?
        .f_to_device(rth::Device::Cpu)?
        .f_reshape([-1])?;
    let mode = mode.unwrap_or_else(|| {
        let modes = if matches!(kind, Kind::Int16 | Kind::Int) {
            [L16, La16, Rgb16, Rgba16]
        } else {
            [L, La, Rgb, Rgba]
        };
        modes[channels as usize - 1]
    });
    let expected_channels = match mode {
        L | L16 => 1,
        La | La16 => 2,
        Rgb | Rgb16 | Rgb32F => 3,
        Rgba | Rgba16 | Rgba32F => 4,
    };
    if channels != expected_channels {
        return Err(invalid("decoded image mode does not match tensor channels"));
    }
    let image = match mode {
        L | La | Rgb | Rgba => {
            let pixels = if float_kind(kind) {
                pixels.f_mul_scalar(255.0)?.f_to_kind(Kind::Uint8)?
            } else if kind == Kind::Uint8 {
                pixels
            } else {
                return Err(invalid("8-bit decoded images require byte or floating-point samples"));
            };
            return super::pil::from_raw(
                width,
                height,
                channels as usize,
                Vec::<u8>::try_from(&pixels)?,
            );
        }
        L16 | La16 | Rgb16 | Rgba16 => {
            let pixels: Vec<u16> = match kind {
                Kind::Int16 => {
                    Vec::<i16>::try_from(&pixels)?.into_iter().map(|n| n as u16).collect()
                }
                Kind::Int => Vec::<i32>::try_from(&pixels)?
                    .into_iter()
                    .map(|n| {
                        u16::try_from(n).map_err(|_| invalid("16-bit pixel value outside 0–65535"))
                    })
                    .collect::<Result<_>>()?,
                _ => return Err(invalid("16-bit decoded images require Int16 or Int32 samples")),
            };
            match mode {
                L16 => image::ImageBuffer::from_raw(width, height, pixels)
                    .map(DynamicImage::ImageLuma16),
                La16 => image::ImageBuffer::from_raw(width, height, pixels)
                    .map(DynamicImage::ImageLumaA16),
                Rgb16 => image::ImageBuffer::from_raw(width, height, pixels)
                    .map(DynamicImage::ImageRgb16),
                Rgba16 => image::ImageBuffer::from_raw(width, height, pixels)
                    .map(DynamicImage::ImageRgba16),
                _ => unreachable!(),
            }
        }
        Rgb32F | Rgba32F => {
            if !float_kind(kind) {
                return Err(invalid(
                    "floating-point decoded images require floating-point samples",
                ));
            }
            let pixels = Vec::<f32>::try_from(&pixels.f_to_kind(Kind::Float)?)?;
            if mode == Rgb32F {
                image::Rgb32FImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgb32F)
            } else {
                image::Rgba32FImage::from_raw(width, height, pixels).map(DynamicImage::ImageRgba32F)
            }
        }
    };
    image.ok_or_else(|| invalid("invalid decoded image storage"))
}

/// Converts grayscale and grayscale-alpha tensors to RGB and removes RGBA alpha.
pub fn rgb(img: &Tensor) -> Result<Tensor> {
    let [channels, _, _] = dimensions(img)?;
    match channels {
        1 | 2 => {
            let gray = img.f_narrow(-3, 0, 1)?;
            Tensor::f_cat(&[&gray, &gray, &gray], -3)
        }
        3 => Ok(img.shallow_clone()),
        4 => img.f_narrow(-3, 0, 3),
        _ => Err(invalid("RGB conversion expects one to four channels")),
    }
}

/// Casts an image, optionally scaling between integer and floating-point ranges.
/// Supports unsigned 8-bit, signed integer, and floating-point image types.
/// Scaling uses the tensor dtype's range. To normalize unsigned 16-bit pixels
/// widened to Int32 by `pil_to_tensor`, cast to Float and divide by 65535.
pub fn to_dtype(img: &Tensor, dtype: Kind, scale: bool) -> Result<Tensor> {
    let input = img.f_kind()?;
    if input == dtype || !scale {
        return img.f_to_kind(dtype);
    }
    fn bits(kind: Kind) -> Result<u32> {
        match kind {
            Kind::Uint8 => Ok(8),
            Kind::Int8 => Ok(7),
            Kind::Int16 => Ok(15),
            Kind::Int => Ok(31),
            Kind::Int64 => Ok(63),
            _ => Err(invalid("unsupported dtype for scaled image conversion")),
        }
    }
    match (float_kind(input), float_kind(dtype)) {
        (true, true) => img.f_to_kind(dtype),
        (false, true) => {
            let max = ((1u64 << bits(input)?) - 1) as f64;
            img.f_to_kind(dtype)?.f_div_scalar(max)
        }
        (true, false) => {
            if matches!(
                (input, dtype),
                (Kind::Float, Kind::Int | Kind::Int64) | (Kind::Double, Kind::Int64)
            ) {
                return Err(invalid(
                    "float-to-integer conversion cannot represent the target range safely",
                ));
            }
            let max = ((1u64 << bits(dtype)?) - 1) as f64;
            img.f_mul_scalar(max + 1.0 - 1e-3)?.f_to_kind(dtype)
        }
        (false, false) => {
            let (src, dst) = (bits(input)?, bits(dtype)?);
            if src > dst {
                img.f_bitwise_right_shift_tensor_scalar(i64::from(src - dst))?.f_to_kind(dtype)
            } else {
                img.f_to_kind(dtype)?.f_bitwise_left_shift_tensor_scalar(i64::from(dst - src))
            }
        }
    }
}

pub fn convert_image_dtype(img: &Tensor, dtype: Kind) -> Result<Tensor> {
    to_dtype(img, dtype, true)
}

/// Normalizes float images channel by channel, preserving device and dtype.
pub fn normalize(img: &Tensor, mean: &[f64], std: &[f64]) -> Result<Tensor> {
    let [channels, _, _] = dimensions(img)?;
    let kind = img.f_kind()?;
    if !float_kind(kind) {
        return Err(invalid("normalize requires floating-point input"));
    }
    if mean.len() != channels as usize || std.len() != channels as usize {
        return Err(invalid("mean and std must have one value per channel"));
    }
    let parameter = |values: &[f64]| {
        Tensor::f_from_slice(values)?
            .f_to_device(img.device())?
            .f_to_kind(kind)?
            .f_view([channels, 1, 1])
    };
    let std = parameter(std)?;
    if std.f_eq(0.0)?.f_any()?.int64_value(&[]) != 0 {
        return Err(invalid("normalization standard deviation must be nonzero in the input dtype"));
    }
    img.f_sub(&parameter(mean)?)?.f_div(&std)
}
