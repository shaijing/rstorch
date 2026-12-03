use rth::{Kind, Result, Tensor};

use super::{dimensions, float_kind, invalid};

/// Source of decoded image samples and their original numeric domain.
pub trait PillowSource {
    /// Returns unscaled CHW samples.
    fn to_unscaled_chw(&self) -> Result<Tensor>;
    /// Indicates unsigned 16-bit samples carried in an Int32 tensor.
    fn is_unsigned_16bit(&self) -> bool;
}

impl PillowSource for image::DynamicImage {
    fn to_unscaled_chw(&self) -> Result<Tensor> {
        use image::DynamicImage::*;
        let (w, h, c) = (self.width(), self.height(), self.color().channel_count());
        match self {
            ImageLuma8(_) | ImageLumaA8(_) | ImageRgb8(_) | ImageRgba8(_) => {
                raw_chw(self.as_bytes(), w, h, c)
            }
            ImageLuma16(v) => unsigned_samples(v.as_raw(), w, h, c),
            ImageLumaA16(v) => unsigned_samples(v.as_raw(), w, h, c),
            ImageRgb16(v) => unsigned_samples(v.as_raw(), w, h, c),
            ImageRgba16(v) => unsigned_samples(v.as_raw(), w, h, c),
            ImageRgb32F(v) => raw_chw(v.as_raw(), w, h, c),
            ImageRgba32F(v) => raw_chw(v.as_raw(), w, h, c),
            _ => Err(invalid("unsupported decoded image type")),
        }
    }

    fn is_unsigned_16bit(&self) -> bool {
        use image::DynamicImage::*;
        matches!(self, ImageLuma16(_) | ImageLumaA16(_) | ImageRgb16(_) | ImageRgba16(_))
    }
}

pub(super) fn raw_chw<T: rth::kind::Element>(
    values: &[T],
    width: u32,
    height: u32,
    channels: u8,
) -> Result<Tensor> {
    let (h, w, c) = (i64::from(height), i64::from(width), i64::from(channels));
    let len = h
        .checked_mul(w)
        .and_then(|n| n.checked_mul(c))
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| invalid("decoded image dimensions overflow"))?;
    let values = values.get(..len).ok_or_else(|| invalid("invalid decoded image storage"))?;
    Tensor::f_from_slice(values)?.f_view([h, w, c])?.f_permute([2, 0, 1])
}

fn unsigned_samples(values: &[u16], width: u32, height: u32, channels: u8) -> Result<Tensor> {
    raw_chw(&values.iter().copied().map(i32::from).collect::<Vec<_>>(), width, height, channels)
}

/// Converts a decoded image to CHW without scaling its samples.
/// Unsigned 16-bit samples are returned as Int32.
pub fn pil_to_tensor(img: &(impl PillowSource + ?Sized)) -> Result<Tensor> {
    img.to_unscaled_chw()
}

/// Converts decoded samples to contiguous CHW, scaling byte images to
/// Float32 in `[0, 1]`. Signed integer and float samples keep their values,
/// and unsigned 16-bit samples remain lossless Int32.
pub fn to_tensor(img: &(impl PillowSource + ?Sized)) -> Result<Tensor> {
    let tensor = pil_to_tensor(img)?.f_contiguous()?;
    if tensor.f_kind()? == Kind::Uint8 {
        to_dtype(&tensor, Kind::Float, true)
    } else {
        Ok(tensor)
    }
}

/// Converts a decoded image to contiguous CHW with optional dtype scaling.
/// When scaling unsigned 16-bit samples to float, divides by 65535.
pub fn to_decoded_dtype(
    img: &(impl PillowSource + ?Sized),
    dtype: Kind,
    scale: bool,
) -> Result<Tensor> {
    let tensor = pil_to_tensor(img)?;
    let output = if img.is_unsigned_16bit() {
        to_unsigned16_dtype(&tensor, dtype, scale)?
    } else {
        to_dtype(&tensor, dtype, scale)?
    };
    output.f_contiguous()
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
    let (channels, width, height, pixels) = tensor_pixels(img)?;
    let kind = img.f_kind()?;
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

pub(super) fn tensor_pixels(img: &Tensor) -> Result<(i64, u32, u32, Tensor)> {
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
    let pixels = img
        .f_reshape([channels, i64::from(height), i64::from(width)])?
        .f_permute([1, 2, 0])?
        .f_to_device(rth::Device::Cpu)?
        .f_reshape([-1])?;
    Ok((channels, width, height, pixels))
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
/// Scaling uses the tensor dtype's range. Use [to_decoded_dtype] before
/// discarding the decoded mode when normalizing unsigned 16-bit pixels.
pub fn to_dtype(img: &Tensor, dtype: Kind, scale: bool) -> Result<Tensor> {
    to_dtype_with_unsigned16(img, dtype, scale, false)
}

/// Converts an image whose unsigned 16-bit samples are stored in an Int32
/// tensor, such as the output of decoding a 16-bit PNG. With scaling enabled,
/// the source range is 0–65535.
pub fn to_unsigned16_dtype(img: &Tensor, dtype: Kind, scale: bool) -> Result<Tensor> {
    if img.f_kind()? != Kind::Int {
        return Err(invalid("unsigned 16-bit image samples require Int32 storage"));
    }
    to_dtype_with_unsigned16(img, dtype, scale, true)
}

fn to_dtype_with_unsigned16(
    img: &Tensor,
    dtype: Kind,
    scale: bool,
    unsigned16: bool,
) -> Result<Tensor> {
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
    let source_bits = || if unsigned16 { Ok(16) } else { bits(input) };
    match (float_kind(input), float_kind(dtype)) {
        (true, true) => img.f_to_kind(dtype),
        (false, true) => {
            let max = ((1u64 << source_bits()?) - 1) as f64;
            if unsigned16 && matches!(dtype, Kind::Half | Kind::BFloat16) {
                img.f_to_kind(Kind::Float)?.f_div_scalar(max)?.f_to_kind(dtype)
            } else {
                img.f_to_kind(dtype)?.f_div_scalar(max)
            }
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
            let (src, dst) = (source_bits()?, bits(dtype)?);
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
