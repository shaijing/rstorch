use rth::{Kind, Result, Tensor};

use super::{dimensions, float_kind, invalid};

/// Converts an 8-bit decoded image to CHW, retaining the original channels.
pub fn pil_to_tensor(img: &image::DynamicImage) -> Result<Tensor> {
    let (height, width) = (i64::from(img.height()), i64::from(img.width()));
    if img.color().bytes_per_pixel() != img.color().channel_count() {
        return Err(invalid("pil_to_tensor requires an 8-bit image"));
    }
    Tensor::f_from_slice(img.as_bytes())?
        .f_view([height, width, i64::from(img.color().channel_count())])?
        .f_permute([2, 0, 1])
}

/// Converts an 8-bit decoded image to a float CHW tensor in `[0, 1]`.
pub fn to_tensor(img: &image::DynamicImage) -> Result<Tensor> {
    to_dtype(&pil_to_tensor(img)?.f_contiguous()?, Kind::Float, true)
}

/// Casts an image, optionally scaling between integer and floating-point ranges.
/// Supports unsigned 8-bit, signed integer, and floating-point image types.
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
