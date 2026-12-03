use rth::{Kind, Result, Tensor};

use super::{dimensions, float_kind, invalid, pad, to_dtype, PaddingMode};

fn color_input(img: &Tensor) -> Result<(i64, Kind, f64)> {
    let [c, _, _] = dimensions(img)?;
    let kind = img.f_kind()?;
    if c != 1 && c != 3 {
        return Err(invalid("color transforms require one or three channels"));
    }
    let bound = match kind {
        Kind::Uint8 => 255.0,
        Kind::Int8 => i8::MAX as f64,
        Kind::Int16 => i16::MAX as f64,
        Kind::Int => i32::MAX as f64,
        Kind::Int64 => i64::MAX as f64,
        _ if float_kind(kind) => 1.0,
        _ => return Err(invalid("unsupported image dtype")),
    };
    Ok((c, kind, bound))
}

fn nonnegative(value: f64) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(invalid("color factor must be finite and nonnegative"))
    }
}

pub fn rgb_to_grayscale(img: &Tensor, channels: i64) -> Result<Tensor> {
    let (c, kind, _) = color_input(img)?;
    if !matches!(channels, 1 | 3) {
        return Err(invalid("grayscale output must have one or three channels"));
    }
    let luma = if c == 1 {
        img.shallow_clone()
    } else {
        let r = img.f_narrow(-3, 0, 1)?.f_mul_scalar(0.2989)?;
        let g = img.f_narrow(-3, 1, 1)?.f_mul_scalar(0.587)?;
        let b = img.f_narrow(-3, 2, 1)?.f_mul_scalar(0.114)?;
        r.f_add(&g)?.f_add(&b)?.f_to_kind(kind)?
    };
    let mut shape = img.size();
    let rank = shape.len();
    shape[rank - 3] = channels;
    luma.f_expand(shape, false)
}

fn blend(img: &Tensor, other: &Tensor, factor: f64, kind: Kind, bound: f64) -> Result<Tensor> {
    img.f_mul_scalar(factor)?
        .f_add(&other.f_mul_scalar(1.0 - factor)?)?
        .f_clamp(0.0, bound)?
        .f_to_kind(kind)
}

pub fn adjust_brightness(img: &Tensor, factor: f64) -> Result<Tensor> {
    nonnegative(factor)?;
    let (_, kind, bound) = color_input(img)?;
    img.f_mul_scalar(factor)?.f_clamp(0.0, bound)?.f_to_kind(kind)
}

pub fn adjust_contrast(img: &Tensor, factor: f64) -> Result<Tensor> {
    nonnegative(factor)?;
    let (_, kind, bound) = color_input(img)?;
    let mean = rgb_to_grayscale(img, 1)?.f_mean_dim(
        [-3i64, -2, -1].as_slice(),
        true,
        if float_kind(kind) { kind } else { Kind::Float },
    )?;
    blend(img, &mean, factor, kind, bound)
}

pub fn adjust_saturation(img: &Tensor, factor: f64) -> Result<Tensor> {
    nonnegative(factor)?;
    let (c, kind, bound) = color_input(img)?;
    if c == 1 {
        return Ok(img.shallow_clone());
    }
    blend(img, &rgb_to_grayscale(img, 1)?, factor, kind, bound)
}

pub fn adjust_hue(img: &Tensor, factor: f64) -> Result<Tensor> {
    if !(-0.5..=0.5).contains(&factor) {
        return Err(invalid("hue factor must be in [-0.5, 0.5]"));
    }
    let (c, kind, _) = color_input(img)?;
    if c == 1 {
        return Ok(img.shallow_clone());
    }
    let img = to_dtype(img, Kind::Float, true)?;
    let channels = img.f_unbind(-3)?;
    let (r, g, b) = (&channels[0], &channels[1], &channels[2]);
    let value = img.f_amax([-3], false)?;
    let range = value.f_sub(&img.f_amin([-3], false)?)?;
    let gray = range.f_eq(0)?;
    let ones = range.f_ones_like()?;
    let saturation = range.f_div(&ones.f_where_self(&gray, &value)?)?;
    let divisor = ones.f_where_self(&gray, &range)?;
    let rc = value.f_sub(r)?.f_div(&divisor)?;
    let gc = value.f_sub(g)?.f_div(&divisor)?;
    let bc = value.f_sub(b)?.f_div(&divisor)?;
    let hue = bc.f_sub(&gc)?.f_where_self(
        &value.f_eq_tensor(r)?,
        &rc.f_add_scalar(2.0)?
            .f_sub(&bc)?
            .f_where_self(&value.f_eq_tensor(g)?, &gc.f_add_scalar(4.0)?.f_sub(&rc)?)?,
    )?;
    let hue = hue
        .f_div_scalar(6.0)?
        .f_add_scalar(1.0)?
        .f_fmod(1.0)?
        .f_add_scalar(factor)?
        .f_remainder(1.0)?
        .f_mul_scalar(6.0)?;
    let sector = hue.f_floor()?;
    let frac = hue.f_sub(&sector)?;
    let p = value.f_mul(&saturation.f_rsub_scalar(1.0)?)?.f_clamp(0.0, 1.0)?;
    let q = value.f_mul(&saturation.f_mul(&frac)?.f_rsub_scalar(1.0)?)?.f_clamp(0.0, 1.0)?;
    let t = value
        .f_mul(&saturation.f_mul(&frac.f_rsub_scalar(1.0)?)?.f_rsub_scalar(1.0)?)?
        .f_clamp(0.0, 1.0)?;
    let sector = sector.f_to_kind(Kind::Int64)?.f_remainder(6)?.f_unsqueeze(-3)?;
    let select = |values: [&Tensor; 6]| {
        Tensor::f_stack(&values, -3)?.f_gather(-3, &sector, false)?.f_squeeze_dim(-3)
    };
    let r = select([&value, &q, &p, &p, &t, &value])?;
    let g = select([&t, &value, &value, &q, &p, &p])?;
    let b = select([&p, &p, &t, &value, &value, &q])?;
    to_dtype(&Tensor::f_stack(&[r, g, b], -3)?, kind, true)
}

pub fn adjust_gamma(img: &Tensor, gamma: f64, gain: f64) -> Result<Tensor> {
    nonnegative(gamma)?;
    let (_, kind, _) = color_input(img)?;
    let working = if float_kind(kind) { kind } else { Kind::Float };
    let result = to_dtype(img, working, true)?
        .f_pow_tensor_scalar(gamma)?
        .f_mul_scalar(gain)?
        .f_clamp(0.0, 1.0)?;
    to_dtype(&result, kind, true)
}

pub fn invert(img: &Tensor) -> Result<Tensor> {
    let (_, kind, bound) = color_input(img)?;
    if float_kind(kind) {
        img.f_rsub_scalar(bound)
    } else {
        img.f_rsub_scalar(bound as i64)
    }
}

pub fn solarize(img: &Tensor, threshold: f64) -> Result<Tensor> {
    let (_, _, bound) = color_input(img)?;
    if !threshold.is_finite() || threshold > bound {
        return Err(invalid(
            "solarize threshold must be finite and no greater than the dtype bound",
        ));
    }
    invert(img)?.f_where_self(&img.f_ge(threshold)?, img)
}

pub fn posterize(img: &Tensor, bits: u8) -> Result<Tensor> {
    color_input(img)?;
    if bits > 8 || img.f_kind()? != Kind::Uint8 {
        return Err(invalid("posterize requires uint8 and bits in 0..=8"));
    }
    let mask = (255u16 << (8 - bits)) & 255;
    img.f_bitwise_and(i64::from(mask))
}

pub fn autocontrast(img: &Tensor) -> Result<Tensor> {
    let (_, kind, bound) = color_input(img)?;
    let input = img.f_to_kind(if float_kind(kind) { kind } else { Kind::Float })?;
    let min = input.f_amin([-2, -1], true)?;
    let max = input.f_amax([-2, -1], true)?;
    let constant = max.f_eq_tensor(&min)?;
    let stretched = input
        .f_sub(&min)?
        .f_mul(&max.f_sub(&min)?.f_reciprocal()?.f_mul_scalar(bound)?)?
        .f_clamp(0.0, bound)?;
    input.f_where_self(&constant, &stretched)?.f_to_kind(kind)
}

/// Gaussian blur with reflection padding and separate horizontal and vertical kernels.
pub fn gaussian_blur(img: &Tensor, kernel_size: [i64; 2], sigma: [f64; 2]) -> Result<Tensor> {
    let [c, h, w] = dimensions(img)?;
    let [kh, kw] = kernel_size;
    if kernel_size.iter().any(|&n| n <= 0 || n % 2 == 0)
        || sigma.iter().any(|&s| !s.is_finite() || s <= 0.0)
    {
        return Err(invalid(
            "Gaussian blur requires positive odd kernels and positive finite sigmas",
        ));
    }
    let kind = img.f_kind()?;
    let working = if float_kind(kind) { kind } else { Kind::Float };
    let kernel = |size: i64, sigma: f64| {
        let radius = size / 2;
        let values = Tensor::f_arange_start(-radius, radius + 1, (working, img.device()))?
            .f_div_scalar(sigma)?
            .f_pow_tensor_scalar(2)?
            .f_mul_scalar(-0.5)?
            .f_exp()?;
        values.f_div(&values.f_sum(working)?)
    };
    let y = kernel(kh, sigma[0])?.f_view([kh, 1])?;
    let x = kernel(kw, sigma[1])?.f_view([1, kw])?;
    let weights = y.f_mul(&x)?.f_view([1, 1, kh, kw])?.f_expand([c, 1, kh, kw], true)?;
    let input = img.f_reshape([-1, c, h, w])?.f_to_kind(working)?;
    let input = pad(&input, [kw / 2, kh / 2, kw / 2, kh / 2], PaddingMode::Reflect)?;
    let out = input.f_conv2d(&weights, None::<&Tensor>, [1, 1], [0, 0], [1, 1], c)?;
    let out = if kind == working { out } else { out.f_round()?.f_to_kind(kind)? };
    out.f_reshape(img.size())
}

pub fn adjust_sharpness(img: &Tensor, factor: f64) -> Result<Tensor> {
    nonnegative(factor)?;
    let (c, kind, bound) = color_input(img)?;
    let [_, h, w] = dimensions(img)?;
    if h <= 2 || w <= 2 {
        return Ok(img.shallow_clone());
    }
    let working = if float_kind(kind) { kind } else { Kind::Float };
    let kernel = Tensor::f_from_slice(&[1.0f32, 1.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0])?
        .f_to_device(img.device())?
        .f_to_kind(working)?
        .f_div_scalar(13.0)?
        .f_view([1, 1, 3, 3])?
        .f_expand([c, 1, 3, 3], true)?;
    let input = img.f_reshape([-1, c, h, w])?.f_to_kind(working)?;
    let blurred = input.f_conv2d(&kernel, None::<&Tensor>, [1, 1], [0, 0], [1, 1], c)?;
    let blurred = if kind == working { blurred } else { blurred.f_round()?.f_to_kind(kind)? };
    let source = img.f_reshape([-1, c, h, w])?;
    let interior = source.f_narrow(-2, 1, h - 2)?.f_narrow(-1, 1, w - 2)?;
    let sharp = blend(&interior, &blurred, factor, kind, bound)?;
    super::erase(&source, 1, 1, h - 2, w - 2, &sharp)?.f_reshape(img.size())
}

pub fn equalize(img: &Tensor) -> Result<Tensor> {
    let (c, kind, _) = color_input(img)?;
    let [_, h, w] = dimensions(img)?;
    if kind != Kind::Uint8 {
        return Err(invalid("equalize requires uint8 input"));
    }
    let channels = img.f_reshape([-1, h, w])?;
    let mut output = Vec::new();
    for channel in channels.f_unbind(0)? {
        let data = channel.f_reshape([-1])?.f_to_kind(Kind::Int64)?;
        let hist = data.f_bincount(None::<&Tensor>, 256)?;
        let max = data.f_max()?.int64_value(&[]);
        let step = (data.numel() as i64 - hist.int64_value(&[max])) / 255;
        if step == 0 {
            output.push(channel);
        } else {
            let lut = hist
                .f_cumsum(0, Kind::Int64)?
                .f_add_scalar(step / 2)?
                .f_floor_divide_scalar(step)?
                .f_constant_pad_nd([1, 0])?
                .f_narrow(0, 0, 256)?
                .f_clamp(0, 255)?;
            output.push(lut.f_index_select(0, &data)?.f_to_kind(kind)?.f_view([h, w])?);
        }
    }
    if output.is_empty() {
        return Ok(img.shallow_clone());
    }
    debug_assert_eq!(output.len() % c as usize, 0);
    Tensor::f_stack(&output, 0)?.f_reshape(img.size())
}
