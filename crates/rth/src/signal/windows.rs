//! Window functions for signal processing.

use crate::{Device, Kind, Tensor};

include!(concat!(env!("OUT_DIR"), "/signal/windows.rs"));

/// Symmetric by default. Set `symmetric` to false for a periodic window.
#[derive(Debug, Clone, Copy)]
pub struct WindowOptions {
    pub symmetric: bool,
    pub kind: Kind,
    pub device: Device,
}

impl Default for WindowOptions {
    fn default() -> Self {
        Self { symmetric: true, kind: Kind::Float, device: Device::Cpu }
    }
}

fn positions(length: i64, options: WindowOptions) -> crate::Result<Tensor> {
    if length < 0 || !matches!(options.kind, Kind::Float | Kind::Double) {
        return Err(crate::RthError::Shape(
            "windows require a nonnegative length and a Float or Double dtype".into(),
        ));
    }
    Tensor::f_arange(length, (options.kind, options.device))
}

fn extent(length: i64, options: WindowOptions) -> f64 {
    length as f64 - f64::from(options.symmetric || length <= 1)
}

pub fn cosine(length: i64, options: WindowOptions) -> crate::Result<Tensor> {
    let n = positions(length, options)?;
    let denominator = (extent(length, options) + 1.).max(1.);
    n.f_add_scalar(0.5)?.f_mul_scalar(std::f64::consts::PI / denominator)?.f_sin()
}

pub fn exponential(
    length: i64,
    center: Option<f64>,
    tau: f64,
    options: WindowOptions,
) -> crate::Result<Tensor> {
    if !tau.is_finite() || tau <= 0. || center.is_some_and(|c| !c.is_finite() || options.symmetric)
    {
        return Err(crate::RthError::Torch(
            "exponential window requires positive tau and a center only for periodic windows"
                .into(),
        ));
    }
    positions(length, options)?
        .f_sub_scalar(center.unwrap_or(extent(length, options) / 2.))?
        .f_abs()?
        .f_mul_scalar(-1. / tau)?
        .f_exp()
}

pub fn gaussian(length: i64, std: f64, options: WindowOptions) -> crate::Result<Tensor> {
    if !std.is_finite() || std <= 0. {
        return Err(crate::RthError::Torch(
            "gaussian window requires a finite positive standard deviation".into(),
        ));
    }
    positions(length, options)?
        .f_sub_scalar(extent(length, options) / 2.)?
        .f_div_scalar(std * 2f64.sqrt())?
        .f_square()?
        .f_neg()?
        .f_exp()
}

pub fn general_cosine(
    length: i64,
    coefficients: &[f64],
    options: WindowOptions,
) -> crate::Result<Tensor> {
    let n = positions(length, options)?;
    if length <= 1 {
        return n.f_ones_like();
    }
    if coefficients.is_empty() {
        return Err(crate::RthError::Torch(
            "general cosine window requires at least one coefficient".into(),
        ));
    }
    let phase = n.f_mul_scalar(std::f64::consts::TAU / extent(length, options))?;
    let mut output = n.f_zeros_like()?;
    for (i, &coefficient) in coefficients.iter().enumerate() {
        let signed = if i % 2 == 0 { coefficient } else { -coefficient };
        output = output.f_add(&phase.f_mul_scalar(i as f64)?.f_cos()?.f_mul_scalar(signed)?)?;
    }
    Ok(output)
}

pub fn general_hamming(length: i64, alpha: f64, options: WindowOptions) -> crate::Result<Tensor> {
    general_cosine(length, &[alpha, 1. - alpha], options)
}

pub fn nuttall(length: i64, options: WindowOptions) -> crate::Result<Tensor> {
    general_cosine(length, &[0.3635819, 0.4891775, 0.1365995, 0.0106411], options)
}
