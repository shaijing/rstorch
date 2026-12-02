//! ATen operations with a broadcastable boolean validity mask.

use crate::{Kind, Result, RthError, Tensor};

pub(crate) fn broadcast_pair(input: &Tensor, mask: &Tensor) -> Result<(Tensor, Tensor)> {
    if mask.kind() != Kind::Bool {
        return Err(RthError::Kind("validity mask must be boolean".into()));
    }
    let mut tensors = Tensor::f_broadcast_tensors(&[input, mask])?.into_iter();
    Ok((tensors.next().unwrap(), tensors.next().unwrap()))
}

fn filled(input: &Tensor, mask: &Tensor, value: f64) -> Result<Tensor> {
    let (input, mask) = broadcast_pair(input, mask)?;
    input.f_masked_fill(&mask.f_logical_not()?, value)
}

pub fn sum(
    input: &Tensor,
    mask: &Tensor,
    dims: &[i64],
    keepdim: bool,
    kind: Option<Kind>,
) -> Result<Tensor> {
    filled(input, mask, 0.)?.f_sum_dim_intlist(dims, keepdim, kind)
}

pub fn prod(
    input: &Tensor,
    mask: &Tensor,
    dim: i64,
    keepdim: bool,
    kind: Option<Kind>,
) -> Result<Tensor> {
    filled(input, mask, 1.)?.f_prod_dim_int(dim, keepdim, kind)
}

/// Returns NaN for a slice with no valid entries.
pub fn mean(
    input: &Tensor,
    mask: &Tensor,
    dims: &[i64],
    keepdim: bool,
    kind: Option<Kind>,
) -> Result<Tensor> {
    let (input, mask) = broadcast_pair(input, mask)?;
    let kind = kind.unwrap_or_else(|| float_kind(input.kind()));
    let sum = sum(&input, &mask, dims, keepdim, Some(kind))?;
    sum.f_div(&mask.f_sum_dim_intlist(dims, keepdim, Kind::Int64)?)
}

fn float_kind(kind: Kind) -> Kind {
    match kind {
        Kind::Half
        | Kind::BFloat16
        | Kind::Float
        | Kind::Double
        | Kind::ComplexHalf
        | Kind::ComplexFloat
        | Kind::ComplexDouble => kind,
        _ => Kind::Float,
    }
}

pub fn var(
    input: &Tensor,
    mask: &Tensor,
    dims: &[i64],
    correction: i64,
    keepdim: bool,
) -> Result<Tensor> {
    let (input, mask) = broadcast_pair(input, mask)?;
    let clean = input.f_masked_fill(&mask.f_logical_not()?, 0.)?;
    let count = mask.f_sum_dim_intlist(dims, true, Kind::Int64)?;
    let mean = clean
        .f_sum_dim_intlist(dims, true, float_kind(clean.kind()))?
        .f_div(&count.f_clamp_min(1)?)?;
    let squared = clean.f_sub(&mean)?.f_abs()?.f_square()?;
    let numerator = sum(&squared, &mask, dims, keepdim, None)?;
    let count = mask.f_sum_dim_intlist(dims, keepdim, Kind::Int64)?;
    let empty = count.f_eq(0)?;
    let denominator = count.f_sub_scalar(correction)?.f_clamp_min(0)?.f_masked_fill(&empty, 1)?;
    numerator.f_div(&denominator)?.f_masked_fill(&empty, f64::NAN)
}

pub fn std(
    input: &Tensor,
    mask: &Tensor,
    dims: &[i64],
    correction: i64,
    keepdim: bool,
) -> Result<Tensor> {
    var(input, mask, dims, correction, keepdim)?.f_sqrt()
}

fn extrema(input: &Tensor, mask: &Tensor, max: bool) -> Result<Tensor> {
    let (input, mask) = broadcast_pair(input, mask)?;
    use crate::Scalar;
    let integer = match input.kind() {
        Kind::Uint8 => Some((0, 255)),
        Kind::Int8 => Some((i8::MIN as i64, i8::MAX as i64)),
        Kind::Int16 => Some((i16::MIN as i64, i16::MAX as i64)),
        Kind::Int => Some((i32::MIN as i64, i32::MAX as i64)),
        Kind::Int64 => Some((i64::MIN, i64::MAX)),
        Kind::Bool => Some((0, 1)),
        _ => None,
    };
    let identity = if let Some((low, high)) = integer {
        Scalar::from(if max { low } else { high })
    } else {
        Scalar::from(if max { f64::NEG_INFINITY } else { f64::INFINITY })
    };
    input.f_masked_fill(&mask.f_logical_not()?, identity)
}

pub fn amax(input: &Tensor, mask: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    extrema(input, mask, true)?.f_amax(dims, keepdim)
}

pub fn amin(input: &Tensor, mask: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    extrema(input, mask, false)?.f_amin(dims, keepdim)
}

pub fn logsumexp(input: &Tensor, mask: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    let (input, mask) = broadcast_pair(input, mask)?;
    let input = input.f_to_kind(float_kind(input.kind()))?;
    let input = input.f_masked_fill(&mask.f_logical_not()?, f64::NEG_INFINITY)?;
    let empty = mask.f_sum_dim_intlist(dims, true, Kind::Int64)?.f_eq(0)?;
    let result = input.f_masked_fill(&empty, 0.)?.f_logsumexp(dims, keepdim)?;
    result.f_masked_fill(
        &mask.f_sum_dim_intlist(dims, keepdim, Kind::Int64)?.f_eq(0)?,
        f64::NEG_INFINITY,
    )
}

pub fn norm(input: &Tensor, mask: &Tensor, p: f64, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    let (input, mask) = broadcast_pair(input, mask)?;
    let input = input.f_to_kind(float_kind(input.kind()))?;
    let input = if p < 0. {
        input.f_abs()?.f_masked_fill(&mask.f_logical_not()?, f64::INFINITY)?
    } else {
        input.f_masked_fill(&mask.f_logical_not()?, 0.)?
    };
    input.f_linalg_vector_norm(p, dims, keepdim, None)
}

/// Normalizes only valid elements. Invalid positions are filled with zero.
pub fn normalize(input: &Tensor, mask: &Tensor, p: f64, dim: i64, eps: f64) -> Result<Tensor> {
    if !eps.is_finite() || eps <= 0. {
        return Err(RthError::Torch("normalization epsilon must be finite and positive".into()));
    }
    let (input, mask) = broadcast_pair(input, mask)?;
    let invalid = mask.f_logical_not()?;
    let clean = input.f_masked_fill(&invalid, 0.)?;
    clean
        .f_div(&norm(&clean, &mask, p, &[dim], true)?.f_clamp_min(eps)?)?
        .f_masked_fill(&invalid, 0.)
}

pub fn softmax(input: &Tensor, mask: &Tensor, dim: i64, kind: Option<Kind>) -> Result<Tensor> {
    normalized_exp(input, mask, dim, kind, false)
}

pub fn log_softmax(input: &Tensor, mask: &Tensor, dim: i64, kind: Option<Kind>) -> Result<Tensor> {
    normalized_exp(input, mask, dim, kind, true)
}

fn normalized_exp(
    input: &Tensor,
    mask: &Tensor,
    dim: i64,
    kind: Option<Kind>,
    log: bool,
) -> Result<Tensor> {
    let (input, mask) = broadcast_pair(input, mask)?;
    let input = input.f_to_kind(kind.unwrap_or_else(|| float_kind(input.kind())))?;
    let invalid = mask.f_logical_not()?;
    let empty = mask.f_any_dim(dim, true)?.f_logical_not()?;
    let logits = input.f_masked_fill(&invalid, f64::NEG_INFINITY)?.f_masked_fill(&empty, 0.)?;
    if log {
        logits.f_log_softmax(dim, None)?.f_masked_fill(&invalid, f64::NEG_INFINITY)
    } else {
        logits.f_softmax(dim, None)?.f_masked_fill(&invalid, 0.)
    }
}
