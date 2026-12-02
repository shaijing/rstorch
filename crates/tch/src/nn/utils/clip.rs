use crate::{Device, Kind, Result, TchError, Tensor};
use std::borrow::Borrow;

#[derive(Debug, Clone, Copy)]
pub struct ClipGradNormOptions {
    pub norm_type: f64,
    pub error_if_nonfinite: bool,
}

impl Default for ClipGradNormOptions {
    fn default() -> Self {
        Self { norm_type: 2.0, error_if_nonfinite: false }
    }
}

/// Clips the gradients in place and returns their total norm before clipping.
/// Parameters with undefined gradients are ignored.
pub fn clip_grad_norm(
    parameters: &[impl Borrow<Tensor>],
    max_norm: f64,
    options: ClipGradNormOptions,
) -> Result<Tensor> {
    let _guard = crate::no_grad_guard();
    check_limit(max_norm)?;
    let grads = gradients(parameters)?;
    let total = get_total_norm(&grads, options)?;
    scale_gradients(grads, max_norm, &total)?;
    Ok(total)
}

/// Clips gradients to the interval `[-clip_value, clip_value]`.
/// Sparse COO gradients must be coalesced.
pub fn clip_grad_value(parameters: &[impl Borrow<Tensor>], clip_value: f64) -> Result<()> {
    let _guard = crate::no_grad_guard();
    check_limit(clip_value)?;
    let grads = gradients(parameters)?;
    let values = grads
        .iter()
        .map(|grad| {
            if grad.is_sparse() {
                if !grad.f_is_coalesced()? {
                    return Err(TchError::Torch(
                        "gradient value clipping requires coalesced sparse gradients".into(),
                    ));
                }
                grad.f_internal_values()
            } else {
                Ok(grad.shallow_clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    for mut value in values {
        let _ = value.f_clamp_(-clip_value, clip_value)?;
    }
    Ok(())
}

/// Returns the norm of the stacked per-tensor norms. The result resides on the
/// first tensor's device, or on CPU when the slice is empty.
pub fn get_total_norm(
    tensors: &[impl Borrow<Tensor>],
    options: ClipGradNormOptions,
) -> Result<Tensor> {
    let _guard = crate::no_grad_guard();
    if options.norm_type.is_nan() {
        return Err(TchError::Torch("gradient norm order must not be NaN".into()));
    }
    let Some(first) = tensors.first() else {
        return Tensor::f_zeros([], (Kind::Float, Device::Cpu));
    };
    let device = first.borrow().device();
    let norm = |tensor: &Tensor| {
        tensor.f_linalg_vector_norm(options.norm_type, None::<&[i64]>, false, None)
    };
    let norms = tensors
        .iter()
        .map(|tensor| {
            let tensor = tensor.borrow();
            let value = if tensor.is_sparse() {
                if options.norm_type < 0. {
                    return Err(TchError::Torch(
                        "negative norm orders require dense gradients".into(),
                    ));
                }
                let values = tensor.f_coalesce()?.f_internal_values()?;
                if values.numel() == 0 && tensor.numel() != 0 && options.norm_type.is_infinite() {
                    return Tensor::f_zeros([], (values.kind(), device));
                }
                norm(&values)?
            } else {
                norm(tensor)?
            };
            value.f_to_device(device)
        })
        .collect::<Result<Vec<_>>>()?;
    let total = norm(&Tensor::f_stack(&norms, 0)?)?;
    if options.error_if_nonfinite && total.f_isfinite()?.int64_value(&[]) == 0 {
        return Err(TchError::Torch("the total gradient norm is nonfinite".into()));
    }
    Ok(total)
}

/// Scales gradients using an already computed total norm.
pub fn clip_grads_with_norm(
    parameters: &[impl Borrow<Tensor>],
    max_norm: f64,
    total_norm: &Tensor,
) -> Result<()> {
    let _guard = crate::no_grad_guard();
    check_limit(max_norm)?;
    if total_norm.dim() != 0 || !total_norm.f_is_floating_point()? {
        return Err(TchError::Shape("total gradient norm must be a real scalar tensor".into()));
    }
    scale_gradients(gradients(parameters)?, max_norm, total_norm)
}

fn scale_gradients(grads: Vec<Tensor>, max_norm: f64, total_norm: &Tensor) -> Result<()> {
    let factor =
        total_norm.f_add_scalar(1e-6)?.f_reciprocal()?.f_mul_scalar(max_norm)?.f_clamp_max(1.)?;
    for mut grad in grads {
        let factor = factor.f_to_device(grad.device())?;
        let _ = grad.f_mul_(&factor)?;
    }
    Ok(())
}

fn gradients(parameters: &[impl Borrow<Tensor>]) -> Result<Vec<Tensor>> {
    let mut grads = Vec::new();
    for parameter in parameters {
        let grad = parameter.borrow().f_grad()?;
        if grad.defined() {
            grads.push(grad);
        }
    }
    Ok(grads)
}

fn check_limit(limit: f64) -> Result<()> {
    if limit.is_nan() || limit < 0. {
        Err(TchError::Torch("gradient clipping limit must be nonnegative".into()))
    } else {
        Ok(())
    }
}
