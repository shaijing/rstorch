//! Sigmoid focal loss for dense classification.

use rth::{Reduction, Result, Tensor};

use super::invalid;

/// Computes focal loss for binary targets with the same shape as the logits.
///
/// Use `alpha = -1` to disable class weighting. With `gamma = 0` and
/// `alpha = -1`, this is binary cross-entropy with logits.
pub fn sigmoid_focal_loss(
    inputs: &Tensor,
    targets: &Tensor,
    alpha: f64,
    gamma: f64,
    reduction: Reduction,
) -> Result<Tensor> {
    if inputs.size() != targets.size() {
        return Err(invalid("focal loss logits and targets must have identical shapes"));
    }
    if !(0.0..=1.0).contains(&alpha) && alpha != -1.0 {
        return Err(invalid("focal loss alpha must be -1 or in [0, 1]"));
    }
    if !gamma.is_finite() {
        return Err(invalid("focal loss gamma must be finite"));
    }
    if matches!(reduction, Reduction::Other(_)) {
        return Err(invalid("unsupported focal loss reduction"));
    }
    let prob = inputs.f_sigmoid()?;
    let negative = targets.f_rsub_scalar(1.0)?;
    let p_t = prob.f_mul(targets)?.f_add(&prob.f_rsub_scalar(1.0)?.f_mul(&negative)?)?;
    let ce = inputs.f_binary_cross_entropy_with_logits(
        targets,
        None::<&Tensor>,
        None,
        Reduction::None,
    )?;
    let loss = ce.f_mul(&p_t.f_rsub_scalar(1.0)?.f_pow_tensor_scalar(gamma)?)?;
    let loss = if alpha >= 0.0 {
        let alpha_t = targets.f_mul_scalar(alpha)?.f_add(&negative.f_mul_scalar(1.0 - alpha)?)?;
        loss.f_mul(&alpha_t)?
    } else {
        loss
    };
    match reduction {
        Reduction::None => Ok(loss),
        Reduction::Mean => loss.f_mean(None),
        Reduction::Sum => loss.f_sum(None),
        Reduction::Other(_) => unreachable!(),
    }
}
