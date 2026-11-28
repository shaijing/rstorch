use super::optimizer::{error, nonnegative};
use super::tensor_ops::{copy_tensor, coupled_decay, real_view, reject_sparse, zeros_state};
use super::OptimizerParameterState;
use crate::{Result, Tensor};

fn unit_interval(name: &str, value: f64) -> Result<()> {
    if (0.0..1.0).contains(&value) {
        Ok(())
    } else {
        Err(error(format!("{name} must be in [0, 1)")))
    }
}

/// Per-parameter Adam and AdamW state.
#[derive(Debug, Default)]
pub struct AdamState {
    step: u64,
    mean: Option<Tensor>,
    variance: Option<Tensor>,
    max_variance: Option<Tensor>,
}

impl OptimizerParameterState for AdamState {
    fn copy_state(&self) -> Result<Self> {
        Ok(Self {
            step: self.step,
            mean: copy_tensor(&self.mean)?,
            variance: copy_tensor(&self.variance)?,
            max_variance: copy_tensor(&self.max_variance)?,
        })
    }
}

pub(super) struct AdamUpdate {
    pub(super) beta1: f64,
    pub(super) beta2: f64,
    pub(super) wd: f64,
    pub(super) eps: f64,
    pub(super) amsgrad: bool,
    pub(super) decoupled_decay: bool,
}

impl AdamUpdate {
    pub(super) fn validate(&self) -> Result<()> {
        unit_interval("beta1", self.beta1)?;
        unit_interval("beta2", self.beta2)?;
        nonnegative("epsilon", self.eps)?;
        nonnegative("weight decay", self.wd)
    }

    pub(super) fn update(
        &self,
        lr: f64,
        param: &mut Tensor,
        grad: &Tensor,
        state: &mut AdamState,
    ) -> Result<()> {
        reject_sparse(grad, "Adam and AdamW")?;
        let step = state.step.checked_add(1).ok_or_else(|| error("Adam step overflow"))?;
        let grad = coupled_decay(param, grad, if self.decoupled_decay { 0. } else { self.wd })?;
        let grad = real_view(&grad)?;
        let mut param = real_view(param)?;
        let mean = zeros_state(&mut state.mean, &param)?;
        let variance = zeros_state(&mut state.variance, &param)?;
        let _ = mean.f_lerp_(&grad, 1. - self.beta1)?;
        let _ = variance.f_mul_scalar_(self.beta2)?;
        let _ = variance.f_addcmul_with_value_(&grad, &grad, 1. - self.beta2)?;
        let variance = if self.amsgrad {
            let maximum = zeros_state(&mut state.max_variance, &param)?;
            maximum.f_copy_(&maximum.f_maximum(variance)?)?;
            maximum
        } else {
            variance
        };
        let bias1 = 1. - self.beta1.powf(step as f64);
        let bias2 = 1. - self.beta2.powf(step as f64);
        let denom = variance.f_sqrt()?.f_div_scalar(bias2.sqrt())?.f_add_scalar(self.eps)?;
        if self.decoupled_decay && self.wd != 0. {
            let _ = param.f_mul_scalar_(1. - lr * self.wd)?;
        }
        let _ = param.f_addcdiv_with_value_(mean, &denom, -lr / bias1)?;
        state.step = step;
        Ok(())
    }
}
