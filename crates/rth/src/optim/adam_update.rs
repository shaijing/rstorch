use super::batch::{tensors, update_batches};
use super::optimizer::{error, nonnegative};
use super::tensor_ops::{copy_tensor, coupled_decay, real_view, reject_sparse, zeros_state};
use super::{OptimizerExecution, OptimizerParameter, OptimizerParameterState};
use crate::{Result, Scalar, Tensor};

fn unit_interval(name: &str, value: f64) -> Result<()> {
    if (0.0..1.0).contains(&value) {
        Ok(())
    } else {
        Err(error(format!("{name} must be in [0, 1)")))
    }
}

/// Per-parameter Adam and AdamW state.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct AdamState {
    step: u64,
    #[serde(with = "crate::checkpoint::tensor::optional")]
    mean: Option<Tensor>,
    #[serde(with = "crate::checkpoint::tensor::optional")]
    variance: Option<Tensor>,
    #[serde(with = "crate::checkpoint::tensor::optional")]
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
        let step = next_step(state)?;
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
        let (step_size, correction) = self.bias_correction(lr, step);
        let denom = variance.f_sqrt()?.f_div_scalar(correction)?.f_add_scalar(self.eps)?;
        if self.decoupled_decay && self.wd != 0. {
            let _ = param.f_mul_scalar_(1. - lr * self.wd)?;
        }
        let _ = param.f_addcdiv_with_value_(mean, &denom, step_size)?;
        state.step = step;
        Ok(())
    }
}

impl AdamUpdate {
    pub(super) fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        batch: &mut [OptimizerParameter<'_, AdamState>],
    ) -> Result<()> {
        update_batches(
            batch,
            execution,
            |entry| self.update(lr, entry.parameter, &entry.gradient, entry.state),
            |mode, batch| self.update_many(lr, mode, batch),
        )
    }

    fn update_many(
        &self,
        lr: f64,
        mode: OptimizerExecution,
        batch: &mut [&mut OptimizerParameter<'_, AdamState>],
    ) -> Result<()> {
        let steps = batch.iter().map(|entry| next_step(entry.state)).collect::<Result<Vec<_>>>()?;
        let (params, mut grads) = tensors(batch);
        let fused = mode == OptimizerExecution::Fused;
        if !fused && !self.decoupled_decay && self.wd != 0. {
            grads = Tensor::f_internal_foreach_add_list(&grads, &params, self.wd)?;
        }
        let (mut params, mut grads) = if fused {
            (params, grads)
        } else {
            (
                params.iter().map(real_view).collect::<Result<Vec<_>>>()?,
                grads.iter().map(real_view).collect::<Result<Vec<_>>>()?,
            )
        };
        let mut means = Vec::with_capacity(batch.len());
        let mut variances = Vec::with_capacity(batch.len());
        let mut maxima = Vec::new();
        for (entry, param) in batch.iter_mut().zip(&params) {
            means.push(zeros_state(&mut entry.state.mean, param)?.shallow_clone());
            variances.push(zeros_state(&mut entry.state.variance, param)?.shallow_clone());
            if self.amsgrad {
                maxima.push(zeros_state(&mut entry.state.max_variance, param)?.shallow_clone());
            }
        }

        if fused {
            let kernel = if self.decoupled_decay {
                Tensor::f_internal_fused_adamw_::<Tensor, Tensor>
            } else {
                Tensor::f_internal_fused_adam_::<Tensor, Tensor>
            };
            let counters: Vec<_> = steps.iter().map(|&step| step as f32).collect();
            let mut counters =
                Tensor::f_from_slice(&counters)?.f_to_device(params[0].device())?.f_unbind(0)?;
            kernel(
                &mut params,
                &mut grads,
                &mut means,
                &mut variances,
                &mut maxima,
                &mut counters,
                lr,
                self.beta1,
                self.beta2,
                self.wd,
                self.eps,
                self.amsgrad,
                false,
                None,
                None,
            )?;
        } else {
            Tensor::f_internal_foreach_lerp_scalar_(&mut means, &grads, 1. - self.beta1)?;
            Tensor::f_internal_foreach_mul_(&mut variances, self.beta2)?;
            Tensor::f_internal_foreach_addcmul_(&mut variances, &grads, &grads, 1. - self.beta2)?;
            let mut denom = if self.amsgrad {
                Tensor::f_internal_foreach_maximum_list_(&mut maxima, &variances)?;
                Tensor::f_internal_foreach_sqrt(&maxima)?
            } else {
                Tensor::f_internal_foreach_sqrt(&variances)?
            };
            let (step_sizes, bias_corrections): (Vec<_>, Vec<_>) = steps
                .iter()
                .map(|&step| {
                    let (size, correction) = self.bias_correction(lr, step);
                    (Scalar::from(size), Scalar::from(correction))
                })
                .unzip();
            Tensor::f_internal_foreach_div_scalarlist_(&mut denom, &bias_corrections)?;
            Tensor::f_internal_foreach_add_(&mut denom, self.eps)?;
            if self.decoupled_decay && self.wd != 0. {
                Tensor::f_internal_foreach_mul_(&mut params, 1. - lr * self.wd)?;
            }
            Tensor::f_internal_foreach_addcdiv_scalarlist_(
                &mut params,
                &means,
                &denom,
                &step_sizes,
            )?;
        }
        for (entry, step) in batch.iter_mut().zip(steps) {
            entry.state.step = step;
        }
        Ok(())
    }

    fn bias_correction(&self, lr: f64, step: u64) -> (f64, f64) {
        let bias1 = 1. - self.beta1.powf(step as f64);
        let bias2 = 1. - self.beta2.powf(step as f64);
        (-lr / bias1, bias2.sqrt())
    }
}

fn next_step(state: &AdamState) -> Result<u64> {
    state.step.checked_add(1).ok_or_else(|| error("Adam step overflow"))
}
