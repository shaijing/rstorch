use super::batch::{tensors, update_batches};
use super::optimizer::{error, nonnegative};
use super::tensor_ops::{copy_tensor, coupled_decay, reject_sparse};
use super::{OptimizerConfig, OptimizerExecution, OptimizerParameter, OptimizerParameterState};
use crate::{Result, Tensor};

/// Parameters for the SGD optimizer.
#[derive(Debug, Copy, Clone, serde::Serialize, serde::Deserialize)]
pub struct Sgd {
    pub momentum: f64,
    pub dampening: f64,
    pub wd: f64,
    pub nesterov: bool,
}

impl Default for Sgd {
    fn default() -> Self {
        Sgd { momentum: 0., dampening: 0., wd: 0., nesterov: false }
    }
}

/// Creates the configuration for a Stochastic Gradient Descent (SGD) optimizer.
pub fn sgd(momentum: f64, dampening: f64, wd: f64, nesterov: bool) -> Sgd {
    Sgd { momentum, dampening, wd, nesterov }
}

/// Per-parameter SGD state.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct SgdState {
    #[serde(with = "crate::checkpoint::tensor::optional")]
    momentum: Option<Tensor>,
}

impl OptimizerParameterState for SgdState {
    fn copy_state(&self) -> Result<Self> {
        Ok(Self { momentum: copy_tensor(&self.momentum)? })
    }
}

impl OptimizerConfig for Sgd {
    type State = SgdState;

    fn validate(&self) -> Result<()> {
        nonnegative("momentum", self.momentum)?;
        nonnegative("dampening", self.dampening)?;
        nonnegative("weight decay", self.wd)?;
        if self.nesterov && (self.momentum == 0. || self.dampening != 0.) {
            return Err(error("Nesterov requires positive momentum and zero dampening"));
        }
        Ok(())
    }

    fn momentum(&self) -> Option<f64> {
        Some(self.momentum)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<()> {
        self.momentum = momentum;
        Ok(())
    }

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.wd = decay;
        Ok(())
    }

    fn supports_execution(&self, _execution: OptimizerExecution) -> bool {
        true
    }

    fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        batch: &mut [OptimizerParameter<'_, Self::State>],
    ) -> Result<()> {
        update_batches(
            batch,
            execution,
            |entry| self.update(lr, entry.parameter, &entry.gradient, entry.state),
            |mode, batch| match mode {
                OptimizerExecution::Fused => self.update_fused(lr, batch),
                _ => self.update_foreach(lr, batch),
            },
        )
    }

    fn update(
        &self,
        lr: f64,
        param: &mut Tensor,
        grad: &Tensor,
        state: &mut SgdState,
    ) -> Result<()> {
        if self.wd != 0. {
            reject_sparse(grad, "SGD with weight decay")?;
        }
        let mut update = coupled_decay(param, grad, self.wd)?;
        if self.momentum != 0. {
            let buffer = match &mut state.momentum {
                Some(buffer) => {
                    let _ = buffer.f_mul_scalar_(self.momentum)?;
                    let _ = buffer.f_add_tensor_with_alpha_(&update, 1. - self.dampening)?;
                    buffer
                }
                slot @ None => slot.insert(update.f_clone_with_memory_format(None)?),
            };
            update = if self.nesterov {
                update.f_add_tensor_with_alpha(buffer, self.momentum)?
            } else {
                buffer.shallow_clone()
            };
        }
        let _ = param.f_add_tensor_with_alpha_(&update, -lr)?;
        Ok(())
    }
}

impl Sgd {
    fn update_foreach(
        &self,
        lr: f64,
        batch: &mut [&mut OptimizerParameter<'_, SgdState>],
    ) -> Result<()> {
        let (mut params, mut grads) = tensors(batch);
        if self.wd != 0. {
            grads = Tensor::f_internal_foreach_add_list(&grads, &params, self.wd)?;
        }
        if self.momentum == 0. {
            return Tensor::f_internal_foreach_add_list_(&mut params, &grads, -lr);
        }

        let mut buffers = Vec::with_capacity(batch.len());
        let (mut existing, mut existing_grads) = (Vec::new(), Vec::new());
        for (entry, grad) in batch.iter().zip(&grads) {
            buffers.push(match &entry.state.momentum {
                Some(buffer) => {
                    existing.push(buffer.shallow_clone());
                    existing_grads.push(grad.shallow_clone());
                    buffer.shallow_clone()
                }
                None => grad.f_clone_with_memory_format(None)?,
            });
        }
        if !existing.is_empty() {
            Tensor::f_internal_foreach_mul_(&mut existing, self.momentum)?;
            Tensor::f_internal_foreach_add_list_(
                &mut existing,
                &existing_grads,
                1. - self.dampening,
            )?;
        }
        if self.nesterov {
            let direction = Tensor::f_internal_foreach_add_list(&grads, &buffers, self.momentum)?;
            Tensor::f_internal_foreach_add_list_(&mut params, &direction, -lr)?;
        } else {
            Tensor::f_internal_foreach_add_list_(&mut params, &buffers, -lr)?;
        }
        for (entry, buffer) in batch.iter_mut().zip(buffers) {
            entry.state.momentum = Some(buffer);
        }
        Ok(())
    }

    fn update_fused(
        &self,
        lr: f64,
        batch: &mut [&mut OptimizerParameter<'_, SgdState>],
    ) -> Result<()> {
        // ATen takes one first-step flag for the whole call. A parameter that
        // first receives a gradient later still needs its own initial buffer.
        let (first, existing): (Vec<_>, Vec<_>) = batch
            .iter_mut()
            .partition(|entry| self.momentum != 0. && entry.state.momentum.is_none());
        for (entries, is_first_step) in [(first, true), (existing, false)] {
            if entries.is_empty() {
                continue;
            }
            let mut params = Vec::with_capacity(entries.len());
            let mut grads = Vec::with_capacity(entries.len());
            let mut buffers = Vec::new();
            for entry in &entries {
                params.push(entry.parameter.shallow_clone());
                grads.push(entry.gradient.shallow_clone());
                if self.momentum != 0. {
                    buffers.push(match &entry.state.momentum {
                        Some(buffer) => buffer.shallow_clone(),
                        None => entry.parameter.f_empty_like()?,
                    });
                }
            }
            Tensor::f_internal_fused_sgd_(
                &mut params,
                &mut grads,
                &mut buffers,
                self.wd,
                self.momentum,
                lr,
                self.dampening,
                self.nesterov,
                false,
                is_first_step,
                None::<Tensor>,
                None,
            )?;
            for (entry, buffer) in entries.into_iter().zip(buffers) {
                entry.state.momentum = Some(buffer);
            }
        }
        Ok(())
    }
}
