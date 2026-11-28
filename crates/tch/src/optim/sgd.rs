use super::optimizer::{error, nonnegative};
use super::tensor_ops::{copy_tensor, coupled_decay, reject_sparse};
use super::{OptimizerConfig, OptimizerParameterState};
use crate::{Result, Tensor};

/// Parameters for the SGD optimizer.
#[derive(Debug, Copy, Clone)]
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
#[derive(Debug, Default)]
pub struct SgdState {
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

    fn set_momentum(&mut self, momentum: f64) -> Result<()> {
        self.momentum = momentum;
        Ok(())
    }

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.wd = decay;
        Ok(())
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
