use super::batch::{tensors, update_batches};
use super::optimizer::nonnegative;
use super::tensor_ops::{copy_tensor, coupled_decay, real_view, reject_sparse, zeros_state};
use super::{OptimizerConfig, OptimizerExecution, OptimizerParameter, OptimizerParameterState};
use crate::{Result, Tensor};

/// Parameters for the RmsProp optimizer.
#[derive(Debug, Copy, Clone, serde::Serialize, serde::Deserialize)]
pub struct RmsProp {
    pub alpha: f64,
    pub eps: f64,
    pub wd: f64,
    pub momentum: f64,
    pub centered: bool,
}

impl Default for RmsProp {
    fn default() -> Self {
        RmsProp { alpha: 0.99, eps: 1e-8, wd: 0., momentum: 0., centered: false }
    }
}

/// Creates the configuration for the RmsProp optimizer.
pub fn rms_prop(alpha: f64, eps: f64, wd: f64, momentum: f64, centered: bool) -> RmsProp {
    RmsProp { alpha, eps, wd, momentum, centered }
}

/// Per-parameter RMSprop state.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct RmsPropState {
    #[serde(with = "crate::checkpoint::tensor::optional")]
    square_average: Option<Tensor>,
    #[serde(with = "crate::checkpoint::tensor::optional")]
    grad_average: Option<Tensor>,
    #[serde(with = "crate::checkpoint::tensor::optional")]
    momentum: Option<Tensor>,
}

impl OptimizerParameterState for RmsPropState {
    fn copy_state(&self) -> Result<Self> {
        Ok(Self {
            square_average: copy_tensor(&self.square_average)?,
            grad_average: copy_tensor(&self.grad_average)?,
            momentum: copy_tensor(&self.momentum)?,
        })
    }
}

impl OptimizerConfig for RmsProp {
    type State = RmsPropState;

    fn validate(&self) -> Result<()> {
        nonnegative("alpha", self.alpha)?;
        nonnegative("momentum", self.momentum)?;
        nonnegative("epsilon", self.eps)?;
        nonnegative("weight decay", self.wd)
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

    fn supports_execution(&self, execution: OptimizerExecution) -> bool {
        execution != OptimizerExecution::Fused
    }

    fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        batch: &mut [OptimizerParameter<'_, Self::State>],
    ) -> Result<()> {
        if !self.supports_execution(execution) {
            return Err(super::optimizer::error("RMSprop has no fused ATen update"));
        }
        update_batches(
            batch,
            execution,
            |entry| self.update(lr, entry.parameter, &entry.gradient, entry.state),
            |_, batch| self.update_foreach(lr, batch),
        )
    }

    fn update(
        &self,
        lr: f64,
        param: &mut Tensor,
        grad: &Tensor,
        state: &mut RmsPropState,
    ) -> Result<()> {
        reject_sparse(grad, "RMSprop")?;
        let grad = real_view(&coupled_decay(param, grad, self.wd)?)?;
        let mut param = real_view(param)?;
        let square = zeros_state(&mut state.square_average, &param)?;
        let _ = square.f_mul_scalar_(self.alpha)?;
        let _ = square.f_addcmul_with_value_(&grad, &grad, 1. - self.alpha)?;
        let average = if self.centered {
            let mean = zeros_state(&mut state.grad_average, &param)?;
            let _ = mean.f_lerp_(&grad, 1. - self.alpha)?;
            square.f_addcmul_with_value(mean, mean, -1.)?
        } else {
            square.shallow_clone()
        };
        let denom = average.f_sqrt()?.f_add_scalar(self.eps)?;
        if self.momentum > 0. {
            let buffer = zeros_state(&mut state.momentum, &param)?;
            let _ = buffer.f_mul_scalar_(self.momentum)?;
            let _ = buffer.f_addcdiv_with_value_(&grad, &denom, 1.)?;
            let _ = param.f_add_tensor_with_alpha_(buffer, -lr)?;
        } else {
            let _ = param.f_addcdiv_with_value_(&grad, &denom, -lr)?;
        }
        Ok(())
    }
}

impl RmsProp {
    fn update_foreach(
        &self,
        lr: f64,
        batch: &mut [&mut OptimizerParameter<'_, RmsPropState>],
    ) -> Result<()> {
        let (params, mut grads) = tensors(batch);
        if self.wd != 0. {
            grads = Tensor::f_internal_foreach_add_list(&grads, &params, self.wd)?;
        }
        let mut params = params.iter().map(real_view).collect::<Result<Vec<_>>>()?;
        let grads = grads.iter().map(real_view).collect::<Result<Vec<_>>>()?;
        let mut squares = Vec::with_capacity(batch.len());
        let mut means = Vec::new();
        let mut buffers = Vec::new();
        for (entry, param) in batch.iter_mut().zip(&params) {
            squares.push(zeros_state(&mut entry.state.square_average, param)?.shallow_clone());
            if self.centered {
                means.push(zeros_state(&mut entry.state.grad_average, param)?.shallow_clone());
            }
            if self.momentum > 0. {
                buffers.push(zeros_state(&mut entry.state.momentum, param)?.shallow_clone());
            }
        }

        Tensor::f_internal_foreach_mul_(&mut squares, self.alpha)?;
        Tensor::f_internal_foreach_addcmul_(&mut squares, &grads, &grads, 1. - self.alpha)?;
        let mut denom = if self.centered {
            Tensor::f_internal_foreach_lerp_scalar_(&mut means, &grads, 1. - self.alpha)?;
            let mut average = Tensor::f_internal_foreach_addcmul(&squares, &means, &means, -1.)?;
            Tensor::f_internal_foreach_sqrt_(&mut average)?;
            average
        } else {
            Tensor::f_internal_foreach_sqrt(&squares)?
        };
        Tensor::f_internal_foreach_add_(&mut denom, self.eps)?;
        if self.momentum > 0. {
            Tensor::f_internal_foreach_mul_(&mut buffers, self.momentum)?;
            Tensor::f_internal_foreach_addcdiv_(&mut buffers, &grads, &denom, 1.)?;
            Tensor::f_internal_foreach_add_list_(&mut params, &buffers, -lr)
        } else {
            Tensor::f_internal_foreach_addcdiv_(&mut params, &grads, &denom, -lr)
        }
    }
}
