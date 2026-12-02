use super::optimizer::{error, nonnegative as validate_nonnegative};
use super::tensor_ops::{coupled_decay, real_view};
use super::{OptimizerConfig, OptimizerExecution, OptimizerParameter, OptimizerParameterState};
use crate::{Result, Tensor};

macro_rules! ensure {
    ($condition:expr, $($message:tt)+) => {
        if !$condition {
            return Err(super::optimizer::error(format!($($message)+)));
        }
    };
}
pub(super) use ensure;

/// The per-parameter step counter and buffers used by adaptive optimizers.
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct AdaptiveState {
    pub(super) step: u64,
    #[serde(with = "crate::checkpoint::tensor::float_pair")]
    pub(super) scalars: [f64; 2],
    #[serde(with = "crate::checkpoint::tensor::list")]
    pub(super) buffers: Vec<Tensor>,
}

pub(super) type ParameterState = AdaptiveState;

impl OptimizerParameterState for AdaptiveState {
    fn copy_state(&self) -> Result<Self> {
        let buffers = self
            .buffers
            .iter()
            .map(|tensor| tensor.f_clone_with_memory_format(None))
            .collect::<Result<_>>()?;
        Ok(Self { step: self.step, scalars: self.scalars, buffers })
    }
}

pub(super) trait Algorithm: Copy {
    const NAME: &'static str;
    const COMPLEX: bool = true;
    const SPARSE_GRAD: bool = false;
    const DENSE_GRAD: bool = true;

    fn validate(self) -> Result<()>;
    fn init(self, lr: f64, p: &Tensor) -> Result<Vec<Tensor>>;
    fn update(self, lr: f64, p: &Tensor, g: &Tensor, state: &mut AdaptiveState) -> Result<Tensor>;

    fn supports_execution(&self, execution: OptimizerExecution) -> bool {
        matches!(execution, OptimizerExecution::Auto | OptimizerExecution::Eager)
    }

    fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        entries: &mut [OptimizerParameter<'_, AdaptiveState>],
    ) -> Result<()> {
        ensure!(
            Algorithm::supports_execution(self, execution),
            "unsupported optimizer execution mode"
        );
        for entry in entries {
            OptimizerConfig::update(self, lr, entry.parameter, &entry.gradient, entry.state)?;
        }
        Ok(())
    }

    fn momentum(&self) -> Option<f64> {
        None
    }

    fn set_momentum(&mut self, _momentum: f64) -> Result<()> {
        Err(error("this optimizer has no momentum setting"))
    }

    fn set_weight_decay(&mut self, _decay: f64) -> Result<()> {
        Err(error("this optimizer has no weight decay setting"))
    }
}

impl<A: Algorithm> OptimizerConfig for A {
    type State = AdaptiveState;

    fn validate(&self) -> Result<()> {
        Algorithm::validate(*self)
    }

    fn momentum(&self) -> Option<f64> {
        Algorithm::momentum(self)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<()> {
        Algorithm::set_momentum(self, momentum)
    }

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        Algorithm::set_weight_decay(self, decay)
    }

    fn supports_execution(&self, execution: OptimizerExecution) -> bool {
        Algorithm::supports_execution(self, execution)
    }

    fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        entries: &mut [OptimizerParameter<'_, AdaptiveState>],
    ) -> Result<()> {
        Algorithm::update_batch(self, lr, execution, entries)
    }

    fn update(
        &self,
        lr: f64,
        param: &mut Tensor,
        grad: &Tensor,
        state: &mut AdaptiveState,
    ) -> Result<()> {
        ensure!(!param.is_sparse(), "{} requires dense parameters", A::NAME);
        ensure!(
            A::COMPLEX || !param.f_is_complex()?,
            "{} does not support complex parameters",
            A::NAME
        );
        ensure!(
            if grad.is_sparse() { A::SPARSE_GRAD } else { A::DENSE_GRAD },
            "{} does not support this gradient layout",
            A::NAME
        );
        let mut param = real_view(param)?;
        let grad = real_view(grad)?;
        let mut next = AdaptiveState {
            step: state.step.checked_add(1).ok_or_else(|| error("optimizer step overflow"))?,
            scalars: state.scalars,
            buffers: if state.step == 0 {
                self.init(lr, &param)?
            } else {
                state.buffers.iter().map(Tensor::shallow_clone).collect()
            },
        };
        let updated = Algorithm::update(*self, lr, &param, &grad, &mut next)?;
        param.f_copy_(&updated)?;
        *state = next;
        Ok(())
    }
}

pub(super) fn nonnegative(options: &[(&str, f64)]) -> Result<()> {
    for &(name, value) in options {
        validate_nonnegative(name, value)?;
    }
    Ok(())
}

pub(super) fn betas((a, b): (f64, f64)) -> Result<()> {
    ensure!((0.0..1.0).contains(&a) && (0.0..1.0).contains(&b), "betas must be in [0, 1)");
    Ok(())
}

pub(super) fn zeros(p: &Tensor, count: usize) -> Result<Vec<Tensor>> {
    (0..count).map(|_| p.f_zeros_like()).collect()
}

pub(super) fn gradient(p: &Tensor, g: &Tensor, maximize: bool, decay: f64) -> Result<Tensor> {
    let g = if maximize { g.f_neg()? } else { g.shallow_clone() };
    coupled_decay(p, &g, decay)
}

pub(super) fn moving_square(previous: &Tensor, g: &Tensor, decay: f64) -> Result<Tensor> {
    previous.f_mul_scalar(decay)?.f_addcmul_with_value(g, g, 1.0 - decay)
}

pub(super) fn sparse_values(mask: &Tensor, values: &Tensor) -> Result<Tensor> {
    Tensor::f_sparse_coo_tensor_indices_size(
        &mask.f_indices()?,
        values,
        mask.size().as_slice(),
        (values.f_kind()?, values.device()),
        true,
    )
}

pub(super) fn decay(
    p: &Tensor,
    g: &Tensor,
    maximize: bool,
    lr: f64,
    weight_decay: f64,
    decoupled: bool,
) -> Result<(Tensor, Tensor)> {
    if decoupled {
        Ok((p.f_mul_scalar(1.0 - lr * weight_decay)?, gradient(p, g, maximize, 0.0)?))
    } else {
        Ok((p.shallow_clone(), gradient(p, g, maximize, weight_decay)?))
    }
}
