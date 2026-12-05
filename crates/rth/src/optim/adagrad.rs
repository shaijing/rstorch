//! PyTorch-style Adagrad optimizer.

use crate::{Result, Scalar, Tensor};

use super::adaptive::{Algorithm, ParameterState, ensure, gradient, nonnegative, sparse_values};
use super::batch::{tensors, update_batches};
use super::optimizer::error;
use super::tensor_ops::real_view;
use super::{OptimizerConfig, OptimizerExecution, OptimizerParameter};

/// Configuration for the Adagrad optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Adagrad {
    pub lr_decay: f64,
    pub weight_decay: f64,
    pub initial_accumulator_value: f64,
    pub eps: f64,
    pub maximize: bool,
}

impl Adagrad {
    pub const DEFAULT_LR: f64 = 1e-2;
}

impl Default for Adagrad {
    fn default() -> Self {
        Self {
            lr_decay: 0.0,
            weight_decay: 0.0,
            initial_accumulator_value: 0.0,
            eps: 1e-10,
            maximize: false,
        }
    }
}

impl Algorithm for Adagrad {
    const NAME: &'static str = "adagrad";
    const SPARSE_GRAD: bool = true;

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.weight_decay = decay;
        Ok(())
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lr decay", self.lr_decay),
            ("weight decay", self.weight_decay),
            ("initial accumulator", self.initial_accumulator_value),
            ("eps", self.eps),
        ])
    }

    fn init(self, _lr: f64, p: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![p.f_full_like(self.initial_accumulator_value)?])
    }

    fn supports_execution(&self, _: OptimizerExecution) -> bool {
        true
    }

    fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        batch: &mut [OptimizerParameter<'_, ParameterState>],
    ) -> Result<()> {
        update_batches(
            batch,
            execution,
            |entry| {
                OptimizerConfig::update(self, lr, entry.parameter, &entry.gradient, entry.state)
            },
            |mode, batch| self.update_many(lr, mode, batch),
        )
    }

    fn update(self, lr: f64, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        ensure!(
            !g.is_sparse() || self.weight_decay == 0.0,
            "Adagrad weight decay requires dense gradients"
        );
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let lr = lr / (1.0 + (s.step - 1) as f64 * self.lr_decay);
        if g.is_sparse() {
            let mask = g.f_coalesce()?;
            let values = mask.f_values()?;
            s.buffers[0] = s.buffers[0].f_add(&sparse_values(&mask, &values.f_square()?)?)?;
            let denom =
                s.buffers[0].f_sparse_mask(&mask)?.f_values()?.f_sqrt()?.f_add_scalar(self.eps)?;
            let delta = sparse_values(&mask, &values.f_div(&denom)?.f_mul_scalar(-lr)?)?;
            return Ok(p.f_add(&delta)?);
        }
        s.buffers[0] = s.buffers[0].f_add(&g.f_square()?)?;
        let denom = s.buffers[0].f_sqrt()?.f_add_scalar(self.eps)?;
        Ok(p.f_sub(&g.f_div(&denom)?.f_mul_scalar(lr)?)?)
    }
}

impl Adagrad {
    fn update_many(
        &self,
        lr: f64,
        mode: OptimizerExecution,
        batch: &mut [&mut OptimizerParameter<'_, ParameterState>],
    ) -> Result<()> {
        let (params, grads) = tensors(batch);
        let fused = mode == OptimizerExecution::Fused;
        let (mut params, mut grads) = if fused {
            (params, grads)
        } else {
            (
                params.iter().map(real_view).collect::<Result<Vec<_>>>()?,
                grads.iter().map(real_view).collect::<Result<Vec<_>>>()?,
            )
        };
        let mut sums = Vec::with_capacity(batch.len());
        let mut steps = Vec::with_capacity(batch.len());
        for (entry, param) in batch.iter().zip(&params) {
            sums.push(match entry.state.buffers.first() {
                Some(sum) => sum.shallow_clone(),
                None => param.f_full_like(self.initial_accumulator_value)?,
            });
            steps.push(
                entry.state.step.checked_add(1).ok_or_else(|| error("Adagrad step overflow"))?,
            );
        }
        if fused {
            let counters: Vec<_> = steps.iter().map(|&step| step as f32).collect();
            let mut counters =
                Tensor::f_from_slice(&counters)?.f_to_device(params[0].device())?.f_unbind(0)?;
            Tensor::f_internal_fused_adagrad_(
                &mut params,
                &mut grads,
                &mut sums,
                &mut counters,
                lr,
                self.lr_decay,
                self.weight_decay,
                self.eps,
                self.maximize,
                None::<Tensor>,
                None,
            )?;
        } else {
            if self.maximize {
                grads = Tensor::f_internal_foreach_neg(&grads)?;
            }
            if self.weight_decay != 0. {
                grads = Tensor::f_internal_foreach_add_list(&grads, &params, self.weight_decay)?;
            }
            Tensor::f_internal_foreach_addcmul_(&mut sums, &grads, &grads, 1.0)?;
            let mut denom = Tensor::f_internal_foreach_sqrt(&sums)?;
            Tensor::f_internal_foreach_add_(&mut denom, self.eps)?;
            let rates: Vec<_> = steps
                .iter()
                .map(|&step| Scalar::from(-lr / (1.0 + (step - 1) as f64 * self.lr_decay)))
                .collect();
            Tensor::f_internal_foreach_addcdiv_scalarlist_(&mut params, &grads, &denom, &rates)?;
        }
        for ((entry, sum), step) in batch.iter_mut().zip(sums).zip(steps) {
            entry.state.buffers = vec![sum];
            entry.state.step = step;
        }
        Ok(())
    }
}
