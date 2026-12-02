//! Muon optimizer for matrix parameters.

use super::adaptive::{ensure, Algorithm, ParameterState};
use super::optimizer::nonnegative;
use crate::{Kind, Result, Tensor};

/// Shape-dependent learning rate scaling for Muon.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MuonLrAdjustment {
    #[default]
    Original,
    MatchRmsAdamW,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Muon {
    pub weight_decay: f64,
    pub momentum: f64,
    pub nesterov: bool,
    pub ns_coefficients: (f64, f64, f64),
    pub ns_steps: usize,
    pub eps: f64,
    pub lr_adjustment: MuonLrAdjustment,
}

impl Muon {
    pub const DEFAULT_LR: f64 = 1e-3;
}

impl Default for Muon {
    fn default() -> Self {
        Self {
            weight_decay: 0.1,
            momentum: 0.95,
            nesterov: true,
            ns_coefficients: (3.4445, -4.775, 2.0315),
            ns_steps: 5,
            eps: 1e-7,
            lr_adjustment: MuonLrAdjustment::Original,
        }
    }
}

impl Algorithm for Muon {
    const NAME: &'static str = "Muon";
    const COMPLEX: bool = false;

    fn validate(self) -> Result<()> {
        nonnegative("Muon momentum", self.momentum)?;
        nonnegative("Muon weight decay", self.weight_decay)?;
        nonnegative("Muon epsilon", self.eps)?;
        let (a, b, c) = self.ns_coefficients;
        ensure!([a, b, c].into_iter().all(f64::is_finite), "Muon coefficients must be finite");
        ensure!(self.ns_steps < 100, "Muon needs fewer than 100 Newton–Schulz iterations");
        Ok(())
    }

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.weight_decay = decay;
        Ok(())
    }

    fn init(self, _lr: f64, param: &Tensor) -> Result<Vec<Tensor>> {
        ensure!(param.dim() == 2 && param.numel() > 0, "Muon requires a nonempty matrix");
        Ok(vec![param.f_zeros_like()?])
    }

    fn update(
        self,
        lr: f64,
        param: &Tensor,
        grad: &Tensor,
        state: &mut ParameterState,
    ) -> Result<Tensor> {
        let buffer = state.buffers[0].f_lerp(grad, 1. - self.momentum)?;
        let update = if self.nesterov {
            grad.f_lerp(&buffer, self.momentum)?
        } else {
            buffer.shallow_clone()
        };
        let (rows, columns) = param.size2()?;
        let transposed = rows > columns;
        let update = update.f_to_kind(Kind::BFloat16)?;
        let mut update = if transposed { update.f_transpose(0, 1)? } else { update };
        let norm = update.f_norm()?.f_clamp_min(self.eps)?;
        // The converted tensor may alias a BF16 momentum buffer.
        update = update.f_div(&norm)?;
        let (a, b, c) = self.ns_coefficients;
        for _ in 0..self.ns_steps {
            let gram = update.f_mm(&update.f_transpose(0, 1)?)?;
            let correction = gram.f_addmm_with_params(&gram, &gram, b, c)?;
            update = update.f_addmm_with_params(&correction, &update, a, 1.)?;
        }
        if transposed {
            update = update.f_transpose(0, 1)?;
        }
        let scale = match self.lr_adjustment {
            MuonLrAdjustment::Original => (rows as f64 / columns as f64).max(1.).sqrt(),
            MuonLrAdjustment::MatchRmsAdamW => 0.2 * (rows.max(columns) as f64).sqrt(),
        };
        state.buffers[0] = buffer;
        param
            .f_mul_scalar(1. - lr * self.weight_decay)?
            .f_add_tensor_with_alpha(&update, -lr * scale)
    }
}
