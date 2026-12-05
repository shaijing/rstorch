//! PyTorch-style Adamax optimizer.

use crate::{Result, Tensor};

use super::adaptive::{Algorithm, ParameterState, betas, gradient, nonnegative, zeros};

/// Configuration for the Adamax optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Adamax {
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub maximize: bool,
}

impl Adamax {
    pub const DEFAULT_LR: f64 = 2e-3;
}

impl Default for Adamax {
    fn default() -> Self {
        Self { betas: (0.9, 0.999), eps: 1e-8, weight_decay: 0.0, maximize: false }
    }
}

impl Algorithm for Adamax {
    const NAME: &'static str = "adamax";

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.weight_decay = decay;
        Ok(())
    }

    fn momentum(&self) -> Option<f64> {
        Some(self.betas.0)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<()> {
        self.betas.0 = momentum;
        Ok(())
    }

    fn validate(self) -> Result<()> {
        betas(self.betas)?;
        nonnegative(&[("eps", self.eps), ("weight decay", self.weight_decay)])
    }

    fn init(self, _lr: f64, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, lr: f64, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let (a, b) = self.betas;
        s.buffers[0] = s.buffers[0].f_lerp(&g, 1.0 - a)?;
        s.buffers[1] =
            s.buffers[1].f_mul_scalar(b)?.f_maximum(&g.f_abs()?.f_add_scalar(self.eps)?)?;
        let lr = lr / (1.0 - a.powf(s.step as f64));
        Ok(p.f_sub(&s.buffers[0].f_div(&s.buffers[1])?.f_mul_scalar(lr)?)?)
    }
}
