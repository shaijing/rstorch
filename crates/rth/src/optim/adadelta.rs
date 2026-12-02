//! PyTorch-style Adadelta optimizer.

use crate::{Result, Tensor};

use super::adaptive::{
    ensure, gradient, moving_square, nonnegative, zeros, Algorithm, ParameterState,
};

/// Configuration for the Adadelta optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Adadelta {
    pub rho: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub maximize: bool,
}

impl Adadelta {
    pub const DEFAULT_LR: f64 = 1.0;
}

impl Default for Adadelta {
    fn default() -> Self {
        Self { rho: 0.9, eps: 1e-6, weight_decay: 0.0, maximize: false }
    }
}

impl Algorithm for Adadelta {
    const NAME: &'static str = "adadelta";

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.weight_decay = decay;
        Ok(())
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[("eps", self.eps), ("weight decay", self.weight_decay)])?;
        ensure!((0.0..=1.0).contains(&self.rho), "rho must be in [0, 1]");
        Ok(())
    }

    fn init(self, _lr: f64, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, lr: f64, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let avg = moving_square(&s.buffers[0], &g, self.rho)?;
        let delta = s.buffers[1]
            .f_add_scalar(self.eps)?
            .f_sqrt()?
            .f_div(&avg.f_add_scalar(self.eps)?.f_sqrt()?)?
            .f_mul(&g)?;
        s.buffers[1] = moving_square(&s.buffers[1], &delta, self.rho)?;
        s.buffers[0] = avg;
        Ok(p.f_sub(&delta.f_mul_scalar(lr)?)?)
    }
}
