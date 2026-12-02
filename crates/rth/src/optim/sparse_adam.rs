//! PyTorch-style SparseAdam optimizer.

use crate::{Result, Tensor};

use super::adaptive::{
    betas, ensure, gradient, nonnegative, sparse_values, zeros, Algorithm, ParameterState,
};

/// Configuration for the SparseAdam optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct SparseAdam {
    pub betas: (f64, f64),
    pub eps: f64,
    pub maximize: bool,
}

impl SparseAdam {
    pub const DEFAULT_LR: f64 = 1e-3;
}

impl Default for SparseAdam {
    fn default() -> Self {
        Self { betas: (0.9, 0.999), eps: 1e-8, maximize: false }
    }
}

impl Algorithm for SparseAdam {
    const NAME: &'static str = "sparse_adam";
    const COMPLEX: bool = false;
    const SPARSE_GRAD: bool = true;
    const DENSE_GRAD: bool = false;

    fn momentum(&self) -> Option<f64> {
        Some(self.betas.0)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<()> {
        self.betas.0 = momentum;
        Ok(())
    }

    fn validate(self) -> Result<()> {
        betas(self.betas)?;
        nonnegative(&[("eps", self.eps)])?;
        ensure!(self.eps > 0.0, "SparseAdam requires positive eps");
        Ok(())
    }

    fn init(self, _lr: f64, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, lr: f64, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let mask = gradient(p, g, self.maximize, 0.0)?.f_coalesce()?;
        let values = mask.f_values()?;
        if values.numel() == 0 {
            return Ok(p.shallow_clone());
        }
        let (a, b) = self.betas;
        let mean = s.buffers[0].f_sparse_mask(&mask)?.f_values()?;
        let variance = s.buffers[1].f_sparse_mask(&mask)?.f_values()?;
        let delta_mean = values.f_sub(&mean)?.f_mul_scalar(1.0 - a)?;
        let delta_variance = values.f_square()?.f_sub(&variance)?.f_mul_scalar(1.0 - b)?;
        s.buffers[0] = s.buffers[0].f_add(&sparse_values(&mask, &delta_mean)?)?;
        s.buffers[1] = s.buffers[1].f_add(&sparse_values(&mask, &delta_variance)?)?;
        let denom = variance.f_add(&delta_variance)?.f_sqrt()?.f_add_scalar(self.eps)?;
        let step = s.step as f64;
        let lr = lr * (1.0 - b.powf(step)).sqrt() / (1.0 - a.powf(step));
        let delta = mean.f_add(&delta_mean)?.f_div(&denom)?.f_mul_scalar(-lr)?;
        Ok(p.f_add(&sparse_values(&mask, &delta)?)?)
    }
}
