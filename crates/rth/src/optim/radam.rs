//! PyTorch-style RAdam optimizer.

use crate::{Result, Tensor};

use super::adaptive::{Algorithm, ParameterState, betas, decay, moving_square, nonnegative, zeros};

/// Configuration for the RAdam optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct RAdam {
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub decoupled_weight_decay: bool,
    pub maximize: bool,
}

impl RAdam {
    pub const DEFAULT_LR: f64 = 1e-3;
}

impl Default for RAdam {
    fn default() -> Self {
        Self {
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            decoupled_weight_decay: false,
            maximize: false,
        }
    }
}

impl Algorithm for RAdam {
    const NAME: &'static str = "radam";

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
        let (p, g) =
            decay(p, g, self.maximize, lr, self.weight_decay, self.decoupled_weight_decay)?;
        let (a, b) = self.betas;
        let step = s.step as f64;
        s.buffers[0] = s.buffers[0].f_lerp(&g, 1.0 - a)?;
        s.buffers[1] = moving_square(&s.buffers[1], &g, b)?;
        let mut update = s.buffers[0].f_div_scalar(1.0 - a.powf(step))?.f_mul_scalar(lr)?;
        let power = b.powf(step);
        let correction = 1.0 - power;
        let limit = 2.0 / (1.0 - b) - 1.0;
        let rho = limit - 2.0 * step * power / correction;
        if rho > 5.0 {
            let rect =
                ((rho - 4.0) * (rho - 2.0) * limit / ((limit - 4.0) * (limit - 2.0) * rho)).sqrt();
            let denom = s.buffers[1].f_sqrt()?.f_add_scalar(self.eps)?;
            update = update.f_div(&denom)?.f_mul_scalar(correction.sqrt() * rect)?;
        }
        Ok(p.f_sub(&update)?)
    }
}
