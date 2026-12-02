//! PyTorch-style NAdam optimizer.

use crate::{Result, Tensor};

use super::adaptive::{betas, decay, moving_square, nonnegative, zeros, Algorithm, ParameterState};

/// Configuration for the NAdam optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct NAdam {
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum_decay: f64,
    pub decoupled_weight_decay: bool,
    pub maximize: bool,
}

impl NAdam {
    pub const DEFAULT_LR: f64 = 2e-3;
}

impl Default for NAdam {
    fn default() -> Self {
        Self {
            betas: (0.9, 0.999),
            eps: 1e-8,
            weight_decay: 0.0,
            momentum_decay: 4e-3,
            decoupled_weight_decay: false,
            maximize: false,
        }
    }
}

impl Algorithm for NAdam {
    const NAME: &'static str = "nadam";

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
        nonnegative(&[
            ("eps", self.eps),
            ("weight decay", self.weight_decay),
            ("momentum decay", self.momentum_decay),
        ])
    }

    fn init(self, _lr: f64, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 2)
    }

    fn update(self, lr: f64, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let (p, g) =
            decay(p, g, self.maximize, lr, self.weight_decay, self.decoupled_weight_decay)?;
        let (a, b) = self.betas;
        let step = s.step as f64;
        let mu = |step| a * (1.0 - 0.5 * 0.96_f64.powf(step * self.momentum_decay));
        let (mu, next) = (mu(step), mu(step + 1.0));
        let product = if s.step == 1 { 1.0 } else { s.scalars[0] };
        let product = (product as f32 * mu as f32) as f64;
        s.scalars[0] = product;
        s.buffers[0] = s.buffers[0].f_lerp(&g, 1.0 - a)?;
        s.buffers[1] = moving_square(&s.buffers[1], &g, b)?;
        let denom =
            s.buffers[1].f_div_scalar(1.0 - b.powf(step))?.f_sqrt()?.f_add_scalar(self.eps)?;
        let grad_factor = lr * (1.0 - mu) / (1.0 - product);
        let moment_factor = lr * next / (1.0 - product * next);
        Ok(p.f_sub(&g.f_div(&denom)?.f_mul_scalar(grad_factor)?)?
            .f_sub(&s.buffers[0].f_div(&denom)?.f_mul_scalar(moment_factor)?)?)
    }
}
