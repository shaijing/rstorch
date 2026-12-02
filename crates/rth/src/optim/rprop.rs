//! PyTorch-style Rprop optimizer.

use crate::{Result, Tensor};

use super::adaptive::{ensure, gradient, nonnegative, Algorithm, ParameterState};

/// Configuration for the Rprop optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Rprop {
    pub etas: (f64, f64),
    pub step_sizes: (f64, f64),
    pub maximize: bool,
}

impl Rprop {
    pub const DEFAULT_LR: f64 = 1e-2;
}

impl Default for Rprop {
    fn default() -> Self {
        Self { etas: (0.5, 1.2), step_sizes: (1e-6, 50.0), maximize: false }
    }
}

impl Algorithm for Rprop {
    const NAME: &'static str = "rprop";

    fn validate(self) -> Result<()> {
        nonnegative(&[("minimum step", self.step_sizes.0), ("maximum step", self.step_sizes.1)])?;
        ensure!(
            self.etas.0 > 0.0 && self.etas.0 < 1.0 && self.etas.1.is_finite() && self.etas.1 > 1.0,
            "invalid Rprop etas"
        );
        ensure!(self.step_sizes.0 <= self.step_sizes.1, "invalid Rprop step sizes");
        Ok(())
    }

    fn init(self, lr: f64, p: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![p.f_zeros_like()?, p.f_full_like(lr)?])
    }

    fn update(self, _lr: f64, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, 0.0)?;
        let sign = g.f_mul(&s.buffers[0])?.f_sign()?;
        let negative = sign.f_lt(0)?;
        let factors = sign
            .f_masked_fill(&sign.f_gt(0)?, self.etas.1)?
            .f_masked_fill(&negative, self.etas.0)?
            .f_masked_fill(&sign.f_eq(0)?, 1.0)?;
        s.buffers[1] =
            s.buffers[1].f_mul(&factors)?.f_clamp(self.step_sizes.0, self.step_sizes.1)?;
        s.buffers[0] = g.f_masked_fill(&negative, 0.0)?;
        Ok(p.f_sub(&s.buffers[0].f_sign()?.f_mul(&s.buffers[1])?)?)
    }
}
