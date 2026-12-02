//! PyTorch-style Asgd optimizer.

use crate::{Result, Tensor};

use super::adaptive::{gradient, nonnegative, zeros, Algorithm, ParameterState};

/// Configuration for the Asgd optimizer.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Asgd {
    pub lambd: f64,
    pub alpha: f64,
    pub t0: f64,
    pub weight_decay: f64,
    pub maximize: bool,
}

impl Asgd {
    pub const DEFAULT_LR: f64 = 1e-2;
}

impl Default for Asgd {
    fn default() -> Self {
        Self { lambd: 1e-4, alpha: 0.75, t0: 1e6, weight_decay: 0.0, maximize: false }
    }
}

impl Algorithm for Asgd {
    const NAME: &'static str = "asgd";

    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.weight_decay = decay;
        Ok(())
    }

    fn validate(self) -> Result<()> {
        nonnegative(&[
            ("lambda", self.lambd),
            ("alpha", self.alpha),
            ("t0", self.t0),
            ("weight decay", self.weight_decay),
        ])
    }

    fn init(self, _lr: f64, p: &Tensor) -> Result<Vec<Tensor>> {
        zeros(p, 1)
    }

    fn update(self, lr: f64, p: &Tensor, g: &Tensor, s: &mut ParameterState) -> Result<Tensor> {
        let g = gradient(p, g, self.maximize, self.weight_decay)?;
        let [eta, mu] = if s.step == 1 { [lr as f32 as f64, 1.0] } else { s.scalars };
        let updated = p.f_mul_scalar(1.0 - self.lambd * eta)?.f_sub(&g.f_mul_scalar(eta)?)?;
        s.buffers[0] =
            if mu == 1.0 { updated.shallow_clone() } else { s.buffers[0].f_lerp(&updated, mu)? };
        let step = s.step as f64;
        let eta = lr / (1.0 + self.lambd * lr * step).powf(self.alpha);
        let mu = (step - self.t0).max(1.0).recip();
        s.scalars = [eta as f32 as f64, mu as f32 as f64];
        Ok(updated)
    }
}

impl super::Optimizer<Asgd> {
    /// Copies the average for each parameter in group order, if it has been updated.
    pub fn averaged_parameters(&mut self) -> Result<Vec<Option<Tensor>>> {
        self.parameter_states()?
            .map(|(param, state)| {
                state
                    .buffers
                    .first()
                    .map(|average| {
                        let average = average.f_clone_with_memory_format(None)?;
                        if param.f_is_complex()? {
                            average.f_view_as_complex()
                        } else {
                            Ok(average)
                        }
                    })
                    .transpose()
            })
            .collect()
    }
}
