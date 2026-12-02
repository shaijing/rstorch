use super::adam_update::{AdamState, AdamUpdate};
use super::{OptimizerConfig, OptimizerExecution, OptimizerParameter};
use crate::{Result, Tensor};

/// Parameters for the AdamW optimizer.
#[derive(Debug, Copy, Clone, serde::Serialize, serde::Deserialize)]
pub struct AdamW {
    pub beta1: f64,
    pub beta2: f64,
    pub wd: f64,
    pub eps: f64,
    pub amsgrad: bool,
}

impl Default for AdamW {
    fn default() -> Self {
        AdamW { beta1: 0.9, beta2: 0.999, wd: 0.01, eps: 1e-8, amsgrad: false }
    }
}

/// Creates the configuration for the AdamW optimizer.
pub fn adamw(beta1: f64, beta2: f64, wd: f64) -> AdamW {
    AdamW { beta1, beta2, wd, eps: 1e-8, amsgrad: false }
}

impl AdamW {
    pub fn beta1(mut self, b: f64) -> Self {
        self.beta1 = b;
        self
    }

    pub fn beta2(mut self, b: f64) -> Self {
        self.beta2 = b;
        self
    }

    pub fn wd(mut self, w: f64) -> Self {
        self.wd = w;
        self
    }

    pub fn eps(mut self, e: f64) -> Self {
        self.eps = e;
        self
    }

    pub fn amsgrad(mut self, a: bool) -> Self {
        self.amsgrad = a;
        self
    }
}

impl AdamW {
    fn update_rule(&self) -> AdamUpdate {
        AdamUpdate {
            beta1: self.beta1,
            beta2: self.beta2,
            wd: self.wd,
            eps: self.eps,
            amsgrad: self.amsgrad,
            decoupled_decay: true,
        }
    }
}

impl OptimizerConfig for AdamW {
    type State = AdamState;
    fn validate(&self) -> Result<()> {
        self.update_rule().validate()
    }
    fn momentum(&self) -> Option<f64> {
        Some(self.beta1)
    }

    fn set_momentum(&mut self, momentum: f64) -> Result<()> {
        self.beta1 = momentum;
        Ok(())
    }
    fn set_weight_decay(&mut self, decay: f64) -> Result<()> {
        self.wd = decay;
        Ok(())
    }
    fn supports_execution(&self, _execution: OptimizerExecution) -> bool {
        true
    }

    fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        batch: &mut [OptimizerParameter<'_, Self::State>],
    ) -> Result<()> {
        self.update_rule().update_batch(lr, execution, batch)
    }

    fn update(
        &self,
        lr: f64,
        param: &mut Tensor,
        grad: &Tensor,
        state: &mut AdamState,
    ) -> Result<()> {
        self.update_rule().update(lr, param, grad, state)
    }
}
