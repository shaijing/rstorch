use super::{error, nonnegative, read_lrs, write_lrs, ParameterGroups};
use crate::Result;

#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub enum PlateauMode {
    #[default]
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum PlateauThreshold {
    Relative(f64),
    Absolute(f64),
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct PlateauConfig {
    pub mode: PlateauMode,
    pub factor: f64,
    pub patience: u64,
    pub threshold: PlateauThreshold,
    pub cooldown: u64,
    pub eps: f64,
}

impl Default for PlateauConfig {
    fn default() -> Self {
        Self {
            mode: PlateauMode::Min,
            factor: 0.1,
            patience: 10,
            threshold: PlateauThreshold::Relative(1e-4),
            cooldown: 0,
            eps: 1e-8,
        }
    }
}

/// Reduces the current rates when a validation metric stops improving.
/// Cloning captures the metric history and the last applied rates.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ReduceLrOnPlateau {
    config: PlateauConfig,
    groups: Vec<usize>,
    min_lrs: Vec<f64>,
    last_lrs: Vec<f64>,
    #[serde(with = "crate::checkpoint::tensor::float")]
    best: f64,
    bad_epochs: u64,
    cooldown_remaining: u64,
}

impl ReduceLrOnPlateau {
    /// Uses one minimum rate for all parameter groups.
    pub fn new(
        optimizer: &(impl ParameterGroups + ?Sized),
        config: PlateauConfig,
        min_lr: f64,
    ) -> Result<Self> {
        let groups = optimizer.group_ids()?;
        let min_lrs = vec![min_lr; groups.len()];
        Self::build(optimizer, config, groups, min_lrs)
    }

    /// Supplies one minimum rate per group in [ParameterGroups::group_ids] order.
    pub fn with_group_min_lrs(
        optimizer: &(impl ParameterGroups + ?Sized),
        config: PlateauConfig,
        min_lrs: impl Into<Vec<f64>>,
    ) -> Result<Self> {
        Self::build(optimizer, config, optimizer.group_ids()?, min_lrs.into())
    }

    fn build(
        optimizer: &(impl ParameterGroups + ?Sized),
        config: PlateauConfig,
        groups: Vec<usize>,
        min_lrs: Vec<f64>,
    ) -> Result<Self> {
        if groups.is_empty() || groups.len() != min_lrs.len() {
            return Err(error("provide one minimum learning rate per parameter group"));
        }
        validate_config(config, &min_lrs)?;
        let best = match config.mode {
            PlateauMode::Min => f64::INFINITY,
            PlateauMode::Max => f64::NEG_INFINITY,
        };
        let last_lrs = read_lrs(optimizer, &groups)?;
        Ok(Self { config, groups, min_lrs, last_lrs, best, bad_epochs: 0, cooldown_remaining: 0 })
    }

    /// Rates in the group order captured at construction.
    pub fn last_lrs(&self) -> &[f64] {
        &self.last_lrs
    }

    /// Processes one validation metric. A NaN counts as a non-improvement.
    pub fn step(
        &mut self,
        optimizer: &mut (impl ParameterGroups + ?Sized),
        metric: f64,
    ) -> Result<&[f64]> {
        let current = read_lrs(optimizer, &self.groups)?;
        let improved = self.is_better(metric);
        let mut cooldown = self.cooldown_remaining.saturating_sub(1);
        let mut bad_epochs = 0;
        let rates = if improved || self.cooldown_remaining > 0 {
            current
        } else if self.bad_epochs < self.config.patience {
            bad_epochs = self.bad_epochs + 1;
            current
        } else {
            let rates: Vec<_> = current
                .iter()
                .zip(&self.min_lrs)
                .map(|(&lr, &min_lr)| {
                    let reduced = (lr * self.config.factor).max(min_lr);
                    if lr - reduced > self.config.eps {
                        reduced
                    } else {
                        lr
                    }
                })
                .collect();
            write_lrs(optimizer, &self.groups, &current, &rates)?;
            cooldown = self.config.cooldown;
            rates
        };
        if improved {
            self.best = metric;
        }
        self.cooldown_remaining = cooldown;
        self.bad_epochs = bad_epochs;
        self.last_lrs = rates;
        Ok(self.last_lrs())
    }

    /// Restores the rates recorded by this scheduler, for example on resume.
    pub fn apply(&self, optimizer: &mut (impl ParameterGroups + ?Sized)) -> Result<()> {
        let current = read_lrs(optimizer, &self.groups)?;
        write_lrs(optimizer, &self.groups, &current, &self.last_lrs)
    }

    fn is_better(&self, metric: f64) -> bool {
        match (self.config.mode, self.config.threshold) {
            (PlateauMode::Min, PlateauThreshold::Relative(t)) => metric < self.best * (1.0 - t),
            (PlateauMode::Max, PlateauThreshold::Relative(t)) => metric > self.best * (1.0 + t),
            (PlateauMode::Min, PlateauThreshold::Absolute(t)) => metric < self.best - t,
            (PlateauMode::Max, PlateauThreshold::Absolute(t)) => metric > self.best + t,
        }
    }
}

impl crate::checkpoint::CheckpointScheduler for ReduceLrOnPlateau {
    fn prepare_restore(&self, saved: Self, groups: &[usize]) -> Result<Self> {
        super::check_group_ids(&saved.groups, groups)?;
        if saved.last_lrs.len() != groups.len()
            || saved.min_lrs.len() != groups.len()
            || saved.best.is_nan()
            || saved.bad_epochs > saved.config.patience
            || saved.cooldown_remaining > saved.config.cooldown
        {
            return Err(error("invalid plateau scheduler checkpoint state"));
        }
        validate_config(saved.config, &saved.min_lrs)?;
        for &rate in &saved.last_lrs {
            nonnegative("saved learning rate", rate)?;
        }
        Ok(saved)
    }
}

fn validate_config(config: PlateauConfig, min_lrs: &[f64]) -> Result<()> {
    if !(0.0..1.0).contains(&config.factor) {
        return Err(error("plateau factor must be in [0, 1)"));
    }
    nonnegative("plateau epsilon", config.eps)?;
    let (PlateauThreshold::Relative(threshold) | PlateauThreshold::Absolute(threshold)) =
        config.threshold;
    nonnegative("plateau threshold", threshold)?;
    for &min_lr in min_lrs {
        nonnegative("minimum learning rate", min_lr)?;
    }
    Ok(())
}
