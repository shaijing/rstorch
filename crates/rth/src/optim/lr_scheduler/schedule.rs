use super::{error, nonnegative};
use crate::Result;
use std::collections::BTreeMap;
use std::{f64::consts::PI, fmt, sync::Arc};

type RateCallback = dyn Fn(usize, u64) -> f64 + Send + Sync;

/// A custom factor evaluated with the parameter group ID and the step index.
/// The function should return the same factor for the same inputs.
#[derive(Clone)]
pub struct LrFunction(Option<Arc<RateCallback>>);

impl LrFunction {
    pub fn new(function: impl Fn(usize, u64) -> f64 + Send + Sync + 'static) -> Self {
        Self(Some(Arc::new(function)))
    }
}

impl LrFunction {
    fn evaluate(&self, group: usize, step: u64) -> Result<f64> {
        let callback = self
            .0
            .as_ref()
            .ok_or_else(|| error("checkpoint callback needs a configured scheduler"))?;
        Ok(callback(group, step))
    }
}

impl serde::Serialize for LrFunction {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        if self.0.is_none() {
            return Err(serde::ser::Error::custom("learning-rate callback is missing"));
        }
        s.serialize_unit()
    }
}

impl<'de> serde::Deserialize<'de> for LrFunction {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        <() as serde::Deserialize>::deserialize(d)?;
        Ok(Self(None))
    }
}

impl fmt::Debug for LrFunction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LrFunction").finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub enum Annealing {
    #[default]
    Cosine,
    Linear,
}

impl Annealing {
    fn value(self, start: f64, finish: f64, progress: f64) -> f64 {
        match self {
            Self::Cosine => finish + (start - finish) * cosine_weight(progress),
            Self::Linear => interpolate(start, finish, progress),
        }
    }
}

/// Momentum is highest at the start of a cycle and lowest at its LR peak.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct MomentumBounds {
    pub base: f64,
    pub max: f64,
}

impl Default for MomentumBounds {
    fn default() -> Self {
        Self { base: 0.85, max: 0.95 }
    }
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub enum CyclicMode {
    Triangular,
    Triangular2,
    ExponentialRange { gamma: f64 },
}

#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
pub enum Cooldown {
    Cosine,
    Linear,
    #[default]
    OneMinusSqrt,
    OneMinusSquare,
}

/// One-cycle learning-rate settings. The initial rate is `max_lr / div_factor`
/// and the final rate is the initial rate divided by `final_div_factor`.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct OneCycleConfig {
    pub max_lr: f64,
    pub total_steps: u64,
    pub pct_start: f64,
    pub annealing: Annealing,
    pub div_factor: f64,
    pub final_div_factor: f64,
    pub three_phase: bool,
}

impl OneCycleConfig {
    pub fn new(max_lr: f64, total_steps: u64) -> Self {
        Self {
            max_lr,
            total_steps,
            pct_start: 0.3,
            annealing: Annealing::Cosine,
            div_factor: 25.0,
            final_div_factor: 1e4,
            three_phase: false,
        }
    }

    fn rate(&self, step: u64) -> Result<f64> {
        let initial = self.max_lr / self.div_factor;
        self.value(step, [initial, self.max_lr, initial, initial / self.final_div_factor])
    }

    fn value(&self, step: u64, values: [f64; 4]) -> Result<f64> {
        if step > self.total_steps {
            return Err(error("one-cycle schedule exceeded total_steps"));
        }
        let first_end = self.pct_start * self.total_steps as f64 - 1.0;
        let end = (self.total_steps - 1) as f64;
        let step = step as f64;
        let (start_step, end_step, from, to) = if step <= first_end {
            (0.0, first_end, 0, 1)
        } else if !self.three_phase {
            (first_end, end, 1, 3)
        } else if step <= 2.0 * first_end {
            (first_end, 2.0 * first_end, 1, 2)
        } else {
            (2.0 * first_end, end, 2, 3)
        };
        let progress =
            if start_step == end_step { 1. } else { (step - start_step) / (end_step - start_step) };
        Ok(self.annealing.value(values[from], values[to], progress))
    }
}

/// Step-based learning-rate policies. Each step or epoch is indexed from zero.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum Schedule {
    /// Multiply each group's initial rate by a custom factor.
    Lambda(LrFunction),
    /// Multiply each group's current rate by a custom factor after step zero.
    Multiplicative(LrFunction),
    Step {
        step_size: u64,
        gamma: f64,
    },
    /// Repeated milestones apply gamma once per occurrence.
    MultiStep {
        milestones: Vec<u64>,
        gamma: f64,
    },
    Constant {
        factor: f64,
        steps: u64,
    },
    Linear {
        start_factor: f64,
        end_factor: f64,
        steps: u64,
    },
    Exponential {
        gamma: f64,
    },
    Polynomial {
        steps: u64,
        power: f64,
    },
    /// Follows the cosine curve beyond `steps`, as in PyTorch.
    CosineAnnealing {
        steps: u64,
        min_lr: f64,
    },
    CosineWarmRestarts {
        first_cycle_steps: u64,
        cycle_mult: u64,
        min_lr: f64,
    },
    /// Uses the same lower and upper rates for all groups and only updates LR.
    Cyclic {
        base_lr: f64,
        max_lr: f64,
        up_steps: u64,
        down_steps: u64,
        mode: CyclicMode,
    },
    /// Uses the same maximum rate for all groups and only updates LR.
    OneCycle(OneCycleConfig),
    /// Supplies an independent policy for each optimizer parameter group ID.
    PerGroup(BTreeMap<usize, Schedule>),
    /// Couples a Cyclic or OneCycle policy with inverse momentum or beta1.
    CyclingMomentum {
        schedule: Box<Schedule>,
        bounds: MomentumBounds,
    },
    /// Anneals to a fixed rate for stochastic weight averaging.
    Swa {
        lr: f64,
        anneal_epochs: u64,
        annealing: Annealing,
    },

    /// Selects a new policy at each strictly increasing milestone. The new
    /// policy starts at its step zero using the scheduler's original base rates.
    Sequential {
        schedules: Vec<Schedule>,
        milestones: Vec<u64>,
    },
    /// Applies every policy in order within each step, including step zero.
    Chained(Vec<Schedule>),
    WarmupStableDecay {
        warmup_steps: u64,
        stable_steps: u64,
        decay_steps: u64,
        min_lr_ratio: f64,
        cooldown: Cooldown,
    },
}

impl Schedule {
    /// Enables inverse momentum cycling for a Cyclic or OneCycle policy.
    pub fn with_momentum(self, bounds: MomentumBounds) -> Self {
        match self {
            Self::PerGroup(policies) => Self::PerGroup(
                policies
                    .into_iter()
                    .map(|(id, policy)| (id, policy.with_momentum(bounds)))
                    .collect(),
            ),
            schedule => Self::CyclingMomentum { schedule: Box::new(schedule), bounds },
        }
    }

    fn starts_from_current(&self, group: usize) -> bool {
        match self {
            Self::Multiplicative(_) => true,
            Self::PerGroup(policies) => policies[&group].starts_from_current(group),
            _ => false,
        }
    }

    pub(super) fn rebind_callbacks(&mut self, template: Option<&Self>) -> Result<()> {
        let template =
            template.filter(|value| std::mem::discriminant(self) == std::mem::discriminant(*value));
        match self {
            Self::Lambda(callback) | Self::Multiplicative(callback) => {
                let original = match template {
                    Some(Self::Lambda(original) | Self::Multiplicative(original)) => original,
                    _ => return Err(error(
                        "configure a matching scheduler callback before restoring the checkpoint",
                    )),
                };
                if original.0.is_none() {
                    return Err(error("checkpoint requires the original learning-rate callback"));
                }
                *callback = original.clone();
            }
            Self::Sequential { schedules, .. } | Self::Chained(schedules) => {
                let children = match template {
                    Some(Self::Sequential { schedules, .. } | Self::Chained(schedules)) => {
                        Some(schedules)
                    }
                    _ => None,
                };
                for (i, schedule) in schedules.iter_mut().enumerate() {
                    schedule.rebind_callbacks(children.and_then(|children| children.get(i)))?;
                }
            }
            Self::PerGroup(policies) => {
                let children = match template {
                    Some(Self::PerGroup(policies)) => Some(policies),
                    _ => None,
                };
                for (id, policy) in policies {
                    policy.rebind_callbacks(children.and_then(|children| children.get(id)))?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn validate_groups(&self, groups: &[usize]) -> Result<()> {
        match self {
            Self::PerGroup(policies) => {
                if policies.len() != groups.len()
                    || groups.iter().any(|id| !policies.contains_key(id))
                {
                    return Err(error("per-group schedules must cover every optimizer group ID"));
                }
                for (&id, policy) in policies {
                    policy.validate_groups(&[id])?;
                }
            }
            Self::Sequential { schedules, .. } | Self::Chained(schedules) => {
                for policy in schedules {
                    policy.validate_groups(groups)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    pub(super) fn uses_momentum(&self, group: usize) -> bool {
        match self {
            Self::CyclingMomentum { .. } => true,
            Self::PerGroup(policies) => policies[&group].uses_momentum(group),
            Self::Sequential { schedules, .. } | Self::Chained(schedules) => {
                schedules.iter().any(|policy| policy.uses_momentum(group))
            }
            _ => false,
        }
    }

    pub(super) fn momentum(&self, step: u64, group: usize) -> Result<Option<f64>> {
        match self {
            Self::CyclingMomentum { schedule, bounds } => {
                let value = match schedule.as_ref() {
                    Self::OneCycle(config) => {
                        config.value(step, [bounds.max, bounds.base, bounds.max, bounds.max])?
                    }
                    Self::Cyclic { up_steps, down_steps, mode, .. } => interpolate(
                        bounds.max,
                        bounds.base,
                        cyclic_weight(step, *up_steps, *down_steps, *mode),
                    ),
                    _ => unreachable!("validated momentum schedule"),
                };
                nonnegative("scheduled momentum", value)?;
                Ok(Some(value))
            }
            Self::PerGroup(policies) => policies[&group].momentum(step, group),
            Self::Sequential { schedules, milestones } => {
                let index = milestones.partition_point(|&at| at <= step);
                let offset = if index == 0 { 0 } else { milestones[index - 1] };
                schedules[index].momentum(step - offset, group)
            }
            Self::Chained(policies) => policies
                .iter()
                .try_fold(None, |previous, policy| Ok(policy.momentum(step, group)?.or(previous))),
            _ => Ok(None),
        }
    }

    pub(super) fn validate(&self) -> Result<()> {
        match self {
            Self::Step { step_size, gamma } => {
                positive("step_size", *step_size)?;
                nonnegative("gamma", *gamma)?;
            }
            Self::MultiStep { milestones, gamma } => {
                if !milestones.is_sorted() {
                    return Err(error("multistep milestones must be sorted"));
                }
                nonnegative("gamma", *gamma)?;
            }
            Self::Exponential { gamma } => nonnegative("gamma", *gamma)?,
            Self::Constant { factor, steps } => {
                unit_interval("factor", *factor)?;
                positive("steps", *steps)?;
            }
            Self::Linear { start_factor, end_factor, steps } => {
                unit_interval("start_factor", *start_factor)?;
                unit_interval("end_factor", *end_factor)?;
                positive("steps", *steps)?;
            }
            Self::Polynomial { steps, power } => {
                positive("steps", *steps)?;
                nonnegative("power", *power)?;
            }
            Self::CosineAnnealing { steps, min_lr } => {
                positive("steps", *steps)?;
                nonnegative("min_lr", *min_lr)?;
            }
            Self::CosineWarmRestarts { first_cycle_steps, cycle_mult, min_lr } => {
                positive("first_cycle_steps", *first_cycle_steps)?;
                positive("cycle_mult", *cycle_mult)?;
                nonnegative("min_lr", *min_lr)?;
            }
            Self::Cyclic { base_lr, max_lr, up_steps, down_steps, mode } => {
                nonnegative("base_lr", *base_lr)?;
                nonnegative("max_lr", *max_lr)?;
                if base_lr > max_lr {
                    return Err(error("cyclic max_lr must be at least base_lr"));
                }
                positive("up_steps", *up_steps)?;
                positive("down_steps", *down_steps)?;
                if let CyclicMode::ExponentialRange { gamma } = mode {
                    nonnegative("gamma", *gamma)?;
                }
            }
            Self::PerGroup(policies) => {
                for policy in policies.values() {
                    policy.validate()?;
                }
            }
            Self::CyclingMomentum { schedule, bounds } => {
                if !matches!(schedule.as_ref(), Self::Cyclic { .. } | Self::OneCycle(_)) {
                    return Err(error("momentum cycling requires Cyclic or OneCycle"));
                }
                nonnegative("base momentum", bounds.base)?;
                nonnegative("max momentum", bounds.max)?;
                if bounds.base > bounds.max {
                    return Err(error("base momentum must not exceed max momentum"));
                }
                schedule.validate()?;
            }
            Self::Swa { lr, .. } => nonnegative("SWA learning rate", *lr)?,
            Self::OneCycle(config) => {
                positive("total_steps", config.total_steps)?;
                unit_interval("pct_start", config.pct_start)?;
                nonnegative("max_lr", config.max_lr)?;
                for (name, value) in [
                    ("div_factor", config.div_factor),
                    ("final_div_factor", config.final_div_factor),
                ] {
                    if !value.is_finite() || value <= 0.0 {
                        return Err(error(format!("{name} must be finite and positive")));
                    }
                }
            }
            Self::Sequential { schedules, milestones } => {
                if schedules.len() != milestones.len() + 1
                    || milestones.first() == Some(&0)
                    || milestones.windows(2).any(|pair| pair[0] >= pair[1])
                {
                    return Err(error("sequential schedules require one more policy than positive, strictly increasing milestones"));
                }
                for schedule in schedules {
                    schedule.validate()?;
                }
            }
            Self::Chained(schedules) => {
                if schedules.is_empty() {
                    return Err(error("a chain requires at least one schedule"));
                }
                for schedule in schedules {
                    schedule.validate()?;
                }
            }
            Self::WarmupStableDecay { min_lr_ratio, .. } => {
                unit_interval("min_lr_ratio", *min_lr_ratio)?
            }
            Self::Lambda(_) | Self::Multiplicative(_) => {}
        }
        Ok(())
    }

    pub(super) fn rate(
        &self,
        step: u64,
        group: usize,
        base: f64,
        current: f64,
        absolute: bool,
    ) -> Result<f64> {
        let rate = match self {
            Self::Lambda(function) => base * function.evaluate(group, step)?,
            Self::Multiplicative(function) => {
                if absolute && step != 0 {
                    return Err(error("cannot seek a multiplicative schedule"));
                }
                if step == 0 {
                    if absolute {
                        base
                    } else {
                        current
                    }
                } else {
                    current * function.evaluate(group, step)?
                }
            }
            Self::Step { step_size, gamma } => {
                if absolute {
                    base * gamma.powf((step / step_size) as f64)
                } else if step != 0 && step % step_size == 0 {
                    current * gamma
                } else {
                    current
                }
            }
            Self::MultiStep { milestones, gamma } => {
                let end = milestones.partition_point(|&at| at <= step);
                if absolute {
                    base * gamma.powf(end as f64)
                } else {
                    let start = milestones.partition_point(|&at| at < step);
                    current * gamma.powf((end - start) as f64)
                }
            }
            Self::Constant { factor, steps } => {
                if absolute {
                    base * if step < *steps { *factor } else { 1.0 }
                } else if step == 0 {
                    current * factor
                } else if step == *steps {
                    restore_factor(current, base, *factor, 1.0)
                } else {
                    current
                }
            }
            Self::Linear { start_factor, end_factor, steps } => {
                let factor =
                    |at: u64| interpolate(*start_factor, *end_factor, at as f64 / *steps as f64);
                if absolute {
                    base * factor(step.min(*steps))
                } else if step == 0 {
                    current * start_factor
                } else if step <= *steps {
                    restore_factor(current, base, factor(step - 1), factor(step))
                } else {
                    current
                }
            }
            Self::Exponential { gamma } => {
                if absolute {
                    base * gamma.powf(step as f64)
                } else if step == 0 {
                    current
                } else {
                    current * gamma
                }
            }
            Self::Polynomial { steps, power } => {
                let factor =
                    |at: u64| (steps.saturating_sub(at) as f64 / *steps as f64).powf(*power);
                if absolute {
                    base * factor(step)
                } else if step == 0 || step > *steps {
                    current
                } else {
                    let remaining = (steps - step) as f64;
                    current * (remaining / (remaining + 1.0)).powf(*power)
                }
            }
            Self::CosineAnnealing { steps, min_lr } => {
                let period = 2 * *steps as u128;
                let phase = (step as u128 % period) as u64;
                let weight = |at: u64| {
                    let distance = at.abs_diff(*steps) as f64;
                    (PI * 0.5 * (distance / *steps as f64)).sin().powi(2)
                };
                if absolute {
                    interpolate(*min_lr, base, weight(phase))
                } else if step == 0 {
                    current
                } else if (step - 1) as u128 % period == *steps as u128 {
                    current + (base - min_lr) * weight(phase)
                } else {
                    let previous = ((step - 1) as u128 % period) as u64;
                    min_lr + (current - min_lr) * weight(phase) / weight(previous)
                }
            }
            Self::CosineWarmRestarts { first_cycle_steps, cycle_mult, min_lr } => {
                let phase = restart_phase(step, *first_cycle_steps, *cycle_mult);
                interpolate(*min_lr, base, cosine_weight(phase))
            }
            Self::Cyclic { base_lr, max_lr, up_steps, down_steps, mode } => {
                interpolate(*base_lr, *max_lr, cyclic_weight(step, *up_steps, *down_steps, *mode))
            }
            Self::OneCycle(config) => config.rate(step)?,
            Self::PerGroup(policies) => {
                policies[&group].rate(step, group, base, current, absolute)?
            }
            Self::CyclingMomentum { schedule, .. } => {
                schedule.rate(step, group, base, current, absolute)?
            }
            Self::Swa { lr, anneal_epochs, annealing } => {
                if step >= *anneal_epochs {
                    *lr
                } else {
                    let total = *anneal_epochs as f64;
                    let alpha = annealing.value(0., 1., step as f64 / total);
                    let initial = if absolute {
                        base
                    } else {
                        let previous =
                            annealing.value(0., 1., step.saturating_sub(1) as f64 / total);
                        if previous == 1. {
                            *lr
                        } else {
                            (current - previous * lr) / (1. - previous)
                        }
                    };
                    interpolate(initial, *lr, alpha)
                }
            }
            Self::Sequential { schedules, milestones } => {
                let index = milestones.partition_point(|&at| at <= step);
                let offset = if index == 0 { 0 } else { milestones[index - 1] };
                let beginning = offset != 0 && step == offset;
                let schedule = &schedules[index];
                let restart_from_base = beginning && !schedule.starts_from_current(group);
                schedule.rate(
                    step - offset,
                    group,
                    base,
                    if restart_from_base { base } else { current },
                    absolute,
                )?
            }
            Self::Chained(schedules) => {
                if absolute {
                    return Err(error("cannot seek a chained schedule"));
                }
                schedules
                    .iter()
                    .try_fold(current, |lr, schedule| schedule.rate(step, group, base, lr, false))?
            }
            Self::WarmupStableDecay {
                warmup_steps,
                stable_steps,
                decay_steps,
                min_lr_ratio,
                cooldown,
            } => {
                if step < *warmup_steps {
                    base * (step as f64 / *warmup_steps as f64)
                } else {
                    let after_warmup = step - warmup_steps;
                    if after_warmup < *stable_steps {
                        return Ok(base);
                    }
                    let elapsed = after_warmup - stable_steps;
                    let weight = if elapsed >= *decay_steps {
                        0.0
                    } else {
                        let progress = elapsed as f64 / *decay_steps as f64;
                        match cooldown {
                            Cooldown::Cosine => cosine_weight(progress),
                            Cooldown::Linear => 1.0 - progress,
                            Cooldown::OneMinusSqrt => 1.0 - progress.sqrt(),
                            Cooldown::OneMinusSquare => 1.0 - progress * progress,
                        }
                    };
                    base * interpolate(*min_lr_ratio, 1.0, weight)
                }
            }
        };
        nonnegative("scheduled learning rate", rate)?;
        Ok(rate)
    }
}

pub(super) fn unit_interval(name: &str, value: f64) -> Result<()> {
    if (0.0..=1.0).contains(&value) {
        Ok(())
    } else {
        Err(error(format!("{name} must be in [0, 1]")))
    }
}

fn positive(name: &str, value: u64) -> Result<()> {
    if value != 0 {
        Ok(())
    } else {
        Err(error(format!("{name} must be positive")))
    }
}

fn interpolate(start: f64, end: f64, progress: f64) -> f64 {
    start + (end - start) * progress
}

fn cosine_weight(progress: f64) -> f64 {
    0.5 * (1.0 + (PI * progress).cos())
}

fn restore_factor(current: f64, base: f64, previous: f64, next: f64) -> f64 {
    if previous == 0.0 {
        base * next
    } else {
        current * (next / previous)
    }
}

fn restart_phase(step: u64, first_cycle_steps: u64, cycle_mult: u64) -> f64 {
    if cycle_mult == 1 {
        return (step % first_cycle_steps) as f64 / first_cycle_steps as f64;
    }
    let mut remaining = step as u128;
    let mut period = first_cycle_steps as u128;
    while remaining >= period {
        remaining -= period;
        period *= cycle_mult as u128;
    }
    remaining as f64 / period as f64
}

fn cyclic_weight(step: u64, up_steps: u64, down_steps: u64, mode: CyclicMode) -> f64 {
    let period = up_steps as u128 + down_steps as u128;
    let cycle = step as u128 / period;
    let at = step as u128 % period;
    let weight = if at <= up_steps as u128 {
        at as f64 / up_steps as f64
    } else {
        (period - at) as f64 / down_steps as f64
    };
    let scale = match mode {
        CyclicMode::Triangular => 1.0,
        CyclicMode::Triangular2 => 0.5f64.powf(cycle as f64),
        CyclicMode::ExponentialRange { gamma } => gamma.powf(step as f64),
    };
    weight * scale
}
