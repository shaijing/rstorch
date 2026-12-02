//! Learning-rate schedules for [super::Optimizer] and other [ParameterGroups] implementations.
//!
//! Construction applies step zero. Call [LrScheduler::step] after an optimizer
//! update, once per batch or epoch according to the schedule. Call
//! [ReduceLrOnPlateau::step] with a metric after validation.
//! Create a new scheduler when adding or removing parameter groups. Schedule
//! states use group IDs, so the IDs may be sparse.
//!
//! ```
//! use rth::{nn::VarStore, optim::{OptimizerConfig, Sgd}};
//! use rth::optim::lr_scheduler::{LrScheduler, Schedule};
//!
//! # fn main() -> rth::Result<()> {
//! let store = VarStore::new(rth::Device::Cpu);
//! let _weight = store.root().zeros("weight", &[1]);
//! let mut optimizer = Sgd::default().build(&store, 0.1)?;
//! let mut scheduler = LrScheduler::new(&mut optimizer, Schedule::Step {
//!     step_size: 10, gamma: 0.1,
//! })?;
//! optimizer.step();
//! scheduler.step(&mut optimizer)?;
//! # Ok(())
//! # }
//! ```

mod plateau;
mod schedule;

use super::{
    optimizer::{error, nonnegative},
    ParameterGroups,
};
use crate::Result;

pub use plateau::{PlateauConfig, PlateauMode, PlateauThreshold, ReduceLrOnPlateau};
pub use schedule::{
    Annealing, Cooldown, CyclicMode, LrFunction, MomentumBounds, OneCycleConfig, Schedule,
};

/// Current progress and base rates for a schedule. Cloning captures an in-memory
/// checkpoint. On resume, restore the optimizer and call [Self::apply].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LrScheduler {
    schedule: Schedule,
    groups: Vec<usize>,
    base_lrs: Vec<f64>,
    last_lrs: Vec<f64>,
    last_momenta: Vec<Option<f64>>,
    step_index: u64,
}

impl LrScheduler {
    pub fn new(
        optimizer: &mut (impl ParameterGroups + ?Sized),
        schedule: Schedule,
    ) -> Result<Self> {
        schedule.validate()?;
        let groups = optimizer.group_ids()?;
        if groups.is_empty() {
            return Err(error("a scheduler requires at least one parameter group"));
        }
        let base_lrs = read_lrs(optimizer, &groups)?;
        schedule.validate_groups(&groups)?;
        let last_momenta = groups
            .iter()
            .map(|&group| {
                if schedule.uses_momentum(group) {
                    read_momentum(optimizer, group).map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut scheduler = Self {
            schedule,
            groups,
            last_lrs: base_lrs.clone(),
            base_lrs,
            last_momenta,
            step_index: 0,
        };
        scheduler.update(optimizer, 0, false)?;
        Ok(scheduler)
    }

    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    /// Rates in the group order returned by [ParameterGroups::group_ids] at construction.
    pub fn last_lrs(&self) -> &[f64] {
        &self.last_lrs
    }

    /// Momentum or beta1 in group order. Unscheduled groups have no entry.
    pub fn last_momenta(&self) -> &[Option<f64>] {
        &self.last_momenta
    }

    pub fn step(&mut self, optimizer: &mut (impl ParameterGroups + ?Sized)) -> Result<&[f64]> {
        let step =
            self.step_index.checked_add(1).ok_or_else(|| error("scheduler step overflow"))?;
        self.update(optimizer, step, false)
    }

    /// Jump to a step using the schedule's closed form. Chained and
    /// multiplicative schedules depend on previous updates and require [Self::step].
    pub fn set_step(
        &mut self,
        optimizer: &mut (impl ParameterGroups + ?Sized),
        step: u64,
    ) -> Result<&[f64]> {
        self.update(optimizer, step, true)
    }

    pub fn apply(&self, optimizer: &mut (impl ParameterGroups + ?Sized)) -> Result<()> {
        let current = read_lrs(optimizer, &self.groups)?;
        let momenta = self.read_momenta(optimizer)?;
        write_schedule(
            optimizer,
            &self.groups,
            &current,
            &self.last_lrs,
            &momenta,
            &self.last_momenta,
        )
    }

    fn update(
        &mut self,
        optimizer: &mut (impl ParameterGroups + ?Sized),
        step: u64,
        absolute: bool,
    ) -> Result<&[f64]> {
        let current = read_lrs(optimizer, &self.groups)?;
        let rates = self
            .groups
            .iter()
            .zip(&self.base_lrs)
            .zip(&current)
            .map(|((&group, &base), &lr)| self.schedule.rate(step, group, base, lr, absolute))
            .collect::<Result<Vec<_>>>()?;
        let before = self.read_momenta(optimizer)?;
        let momenta = self
            .groups
            .iter()
            .zip(&before)
            .map(|(&group, &value)| Ok(self.schedule.momentum(step, group)?.or(value)))
            .collect::<Result<Vec<_>>>()?;
        write_schedule(optimizer, &self.groups, &current, &rates, &before, &momenta)?;
        self.last_momenta = momenta;
        self.step_index = step;
        self.last_lrs = rates;
        Ok(self.last_lrs())
    }

    fn read_momenta(
        &self,
        optimizer: &(impl ParameterGroups + ?Sized),
    ) -> Result<Vec<Option<f64>>> {
        self.groups
            .iter()
            .zip(&self.last_momenta)
            .map(|(&group, previous)| previous.map(|_| read_momentum(optimizer, group)).transpose())
            .collect()
    }
}

fn read_lrs(optimizer: &(impl ParameterGroups + ?Sized), groups: &[usize]) -> Result<Vec<f64>> {
    let mut actual = optimizer.group_ids()?;
    let mut expected = groups.to_vec();
    actual.sort_unstable();
    expected.sort_unstable();
    if actual != expected || actual.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(error("scheduler parameter groups changed or contain duplicate IDs"));
    }
    groups
        .iter()
        .map(|&group| {
            let lr = optimizer.group_lr(group)?;
            nonnegative("learning rate", lr)?;
            Ok(lr)
        })
        .collect()
}

fn write_lrs(
    optimizer: &mut (impl ParameterGroups + ?Sized),
    groups: &[usize],
    previous: &[f64],
    rates: &[f64],
) -> Result<()> {
    for &lr in rates {
        nonnegative("scheduled learning rate", lr)?;
    }
    for (index, ((&group, &old), &lr)) in groups.iter().zip(previous).zip(rates).enumerate() {
        if old == lr {
            continue;
        }
        if let Err(update) = optimizer.set_group_lr(group, lr) {
            let mut rollback = None;
            for i in (0..index).rev() {
                if previous[i] != rates[i] {
                    if let Err(err) = optimizer.set_group_lr(groups[i], previous[i]) {
                        rollback = Some(err);
                    }
                }
            }
            return Err(match rollback {
                Some(err) => error(format!(
                    "learning rate update failed ({update}) and rollback failed ({err})"
                )),
                None => update,
            });
        }
    }
    Ok(())
}

fn read_momentum(optimizer: &(impl ParameterGroups + ?Sized), group: usize) -> Result<f64> {
    optimizer
        .group_momentum(group)?
        .ok_or_else(|| error(format!("optimizer group {group} does not support momentum cycling")))
}

fn write_schedule(
    optimizer: &mut (impl ParameterGroups + ?Sized),
    groups: &[usize],
    old_lrs: &[f64],
    rates: &[f64],
    old_momenta: &[Option<f64>],
    momenta: &[Option<f64>],
) -> Result<()> {
    write_lrs(optimizer, groups, old_lrs, rates)?;
    for (index, &group) in groups.iter().enumerate() {
        let Some(next) = momenta[index].filter(|&value| Some(value) != old_momenta[index]) else {
            continue;
        };
        if let Err(update) = optimizer.set_group_momentum(group, next) {
            let mut rollback = write_lrs(optimizer, groups, rates, old_lrs).err();
            for i in (0..index).rev() {
                if let Some(value) = old_momenta[i].filter(|&value| Some(value) != momenta[i]) {
                    if let Err(err) = optimizer.set_group_momentum(groups[i], value) {
                        rollback = Some(err);
                    }
                }
            }
            return Err(match rollback {
                Some(error) => super::optimizer::error(format!(
                    "momentum update failed ({update}) and rollback failed ({error})"
                )),
                None => update,
            });
        }
    }
    Ok(())
}

impl crate::checkpoint::CheckpointScheduler for LrScheduler {
    fn prepare_restore(&self, mut saved: Self, groups: &[usize]) -> Result<Self> {
        check_group_ids(&saved.groups, groups)?;
        saved.schedule.rebind_callbacks(Some(&self.schedule))?;
        saved.schedule.validate()?;
        saved.schedule.validate_groups(&saved.groups)?;
        let len = saved.groups.len();
        if saved.base_lrs.len() != len
            || saved.last_lrs.len() != len
            || saved.last_momenta.len() != len
        {
            return Err(error("invalid learning-rate scheduler checkpoint state"));
        }
        for &rate in saved.base_lrs.iter().chain(&saved.last_lrs) {
            nonnegative("saved learning rate", rate)?;
        }
        for (&group, &momentum) in saved.groups.iter().zip(&saved.last_momenta) {
            if saved.schedule.uses_momentum(group) != momentum.is_some() {
                return Err(error("saved scheduler momentum does not match its schedule"));
            }
            if let Some(momentum) = momentum {
                nonnegative("saved momentum", momentum)?;
            }
        }
        Ok(saved)
    }
}

fn check_group_ids(saved: &[usize], groups: &[usize]) -> Result<()> {
    let mut saved = saved.to_vec();
    let mut actual = groups.to_vec();
    saved.sort_unstable();
    actual.sort_unstable();
    if saved.is_empty() || saved != actual || saved.windows(2).any(|pair| pair[0] == pair[1]) {
        return Err(error("scheduler checkpoint parameter groups differ"));
    }
    Ok(())
}
