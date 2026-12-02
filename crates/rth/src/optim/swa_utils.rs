//! Weight averaging and BatchNorm recalibration for averaged models.

use super::{
    lr_scheduler::{Annealing, LrScheduler, Schedule},
    optimizer::{error, identity},
    ParameterGroups,
};
use crate::{
    nn::{BatchNorm, ModuleT, VarStore},
    Device, Kind, Result, Tensor,
};
use std::{
    borrow::Borrow,
    cell::RefCell,
    collections::{BTreeMap, HashSet},
};

#[derive(Debug, Clone, Copy)]
pub enum Averaging {
    Swa,
    Ema { decay: f64 },
}

/// A separate model and variable store for averaged weights. Build the model
/// against a fresh store with the same names as the training model.
#[derive(Debug)]
pub struct AveragedModel<M> {
    pub model: M,
    store: VarStore,
    method: Averaging,
    use_buffers: bool,
    num_averaged: u64,
}

impl<M> AveragedModel<M> {
    /// With `use_buffers`, numeric buffers are averaged along with parameters.
    /// Boolean buffers always follow the source.
    pub fn new(model: M, store: VarStore, method: Averaging, use_buffers: bool) -> Result<Self> {
        if let Averaging::Ema { decay } = method {
            if !(0.0..=1.0).contains(&decay) {
                return Err(error("EMA decay must be in [0, 1]"));
            }
        }
        Ok(Self { model, store, method, use_buffers, num_averaged: 0 })
    }

    pub fn var_store(&self) -> &VarStore {
        &self.store
    }

    pub fn num_averaged(&self) -> u64 {
        self.num_averaged
    }

    /// Copies the first snapshot, then updates the average from later snapshots.
    pub fn update_parameters(&mut self, source: &VarStore) -> Result<()> {
        let count =
            self.num_averaged.checked_add(1).ok_or_else(|| error("averaging count overflow"))?;
        let destination = self.store.variables();
        let source_variables = source.variables();
        if destination.len() != source_variables.len() {
            return Err(error("averaged model and source have different numbers of variables"));
        }
        let training: HashSet<_> = self.store.trainable_variables().iter().map(identity).collect();
        let source_training: HashSet<_> =
            source.trainable_variables().iter().map(identity).collect();
        let _guard = crate::no_grad_guard();
        let weight = match self.method {
            Averaging::Swa => 1. / count as f64,
            Averaging::Ema { decay } => 1. - decay,
        };
        let mut updates = Vec::with_capacity(destination.len());
        for (name, target) in destination {
            let original = source_variables
                .get(&name)
                .ok_or_else(|| error(format!("source has no variable {name}")))?;
            let parameter = training.contains(&identity(&target));
            if target.size() != original.size()
                || target.kind() != original.kind()
                || parameter != source_training.contains(&identity(original))
            {
                return Err(error(format!(
                    "averaged model variable {name} does not match its source"
                )));
            }
            let original = original.f_to_device(target.device())?;
            let average = self.num_averaged != 0
                && (parameter || self.use_buffers)
                && target.kind() != Kind::Bool;
            let value = if !average {
                original.f_clone_with_memory_format(None)?
            } else if target.f_is_floating_point()? || target.f_is_complex()? {
                target.f_lerp(&original, weight)?
            } else {
                match self.method {
                    Averaging::Swa => {
                        target.f_add(&original.f_sub(&target)?.f_div_scalar(count as f64)?)?
                    }
                    Averaging::Ema { decay } => {
                        target.f_mul_scalar(decay)?.f_add(&original.f_mul_scalar(weight)?)?
                    }
                }
            };
            updates.push((target, value));
        }
        for (mut target, value) in updates {
            target.f_copy_(&value)?;
        }
        self.num_averaged = count;
        Ok(())
    }
}

impl<M: ModuleT> ModuleT for AveragedModel<M> {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.model.forward_t(input, train)
    }
}

/// Creates an SWA learning-rate scheduler with a common target rate.
/// Use [Schedule::PerGroup] with [Schedule::Swa] for distinct target rates.
pub fn swa_lr(
    optimizer: &mut (impl ParameterGroups + ?Sized),
    lr: f64,
    anneal_epochs: u64,
    annealing: Annealing,
) -> Result<LrScheduler> {
    LrScheduler::new(optimizer, Schedule::Swa { lr, anneal_epochs, annealing })
}

struct BatchStats {
    mean: Tensor,
    var: Tensor,
    batches: u64,
}

thread_local! {
    static RECALIBRATION: RefCell<Option<BTreeMap<usize, BatchStats>>> = const { RefCell::new(None) };
}

struct Recalibration;

impl Drop for Recalibration {
    fn drop(&mut self) {
        RECALIBRATION.with(|active| {
            active.replace(None);
        });
    }
}

/// Recalculates running statistics for the listed BatchNorm layers by
/// replaying data through a training-mode forward pass under no-grad.
/// Pass only input tensors from the loader and call the model with
/// `train = true` inside the callback. Model training flags and momentum
/// configuration are preserved. Callback errors discard the recalibration.
pub fn update_bn<B: Borrow<Tensor>>(
    layers: &[&BatchNorm],
    batches: impl IntoIterator<Item = B>,
    device: Option<Device>,
    mut forward: impl FnMut(&Tensor) -> Result<()>,
) -> Result<()> {
    if layers.is_empty() {
        return Ok(());
    }
    let _no_grad = crate::no_grad_guard();
    let mut state = BTreeMap::new();
    for layer in layers {
        state.insert(
            identity(&layer.running_mean),
            BatchStats {
                mean: layer.running_mean.f_zeros_like()?,
                var: layer.running_var.f_ones_like()?,
                batches: 0,
            },
        );
    }
    RECALIBRATION.with(|active| {
        let mut active = active.borrow_mut();
        if active.is_some() {
            return Err(error("BatchNorm recalibration cannot be nested"));
        }
        *active = Some(state);
        Ok(())
    })?;
    let _scope = Recalibration;
    for batch in batches {
        let batch = batch.borrow();
        match device {
            Some(device) => forward(&batch.f_to_device(device)?)?,
            None => forward(batch)?,
        }
    }
    let mut state = RECALIBRATION.with(|active| active.take().unwrap());
    for layer in layers {
        if let Some(stats) = state.remove(&identity(&layer.running_mean)) {
            layer.running_mean.shallow_clone().f_copy_(&stats.mean)?;
            layer.running_var.shallow_clone().f_copy_(&stats.var)?;
        }
    }
    Ok(())
}

pub(crate) fn recalibrated_forward(layer: &BatchNorm, input: &Tensor) -> Option<Result<Tensor>> {
    RECALIBRATION.with(|active| {
        let mut active = active.borrow_mut();
        let stats = active.as_mut()?.get_mut(&identity(&layer.running_mean))?;
        Some((|| {
            let shape = input.size();
            if shape[0] == 1 && shape[2..].iter().all(|&size| size == 1) {
                return Err(error(
                    "BatchNorm recalibration requires more than one value per channel",
                ));
            }
            let batches = stats
                .batches
                .checked_add(1)
                .ok_or_else(|| error("BatchNorm batch count overflow"))?;
            let result = layer.batch_norm(
                input,
                Some(&stats.mean),
                Some(&stats.var),
                true,
                1. / batches as f64,
            )?;
            stats.batches = batches;
            Ok(result)
        })())
    })
}
