use super::{
    format_error, model_state, read_archive, take_numbered, tensor, with_rollback, write_archive,
    CheckpointScheduler, FORMAT_VERSION, MANIFEST,
};
use crate::{nn::VarStore, optim::OptimizerState, Device, Result, Tensor};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{any::type_name, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
enum ComponentKind {
    Model,
    Optimizer,
    Scheduler,
}

#[derive(Serialize, Deserialize)]
struct Component<T> {
    version: u32,
    kind: ComponentKind,
    state_type: String,
    state: T,
}

#[derive(Serialize, Deserialize)]
struct Weights {
    names: Vec<String>,
    #[serde(with = "tensor::list")]
    tensors: Vec<Tensor>,
}

/// Saves model parameters and buffers only.
pub fn save_model(path: impl AsRef<Path>, model: &VarStore) -> Result<()> {
    let weights = model_state(model)?.tensors;
    save_component(
        path.as_ref(),
        ComponentKind::Model,
        &Weights {
            names: weights.keys().cloned().collect(),
            tensors: weights.into_values().collect(),
        },
    )
}

/// Restores named model tensors only, mapping them to the VarStore's device.
pub fn load_model(path: impl AsRef<Path>, model: &VarStore) -> Result<()> {
    let saved: Weights = load_component(path.as_ref(), ComponentKind::Model, Some(model.device()))?;
    let targets = model_state(model)?.tensors;
    if !targets.keys().eq(saved.names.iter()) || targets.len() != saved.tensors.len() {
        return Err(format_error("model tensor names differ"));
    }
    for ((name, target), source) in targets.iter().zip(&saved.tensors) {
        if target.size() != source.size()
            || target.kind() != source.kind()
            || target.device() != source.device()
        {
            return Err(format_error(format!(
                "model tensor {name} has a different shape, kind or device"
            )));
        }
    }
    let _guard = crate::no_grad_guard();
    let mut targets: Vec<_> = targets.into_values().collect();
    let old =
        targets.iter().map(|t| t.f_clone_with_memory_format(None)).collect::<Result<Vec<_>>>()?;
    for (i, source) in saved.tensors.iter().enumerate() {
        if let Err(update) = targets[i].f_copy_(source) {
            let mut rollback = Ok(());
            for (target, value) in targets[..=i].iter_mut().zip(&old) {
                if let Err(error) = target.f_copy_(value) {
                    rollback = Err(error);
                }
            }
            return Err(with_rollback(update, rollback));
        }
    }
    Ok(())
}

/// Saves optimizer state only. Build the destination optimizer with the same group IDs and parameter order.
pub fn save_optimizer<O: OptimizerState>(path: impl AsRef<Path>, optimizer: &mut O) -> Result<()>
where
    O::State: Serialize,
{
    save_component(path.as_ref(), ComponentKind::Optimizer, &optimizer.state_dict()?)
}

/// Restores optimizer state without changing model weights or scheduler state.
pub fn load_optimizer<O: OptimizerState>(path: impl AsRef<Path>, optimizer: &mut O) -> Result<()>
where
    O::State: DeserializeOwned,
{
    load_optimizer_impl(path.as_ref(), optimizer, None)
}

/// Restores optimizer state mapped to the destination device.
pub fn load_optimizer_on_device<O: OptimizerState>(
    path: impl AsRef<Path>,
    optimizer: &mut O,
    device: Device,
) -> Result<()>
where
    O::State: DeserializeOwned,
{
    load_optimizer_impl(path.as_ref(), optimizer, Some(device))
}

fn load_optimizer_impl<O: OptimizerState>(
    path: &Path,
    optimizer: &mut O,
    device: Option<Device>,
) -> Result<()>
where
    O::State: DeserializeOwned,
{
    let saved = load_component(path, ComponentKind::Optimizer, device)?;
    let old = optimizer.state_dict()?;
    if let Err(update) = optimizer.load_state_dict(&saved) {
        return Err(with_rollback(update, optimizer.load_state_dict(&old)));
    }
    Ok(())
}

/// Saves scheduler configuration and progress only.
pub fn save_scheduler<S: CheckpointScheduler>(path: impl AsRef<Path>, scheduler: &S) -> Result<()> {
    save_component(path.as_ref(), ComponentKind::Scheduler, scheduler)
}

/// Restores scheduler state for the supplied optimizer group IDs.
/// Call the scheduler's apply method explicitly to set rates on an optimizer.
pub fn load_scheduler<S: CheckpointScheduler>(
    path: impl AsRef<Path>,
    scheduler: &mut S,
    groups: &[usize],
) -> Result<()> {
    let saved = load_component(path.as_ref(), ComponentKind::Scheduler, None)?;
    *scheduler = scheduler.prepare_restore(saved, groups)?;
    Ok(())
}

fn save_component<T: Serialize>(path: &Path, kind: ComponentKind, state: &T) -> Result<()> {
    let (bytes, tensors) = tensor::encode(&Component {
        version: FORMAT_VERSION,
        kind,
        state_type: type_name::<T>().into(),
        state,
    })?;
    let mut archive = vec![(MANIFEST.to_owned(), Tensor::f_from_slice(&bytes)?)];
    archive.extend(tensors.into_iter().enumerate().map(|(i, t)| (format!("state_{i}"), t)));
    write_archive(path, &archive)
}

fn load_component<T: DeserializeOwned>(
    path: &Path,
    kind: ComponentKind,
    device: Option<Device>,
) -> Result<T> {
    let (bytes, mut tensors) = read_archive(path, device)?;
    let states = take_numbered(&mut tensors, "state_")?;
    if !tensors.is_empty() {
        return Err(format_error("unexpected tensors in component checkpoint"));
    }
    let saved: Component<T> = tensor::decode(&bytes, states, device)?;
    if saved.version != FORMAT_VERSION || saved.kind != kind || saved.state_type != type_name::<T>()
    {
        return Err(format_error("checkpoint component type or version differs"));
    }
    Ok(saved.state)
}
