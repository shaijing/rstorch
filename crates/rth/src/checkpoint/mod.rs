//! Unified training checkpoints for a VarStore, optimizer and scheduler.
//!
//! Restore into a model with the same named tensors and an optimizer with
//! the same group IDs and parameter order. Optimizer execution mode is selected
//! by the destination. Use `()` in place of a scheduler when training without one.
//! Save at an iteration boundary and coordinate concurrent writes to model tensors.
//! Use [save_model], [save_optimizer] or [save_scheduler] when you need a
//! standalone checkpoint for a single component.
//!
//! A scheduler using a Lambda or Multiplicative callback stores its position in
//! the schedule. Configure the same callback in the destination before loading.
//!
//! ```no_run
//! use rth::{Device, checkpoint, nn::VarStore, optim::{OptimizerConfig, Sgd}};
//! use rth::optim::lr_scheduler::{LrScheduler, Schedule};
//!
//! # fn main() -> rth::Result<()> {
//! let model = VarStore::new(Device::Cpu);
//! let _weights = model.root().ones("weight", &[4]);
//! let mut optimizer = Sgd::default().build(&model, 0.1)?;
//! let mut scheduler = LrScheduler::new(&mut optimizer, Schedule::Step {
//!     step_size: 10, gamma: 0.1,
//! })?;
//! checkpoint::save("training.ot", &model, &mut optimizer, &scheduler)?;
//! checkpoint::load("training.ot", &model, &mut optimizer, &mut scheduler)?;
//! # Ok(())
//! # }
//! ```

mod component;
pub mod tensor;

pub use component::{
    load_model, load_optimizer, load_optimizer_on_device, load_scheduler, save_model,
    save_optimizer, save_scheduler,
};

use crate::{
    nn::VarStore,
    optim::{OptimizerState, ParameterGroups},
    Device, Kind, Result, RthError, Tensor,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    any::type_name,
    collections::BTreeMap,
    fs::{self, File, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const FORMAT_VERSION: u32 = 1;
const MANIFEST: &str = "rth_training_checkpoint";

/// A scheduler whose disk state can be validated before it is installed.
pub trait CheckpointScheduler: Serialize + DeserializeOwned {
    /// Validates and prepares the saved scheduler for the destination optimizer.
    /// A scheduler that uses runtime callbacks can recover them from `self`.
    fn prepare_restore(&self, saved: Self, groups: &[usize]) -> Result<Self>;
}

impl CheckpointScheduler for () {
    fn prepare_restore(&self, _saved: Self, _groups: &[usize]) -> Result<Self> {
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest<O, S> {
    version: u32,
    optimizer_type: String,
    scheduler_type: String,
    model_names: Vec<String>,
    model_parameters: Vec<(String, usize)>,
    optimizer: O,
    scheduler: S,
}

/// Writes model tensors, optimizer buffers and scheduler state to one LibTorch
/// archive. A successful save atomically replaces the destination file.
///
/// Use only trusted files with the corresponding load functions.
pub fn save<O, S>(
    path: impl AsRef<Path>,
    model: &VarStore,
    optimizer: &mut O,
    scheduler: &S,
) -> Result<()>
where
    O: OptimizerState,
    O::State: Serialize,
    S: CheckpointScheduler,
{
    let model_state = model_state(model)?;
    let manifest = Manifest {
        version: FORMAT_VERSION,
        optimizer_type: type_name::<O::State>().to_owned(),
        scheduler_type: type_name::<S>().to_owned(),
        model_names: model_state.tensors.keys().cloned().collect(),
        model_parameters: model_state.parameters,
        optimizer: optimizer.state_dict()?,
        scheduler,
    };
    let (bytes, states) = tensor::encode(&manifest)?;
    let mut archive = Vec::with_capacity(1 + model_state.tensors.len() + states.len());
    archive.push((MANIFEST.to_owned(), Tensor::f_from_slice(&bytes)?));
    archive.extend(
        model_state.tensors.into_values().enumerate().map(|(i, t)| (format!("model_{i}"), t)),
    );
    archive.extend(states.into_iter().enumerate().map(|(i, t)| (format!("state_{i}"), t)));
    write_archive(path.as_ref(), &archive)
}

fn write_archive(path: &Path, archive: &[(String, Tensor)]) -> Result<()> {
    if archive.len() > i32::MAX as usize {
        return Err(format_error("too many checkpoint tensors"));
    }

    let (temp, file) = TemporaryFile::create(path)?;
    Tensor::save_multi_to_stream(archive, file.try_clone()?)?;
    file.sync_all()?;
    drop(file);
    fs::rename(&temp.0, path)?;
    Ok(())
}

/// Restores into tensors on the devices recorded by the checkpoint.
pub fn load<O, S>(
    path: impl AsRef<Path>,
    model: &VarStore,
    optimizer: &mut O,
    scheduler: &mut S,
) -> Result<()>
where
    O: OptimizerState + ParameterGroups,
    O::State: DeserializeOwned,
    S: CheckpointScheduler,
{
    load_impl(path.as_ref(), model, optimizer, scheduler, None)
}

/// Restores with all checkpoint tensors mapped to one device. Build the
/// destination model and optimizer on that device before loading.
pub fn load_on_device<O, S>(
    path: impl AsRef<Path>,
    model: &VarStore,
    optimizer: &mut O,
    scheduler: &mut S,
    device: Device,
) -> Result<()>
where
    O: OptimizerState + ParameterGroups,
    O::State: DeserializeOwned,
    S: CheckpointScheduler,
{
    load_impl(path.as_ref(), model, optimizer, scheduler, Some(device))
}

fn load_impl<O, S>(
    path: &Path,
    model: &VarStore,
    optimizer: &mut O,
    scheduler: &mut S,
    device: Option<Device>,
) -> Result<()>
where
    O: OptimizerState + ParameterGroups,
    O::State: DeserializeOwned,
    S: CheckpointScheduler,
{
    let (bytes, mut tensors) = read_archive(path, device)?;
    let states = take_numbered(&mut tensors, "state_")?;
    let manifest: Manifest<O::State, S> = tensor::decode(&bytes, states, device)?;
    if manifest.version != FORMAT_VERSION {
        return Err(format_error(format!("unsupported checkpoint version {}", manifest.version)));
    }
    if manifest.optimizer_type != type_name::<O::State>()
        || manifest.scheduler_type != type_name::<S>()
    {
        return Err(format_error("checkpoint optimizer or scheduler type differs"));
    }

    let destination = model_state(model)?;
    if manifest.model_parameters != destination.parameters
        || !destination.tensors.keys().eq(manifest.model_names.iter())
    {
        return Err(format_error("model tensor names or parameter registration order differ"));
    }
    let saved_model = take_numbered(&mut tensors, "model_")?;
    if !tensors.is_empty() || saved_model.len() != destination.tensors.len() {
        return Err(format_error("missing or unexpected model tensors in checkpoint"));
    }
    for ((name, target), saved) in destination.tensors.iter().zip(&saved_model) {
        if target.size() != saved.size()
            || target.kind() != saved.kind()
            || target.device() != saved.device()
        {
            return Err(format_error(format!(
                "model tensor {name} has a different shape, kind or device"
            )));
        }
    }

    let scheduler_state = scheduler.prepare_restore(manifest.scheduler, &optimizer.group_ids()?)?;
    let _guard = crate::no_grad_guard();
    let old_optimizer = optimizer.state_dict()?;
    let old_model = destination
        .tensors
        .values()
        .map(|t| t.f_clone_with_memory_format(None))
        .collect::<Result<Vec<_>>>()?;
    if let Err(update) = optimizer.load_state_dict(&manifest.optimizer) {
        return Err(with_rollback(update, optimizer.load_state_dict(&old_optimizer)));
    }
    let mut targets: Vec<_> = destination.tensors.into_values().collect();
    for i in 0..targets.len() {
        if let Err(update) = targets[i].f_copy_(&saved_model[i]) {
            let mut rollback = optimizer.load_state_dict(&old_optimizer);
            for (target, old) in targets[..=i].iter_mut().zip(&old_model) {
                if let Err(error) = target.f_copy_(old) {
                    rollback = Err(error);
                }
            }
            return Err(with_rollback(update, rollback));
        }
    }
    *scheduler = scheduler_state;
    Ok(())
}

fn read_archive(
    path: &Path,
    device: Option<Device>,
) -> Result<(Vec<u8>, BTreeMap<String, Tensor>)> {
    let archive = match device {
        Some(device) => Tensor::load_multi_from_stream_with_device(File::open(path)?, device)?,
        None => Tensor::load_multi_from_stream(File::open(path)?)?,
    };
    let mut tensors = BTreeMap::new();
    for (name, t) in archive {
        if tensors.insert(name, t).is_some() {
            return Err(format_error("duplicate tensor name in checkpoint"));
        }
    }
    let bytes =
        tensors.remove(MANIFEST).ok_or_else(|| format_error("missing checkpoint manifest"))?;
    if bytes.kind() != Kind::Uint8 || bytes.dim() != 1 {
        return Err(format_error("invalid checkpoint manifest tensor"));
    }
    let bytes = Vec::<u8>::try_from(&bytes.f_to_device(Device::Cpu)?)?;
    Ok((bytes, tensors))
}

fn with_rollback(original: RthError, rollback: Result<()>) -> RthError {
    match rollback {
        Ok(()) => original,
        Err(error) => {
            format_error(format!("restore failed ({original}) and rollback failed ({error})"))
        }
    }
}

struct ModelState {
    tensors: BTreeMap<String, Tensor>,
    parameters: Vec<(String, usize)>,
}

fn model_state(store: &VarStore) -> Result<ModelState> {
    let variables =
        store.variables_.lock().map_err(|_| format_error("model variable store lock poisoned"))?;
    let tensors: BTreeMap<_, _> = variables
        .named_variables
        .iter()
        .map(|(name, tensor)| (name.clone(), tensor.shallow_clone()))
        .collect();
    let identity = |tensor: &Tensor| unsafe { rth_sys::at_tensor_identity(tensor.c_tensor) };
    let by_id: BTreeMap<_, _> = tensors.iter().rev().map(|(name, t)| (identity(t), name)).collect();
    let parameters = variables
        .trainable_variables
        .iter()
        .map(|var| {
            let name = by_id
                .get(&identity(&var.tensor))
                .ok_or_else(|| format_error("registered model parameter has no name"))?;
            Ok(((*name).clone(), var.group))
        })
        .collect::<Result<_>>()?;
    Ok(ModelState { tensors, parameters })
}

fn take_numbered(tensors: &mut BTreeMap<String, Tensor>, prefix: &str) -> Result<Vec<Tensor>> {
    let count = tensors.keys().filter(|name| name.starts_with(prefix)).count();
    (0..count)
        .map(|i| {
            tensors
                .remove(&format!("{prefix}{i}"))
                .ok_or_else(|| format_error(format!("missing {prefix}{i} checkpoint tensor")))
        })
        .collect()
}

struct TemporaryFile(PathBuf);

impl TemporaryFile {
    fn create(path: &Path) -> Result<(Self, File)> {
        static ID: AtomicU64 = AtomicU64::new(0);
        let parent = path.parent().ok_or_else(|| format_error("invalid checkpoint destination"))?;
        if path.file_name().is_none() {
            return Err(format_error("invalid checkpoint filename"));
        }
        loop {
            let id = ID.fetch_add(1, Ordering::Relaxed);
            let path = parent.join(format!(".rth-checkpoint-{}-{id}.tmp", std::process::id()));
            match OpenOptions::new().create_new(true).write(true).open(&path) {
                Ok(file) => return Ok((Self(path), file)),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            }
        }
    }
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn format_error(message: impl Into<String>) -> RthError {
    RthError::FileFormat(message.into())
}
