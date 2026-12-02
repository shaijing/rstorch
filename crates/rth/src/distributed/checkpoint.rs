//! Rank-local training state in a shared, atomically published directory.
//!
//! Each rank writes its own model shard (or replica), optimizer and scheduler.
//! Restore uses the same mesh topology and local model layout.

use super::{error, training::agree, DeviceMesh};
use crate::{
    checkpoint as local,
    nn::VarStore,
    optim::{OptimizerState, ParameterGroups},
    Result,
};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    mesh: Vec<usize>,
}

/// Saves a new distributed checkpoint directory on a shared filesystem.
pub fn save<O, S>(
    path: impl AsRef<Path>,
    mesh: &DeviceMesh,
    model: &VarStore,
    optimizer: &mut O,
    scheduler: &S,
) -> Result<()>
where
    O: OptimizerState,
    O::State: Serialize,
    S: local::CheckpointScheduler,
{
    let path = path.as_ref();
    let group = mesh.world();
    let staged = staging_path(path)?;
    let root = group.rank() == 0;
    agree(group, if root { create_staging(path, &staged) } else { Ok(()) })?;
    let part = staged.join(rank_file(group.rank()));
    let write = local::save(part, model, optimizer, scheduler);
    if let Err(err) = agree(group, write) {
        if root {
            clean_staging(&staged, group.size());
        }
        return Err(err);
    }
    let published = if root { publish(mesh, &staged, path) } else { Ok(()) };
    if let Err(err) = agree(group, published) {
        if root {
            clean_staging(&staged, group.size());
        }
        return Err(err);
    }
    Ok(())
}

/// Restores the local rank's checkpoint, mapping tensors to the mesh device.
/// If any rank rejects the checkpoint, all ranks attempt to restore their old state.
pub fn load<O, S>(
    path: impl AsRef<Path>,
    mesh: &DeviceMesh,
    model: &VarStore,
    optimizer: &mut O,
    scheduler: &mut S,
) -> Result<()>
where
    O: OptimizerState + ParameterGroups,
    O::State: Serialize + DeserializeOwned,
    S: local::CheckpointScheduler + Clone,
{
    let path = path.as_ref();
    let group = mesh.world();
    agree(group, validate(mesh, path))?;
    let previous = agree(group, Rollback::new())?;
    agree(group, local::save(previous.file(), model, optimizer, scheduler))?;
    let mut original_scheduler = scheduler.clone();
    let result = local::load_on_device(
        path.join(rank_file(group.rank())),
        model,
        optimizer,
        scheduler,
        group.device(),
    );
    if let Err(err) = agree(group, result) {
        let rollback =
            agree(group, local::load(previous.file(), model, optimizer, &mut original_scheduler));
        *scheduler = original_scheduler;
        return match rollback {
            Ok(()) => Err(err),
            Err(rollback) => Err(crate::RthError::FileFormat(format!(
                "distributed restore failed ({err}) and rollback failed ({rollback})"
            ))),
        };
    }
    Ok(())
}

fn create_staging(path: &Path, staged: &Path) -> Result<()> {
    if path.try_exists()? {
        return Err(error("distributed checkpoint destination already exists"));
    }
    fs::create_dir(staged)?;
    Ok(())
}

fn publish(mesh: &DeviceMesh, staged: &Path, path: &Path) -> Result<()> {
    let manifest = Manifest { version: VERSION, mesh: mesh.shape().to_vec() };
    let bytes = serde_json::to_vec(&manifest)
        .map_err(|_| error("could not encode distributed checkpoint manifest"))?;
    fs::write(staged.join("manifest.json"), bytes)?;
    fs::rename(staged, path)?;
    Ok(())
}

fn validate(mesh: &DeviceMesh, path: &Path) -> Result<()> {
    let manifest: Manifest = serde_json::from_slice(&fs::read(path.join("manifest.json"))?)
        .map_err(|_| error("invalid distributed checkpoint manifest"))?;
    if manifest.version != VERSION
        || manifest.mesh != mesh.shape()
        || !path.join(rank_file(mesh.world().rank())).is_file()
    {
        return Err(error("distributed checkpoint topology, version or local shard differs"));
    }
    Ok(())
}

fn staging_path(path: &Path) -> Result<PathBuf> {
    let name = path
        .file_name()
        .ok_or_else(|| error("distributed checkpoint requires a directory name"))?;
    let mut staged = OsString::from(".");
    staged.push(name);
    staged.push(".rth-pending");
    Ok(path.with_file_name(staged))
}

fn rank_file(rank: i32) -> String {
    format!("rank-{rank}.ot")
}

fn clean_staging(staged: &Path, size: i32) {
    for rank in 0..size {
        let _ = fs::remove_file(staged.join(rank_file(rank)));
    }
    let _ = fs::remove_file(staged.join("manifest.json"));
    let _ = fs::remove_dir(staged);
}

struct Rollback(PathBuf);
impl Rollback {
    fn new() -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("rth-checkpoint-rollback-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            }
        }
    }
    fn file(&self) -> PathBuf {
        self.0.join("state.ot")
    }
}
impl Drop for Rollback {
    fn drop(&mut self) {
        let _ = fs::remove_file(self.file());
        let _ = fs::remove_dir(&self.0);
    }
}
