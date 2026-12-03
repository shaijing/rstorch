//! CPU inference for torchvision's quantized model variants.
//!
//! The official state dictionaries contain packed quantized parameters.
//! Export a model with `export_torchvision.py quantized MODEL OUT.pt` in
//! Python, then load that TorchScript module here. Inference runs in LibTorch.

use std::path::Path;
use std::{fs, io};

use rth::{CModule, Device, Kind, Result, RthError, Tensor};

use super::weights::{get_weight, weight_catalog, ModelWeights};

/// Enumerates torchvision quantized model builders with published weights.
pub fn list_models() -> impl Iterator<Item = &'static str> {
    weight_catalog()
        .weights
        .iter()
        .filter(|entry| entry.is_default && entry.backend.is_some())
        .map(|entry| entry.model.as_str())
}

pub fn get_model_weights(model: &str, version: &str) -> Result<&'static ModelWeights> {
    let weights = get_weight(model, version)?;
    if weights.backend.is_none() {
        return Err(invalid("the requested weights are not quantized"));
    }
    Ok(weights)
}

/// Downloads official packed weights, converts them to TorchScript when
/// necessary, and caches the converted CPU model by weight version and hash.
/// The supplied Python environment must include PyTorch and torchvision.
pub fn get_pretrained_model(
    name: &str,
    version: &str,
    cache_dir: impl AsRef<Path>,
    python: impl AsRef<Path>,
) -> Result<QuantizedModel> {
    let weights = get_model_weights(name, version)?;
    let cache = cache_dir.as_ref();
    let directory = cache.join("scripted");
    let file = directory
        .join(format!("{}-{}-{}.pt", weights.model, weights.version, weights.sha256_prefix));
    if file.is_file() {
        if let Ok(model) = QuantizedModel::load(&file) {
            return Ok(model);
        }
    }
    weights.download(cache.join("checkpoints"))?;
    fs::create_dir_all(&directory)?;
    let temporary = tempfile::Builder::new().prefix(".quantized-").tempdir_in(&directory)?;
    let candidate = temporary.path().join("model.pt");
    let process = std::process::Command::new(python.as_ref())
        .args(["-I", "-c", include_str!("export_torchvision.py"), "quantized"])
        .arg(&weights.model)
        .arg(&candidate)
        .arg("--weights")
        .arg(&weights.version)
        .arg("--hub-dir")
        .arg(cache)
        .output()?;
    if !process.status.success() {
        return Err(RthError::FileFormat(format!(
            "quantized checkpoint conversion exited with {}: {}",
            process.status,
            String::from_utf8_lossy(&process.stderr).trim()
        )));
    }
    let model = QuantizedModel::load(&candidate)?;
    fs::rename(candidate, file)?;
    Ok(model)
}

pub struct QuantizedModel {
    module: CModule,
}

impl QuantizedModel {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let mut module = CModule::load_on_device(path, Device::Cpu)?;
        module.f_set_eval()?;
        Ok(Self { module })
    }

    /// Takes a CPU floating-point NCHW batch. The scripted model quantizes
    /// its activations and returns floating-point classification logits.
    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        if input.device() != Device::Cpu || !input.f_is_floating_point()? || input.dim() != 4 {
            return Err(invalid("quantized inference expects a CPU floating-point NCHW batch"));
        }
        let _guard = rth::no_grad_guard();
        self.module.forward_ts(&[input.f_to_kind(Kind::Float)?])
    }
}

fn invalid(message: &str) -> RthError {
    io::Error::new(io::ErrorKind::InvalidInput, message).into()
}
