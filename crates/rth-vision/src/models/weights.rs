//! Versioned torchvision weights and validated checkpoint loading.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rth::{Device, Result, RthError, Tensor, nn};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::datasets::resources::{digest_hex, download_url};
use crate::transforms::{InterpolationMode, Size, presets};

#[derive(Debug, Deserialize)]
pub struct WeightCatalog {
    pub torchvision_version: String,
    pub weights: Vec<ModelWeights>,
    categories: Vec<Vec<String>>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct ModelWeights {
    pub model: String,
    pub version: String,
    pub enum_name: String,
    #[serde(rename = "default")]
    pub is_default: bool,
    pub url: String,
    /// SHA-256 prefix from the publisher's filename, or a full legacy checksum.
    pub sha256_prefix: String,
    category_set: Option<usize>,
    pub parameter_count: Option<u64>,
    /// Minimum spatial size in height, width order.
    pub min_size: Option<[i64; 2]>,
    pub backend: Option<String>,
    pub recipe: Option<String>,
    pub metrics: BTreeMap<String, BTreeMap<String, f64>>,
    preset: PresetMetadata,
}

#[derive(Clone, Debug, Deserialize)]
struct PresetMetadata {
    kind: String,
    crop_size: Option<Vec<i64>>,
    resize_size: Option<Vec<i64>>,
    mean: Option<Vec<f64>>,
    std: Option<Vec<f64>>,
    interpolation: Option<String>,
    antialias: Option<bool>,
}

/// Model-specific preprocessing described by a weight entry.
#[derive(Clone, Debug)]
pub enum WeightPreprocessing {
    Classification(presets::ImageClassification),
    Detection(presets::ObjectDetection),
    Segmentation(presets::SemanticSegmentation),
    OpticalFlow(presets::OpticalFlow),
    Video(presets::VideoClassification),
}

pub fn weight_catalog() -> &'static WeightCatalog {
    static CATALOG: OnceLock<WeightCatalog> = OnceLock::new();
    CATALOG.get_or_init(|| {
        serde_json::from_str(include_str!("weights/torchvision-0.28.json"))
            .expect("valid bundled torchvision weight catalog")
    })
}

pub fn get_model_weights(model: &str) -> impl Iterator<Item = &'static ModelWeights> + '_ {
    weight_catalog().weights.iter().filter(move |entry| entry.model.eq_ignore_ascii_case(model))
}

pub fn get_weight(model: &str, version: &str) -> Result<&'static ModelWeights> {
    get_model_weights(model)
        .find(|entry| (version == "DEFAULT" && entry.is_default) || entry.version == version)
        .ok_or_else(|| invalid(format!("unknown weights {model}:{version}")))
}

/// Resolves an upstream name like `ResNet50_Weights.IMAGENET1K_V2`.
pub fn get_weight_by_name(name: &str) -> Result<&'static ModelWeights> {
    let (enum_name, version) =
        name.rsplit_once('.').ok_or_else(|| invalid("expected WeightsEnum.VERSION"))?;
    weight_catalog()
        .weights
        .iter()
        .find(|entry| {
            entry.enum_name == enum_name
                && (entry.version == version || (version == "DEFAULT" && entry.is_default))
        })
        .ok_or_else(|| invalid(format!("unknown weights {name}")))
}

impl ModelWeights {
    pub fn categories(&self) -> &[String] {
        self.category_set
            .and_then(|index| weight_catalog().categories.get(index))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    pub fn preprocessing(&self) -> Result<WeightPreprocessing> {
        let preset = &self.preset;
        let resize = preset.resize_size.as_deref().map(as_size).transpose()?;
        let interpolation = match preset.interpolation.as_deref().unwrap_or("bilinear") {
            "nearest" => InterpolationMode::Nearest,
            "nearest-exact" => InterpolationMode::NearestExact,
            "bilinear" => InterpolationMode::Bilinear,
            "bicubic" => InterpolationMode::Bicubic,
            "box" => InterpolationMode::Box,
            "hamming" => InterpolationMode::Hamming,
            "lanczos" => InterpolationMode::Lanczos,
            name => return Err(invalid(format!("unsupported interpolation {name}"))),
        };
        let crop = || match preset.crop_size.as_deref().unwrap_or(&[]) {
            [edge] => Ok([*edge; 2]),
            [h, w] => Ok([*h, *w]),
            _ => Err(invalid("weight metadata has no crop size")),
        };
        let antialias = preset.antialias.unwrap_or(true);
        match preset.kind.as_str() {
            "ImageClassification" => {
                let [h, w] = crop()?;
                let mut transform = presets::ImageClassification::new(h);
                transform.crop_size = [h, w];
                transform.resize_size = resize.unwrap_or(transform.resize_size);
                transform.interpolation = interpolation;
                transform.antialias = antialias;
                if let Some(mean) = &preset.mean {
                    transform.mean.clone_from(mean);
                }
                if let Some(std) = &preset.std {
                    transform.std.clone_from(std);
                }
                Ok(WeightPreprocessing::Classification(transform))
            }
            "ObjectDetection" => Ok(WeightPreprocessing::Detection(presets::ObjectDetection)),
            "SemanticSegmentation" => {
                let mut transform = presets::SemanticSegmentation::new(resize);
                transform.interpolation = interpolation;
                transform.antialias = antialias;
                if let Some(mean) = &preset.mean {
                    transform.mean.clone_from(mean);
                }
                if let Some(std) = &preset.std {
                    transform.std.clone_from(std);
                }
                Ok(WeightPreprocessing::Segmentation(transform))
            }
            "OpticalFlow" => Ok(WeightPreprocessing::OpticalFlow(presets::OpticalFlow)),
            "VideoClassification" => {
                let mut transform = presets::VideoClassification::new(
                    crop()?,
                    resize.ok_or_else(|| invalid("video preset requires a resize size"))?,
                );
                transform.interpolation = interpolation;
                if let Some(mean) = &preset.mean {
                    transform.mean.clone_from(mean);
                }
                if let Some(std) = &preset.std {
                    transform.std.clone_from(std);
                }
                Ok(WeightPreprocessing::Video(transform))
            }
            other => Err(invalid(format!("unsupported preprocessing preset {other}"))),
        }
    }

    /// Verifies a local file against the configured SHA-256 checksum or prefix.
    pub fn verify(&self, file: impl AsRef<Path>) -> Result<bool> {
        let prefix = &self.sha256_prefix;
        if !(8..=64).contains(&prefix.len()) || !prefix.bytes().all(|byte| byte.is_ascii_hexdigit())
        {
            return Err(invalid("invalid weight SHA-256 prefix"));
        }
        let mut file = match File::open(file) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
            Err(error) => return Err(error.into()),
        };
        let mut sha = Sha256::new();
        let mut bytes = [0; 64 * 1024];
        loop {
            let count = file.read(&mut bytes)?;
            if count == 0 {
                break;
            }
            sha.update(&bytes[..count]);
        }
        Ok(digest_hex(&sha.finalize()).starts_with(&prefix.to_ascii_lowercase()))
    }

    /// Returns a verified cached checkpoint, downloading it when required.
    /// A failed download or hash comparison does not replace the cache entry.
    pub fn download(&self, cache_dir: impl AsRef<Path>) -> Result<PathBuf> {
        let cache_dir = cache_dir.as_ref();
        let file = self
            .url
            .rsplit('/')
            .next()
            .filter(|name| {
                !name.is_empty()
                    && !name.starts_with('.')
                    && name
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || b"._-".contains(&byte))
            })
            .ok_or_else(|| invalid("invalid weight URL filename"))?;
        let path = cache_dir.join(file);
        if self.verify(&path)? {
            return Ok(path);
        }
        fs::create_dir_all(cache_dir)?;
        let temp = tempfile::Builder::new().prefix(".weight-").tempdir_in(cache_dir)?;
        let candidate = temp.path().join(file);
        download_url(&self.url, &candidate, None)?;
        if !self.verify(&candidate)? {
            return Err(invalid(format!("SHA-256 mismatch for {}", self.url)));
        }
        fs::rename(candidate, &path)?;
        Ok(path)
    }

    pub fn load(
        &self,
        store: &nn::VarStore,
        cache_dir: impl AsRef<Path>,
    ) -> Result<WeightLoadReport> {
        if self.backend.is_some() {
            return Err(invalid(
                "packed weights require models::quantization and a TorchScript export",
            ));
        }
        load_state_dict_with(store, self.download(cache_dir)?, true, |name| {
            Some(canonical_weight_key(&self.model, name))
        })
    }

    /// Loads an official tensor-only checkpoint through a selected Python
    /// interpreter with PyTorch installed. This handles OrderedDict files
    /// that LibTorch's native state-dict reader cannot deserialize directly.
    pub fn load_with_python(
        &self,
        store: &nn::VarStore,
        cache_dir: impl AsRef<Path>,
        python: impl AsRef<Path>,
    ) -> Result<WeightLoadReport> {
        if self.backend.is_some() {
            return Err(invalid(
                "packed weights require models::quantization and a TorchScript export",
            ));
        }
        let cache_dir = cache_dir.as_ref();
        let checkpoint = self.download(cache_dir)?;
        let temp = tempfile::Builder::new().prefix(".state-dict-").tempdir_in(cache_dir)?;
        let converted = temp.path().join("weights.pt");
        convert_torchvision_state_dict(python, checkpoint, &converted)?;
        load_state_dict_with(store, converted, true, |name| {
            Some(canonical_weight_key(&self.model, name))
        })
    }
}

/// Converts a local PyTorch tensor checkpoint to a plain named-tensor archive.
/// The converter uses `torch.load(weights_only=True)`. No Python process is
/// needed to load the converted checkpoint or run the native model.
pub fn convert_torchvision_state_dict(
    python: impl AsRef<Path>,
    input: impl AsRef<Path>,
    output: impl AsRef<Path>,
) -> Result<()> {
    let output = output.as_ref();
    let parent =
        output.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let temporary = tempfile::Builder::new().prefix(".convert-").tempdir_in(parent)?;
    let candidate = temporary.path().join("weights.pt");
    let conversion = std::process::Command::new(python.as_ref())
        .args(["-I", "-c", include_str!("export_torchvision.py"), "state-dict"])
        .arg(input.as_ref())
        .arg(&candidate)
        .output()?;
    if !conversion.status.success() {
        return Err(RthError::FileFormat(format!(
            "checkpoint conversion exited with {}: {}",
            conversion.status,
            String::from_utf8_lossy(&conversion.stderr).trim()
        )));
    }
    fs::rename(candidate, output)?;
    Ok(())
}

fn as_size(size: &[i64]) -> Result<Size> {
    match size {
        [edge] => Ok(Size::short_edge(*edge)),
        [h, w] => Ok(Size::exact(*h, *w)),
        _ => Err(invalid("expected one or two resize dimensions")),
    }
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct WeightLoadReport {
    pub loaded: usize,
    pub missing: Vec<String>,
    /// Extra keys can include upstream buffers such as `num_batches_tracked`.
    pub unexpected: Vec<String>,
}

/// Loads named tensors from a checkpoint into an already constructed model.
/// All parameter names and shapes are checked before replacing any values.
pub fn load_state_dict(store: &nn::VarStore, file: impl AsRef<Path>) -> Result<WeightLoadReport> {
    load_state_dict_with(store, file, true, |name| Some(name.to_owned()))
}

/// Loads a state dict with optional remapping or filtering, preserving the
/// destination model's device and dtype.
pub fn load_state_dict_with(
    store: &nn::VarStore,
    file: impl AsRef<Path>,
    require_all: bool,
    map_name: impl Fn(&str) -> Option<String>,
) -> Result<WeightLoadReport> {
    load_named_tensors(store, read_state_dict(file.as_ref())?, require_all, map_name)
}

pub(super) fn read_state_dict(path: &Path) -> Result<Vec<(String, Tensor)>> {
    match path.extension().and_then(|extension| extension.to_str()) {
        Some("safetensors") => Tensor::read_safetensors(path),
        Some("pth" | "pt" | "bin") => Tensor::loadz_multi_with_device(path, Device::Cpu).map_err(|error| {
            error.context("load TorchVision state dict (tensor-only Python checkpoints can be converted with export_torchvision.py state-dict)")
        }),
        _ => Tensor::load_multi_with_device(path, Device::Cpu),
    }
}

// Older DenseNet releases stored names like denselayer1.norm.1.weight.
pub(super) fn canonical_weight_key(model: &str, key: &str) -> String {
    if model.starts_with("densenet") && key.contains(".denselayer") {
        if let Some((module, field)) = key.rsplit_once('.') {
            if let Some((prefix, index)) = module.rsplit_once('.') {
                if matches!(index, "1" | "2")
                    && matches!(prefix.rsplit('.').next(), Some("norm" | "relu" | "conv"))
                    && matches!(field, "weight" | "bias" | "running_mean" | "running_var")
                {
                    return format!("{prefix}{index}.{field}");
                }
            }
        }
    }
    key.to_owned()
}

/// Validates and copies a collection of pre-decoded checkpoint tensors.
pub fn load_named_tensors(
    store: &nn::VarStore,
    tensors: impl IntoIterator<Item = (String, Tensor)>,
    require_all: bool,
    map_name: impl Fn(&str) -> Option<String>,
) -> Result<WeightLoadReport> {
    let destination = store.variables();
    let mut seen = BTreeSet::new();
    let mut report = WeightLoadReport::default();
    let mut copies = Vec::new();
    for (source, value) in tensors {
        let Some(name) = map_name(&source) else { continue };
        if !seen.insert(name.clone()) {
            return Err(invalid(format!("multiple weights map to {name}")));
        }
        let Some(target) = destination.get(&name) else {
            report.unexpected.push(source);
            continue;
        };
        if target.size() != value.size() {
            return Err(RthError::Shape(format!(
                "weight {name} has shape {:?}, expected {:?}",
                value.size(),
                target.size()
            )));
        }
        copies.push((name, target.shallow_clone(), value));
    }
    report.missing = destination.keys().filter(|name| !seen.contains(*name)).cloned().collect();
    report.missing.sort_unstable();
    report.unexpected.sort_unstable();
    if require_all && !report.missing.is_empty() {
        return Err(invalid(format!("missing model weights: {}", report.missing.join(", "))));
    }
    let _guard = rth::no_grad_guard();
    let copies = copies
        .into_iter()
        .map(|(name, target, value)| {
            let convert = || value.f_to_device(target.f_device()?)?.f_to_kind(target.f_kind()?);
            let value =
                convert().map_err(|err| err.context(format!("prepare model weight {name:?}")))?;
            Ok((name, target, value))
        })
        .collect::<Result<Vec<_>>>()?;
    for (name, mut target, value) in copies {
        target.f_copy_(&value).map_err(|err| err.context(format!("copy model weight {name:?}")))?;
        report.loaded += 1;
    }
    Ok(report)
}

fn invalid(message: impl Into<String>) -> RthError {
    io::Error::new(io::ErrorKind::InvalidInput, message.into()).into()
}
