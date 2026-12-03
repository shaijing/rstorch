//! Construct a native model from versioned, verified torchvision weights.

use std::io;
use std::path::Path;

use rth::{nn, Device, Result, RthError, Tensor};

use super::registry::{get_model_entry, ModelConfig, VisionModel};
use super::weights::{
    canonical_weight_key, convert_torchvision_state_dict, get_weight, load_named_tensors,
    read_state_dict, ModelWeights, WeightLoadReport,
};

pub struct PretrainedModel {
    pub model: VisionModel,
    pub var_store: nn::VarStore,
    pub weights: &'static ModelWeights,
    pub report: WeightLoadReport,
}

/// Downloads or reuses verified weights and constructs an initialized model.
/// Supply a Python executable with PyTorch for checkpoints stored as Python
/// OrderedDict archives. The resulting model runs entirely in Rust/LibTorch.
pub fn get_pretrained_model(
    name: &str,
    version: &str,
    cache_dir: impl AsRef<Path>,
    device: Device,
    python: Option<&Path>,
) -> Result<PretrainedModel> {
    let entry = get_model_entry(name)?;
    let weights = get_weight(entry.name, version)?;
    let cache = cache_dir.as_ref();
    let path = weights.download(cache)?;
    let tensors = match read_state_dict(&path) {
        Ok(tensors) => tensors,
        Err(error) => {
            let Some(python) = python else { return Err(error) };
            let temp = tempfile::Builder::new().prefix(".state-dict-").tempdir_in(cache)?;
            let converted = temp.path().join("weights.pt");
            convert_torchvision_state_dict(python, &path, &converted)?;
            read_state_dict(&converted)?
        }
    };
    let store = nn::VarStore::new(device);
    let classes = weights.categories().len();
    let mut config = ModelConfig {
        num_classes: (classes > 0).then_some(classes as i64),
        auxiliary: tensors.iter().any(|(key, _)| key.starts_with("aux_classifier.")),
        ..ModelConfig::default()
    };
    if weights.model == "keypointrcnn_resnet50_fpn" {
        const KPS_BIAS: &str = "roi_heads.keypoint_predictor.kps_score_lowres.bias";
        if let Some(bias) = tensor(&tensors, KPS_BIAS) {
            config.num_keypoints = bias.size()[0];
        }
    }
    let model = match configured_model(&store.root(), weights, &tensors, config)? {
        Some(model) => model,
        None => entry.build(&store.root(), config)?,
    };
    let report = load_named_tensors(&store, tensors, true, |name| {
        Some(canonical_weight_key(&weights.model, name))
    })?;
    Ok(PretrainedModel { model, var_store: store, weights, report })
}

fn configured_model(
    path: &nn::Path<'_>,
    weights: &ModelWeights,
    tensors: &[(String, Tensor)],
    config: ModelConfig,
) -> Result<Option<VisionModel>> {
    let num_classes = config.num_classes.unwrap_or(1000);
    let alpha = match weights.model.as_str() {
        "mnasnet0_5" => Some(0.5),
        "mnasnet0_75" => Some(0.75),
        "mnasnet1_0" => Some(1.0),
        "mnasnet1_3" => Some(1.3),
        _ => None,
    };
    if let Some(alpha) = alpha {
        let stem = tensor(tensors, "layers.0.weight")
            .ok_or_else(|| invalid("MNASNet checkpoint is missing layers.0.weight"))?;
        let width =
            stem.size().first().copied().ok_or_else(|| invalid("invalid MNASNet stem weight"))?;
        let legacy = width == 32 && alpha != 1.0;
        let model = super::mnasnet::mnasnet(path, alpha, num_classes, legacy);
        return Ok(Some(VisionModel::ImageClassification(Box::new(model))));
    }
    if let Some(mut vit) = super::vision_transformer::vit_config(&weights.model, num_classes, 224) {
        let position = tensor(tensors, "encoder.pos_embedding")
            .ok_or_else(|| invalid("ViT checkpoint is missing encoder.pos_embedding"))?;
        let position_size = position.size();
        let [1, tokens, hidden] = position_size.as_slice() else {
            return Err(invalid("invalid ViT positional embedding shape"));
        };
        let grid = ((*tokens - 1).max(0) as f64).sqrt() as i64;
        if grid <= 0 || grid * grid + 1 != *tokens || *hidden != vit.hidden_dim {
            return Err(invalid("ViT positional embeddings must describe a square grid"));
        }
        vit.image_size =
            grid.checked_mul(vit.patch_size).ok_or_else(|| invalid("ViT patch grid overflow"))?;
        vit.representation_size = tensor(tensors, "heads.pre_logits.weight")
            .and_then(|weight| weight.size().first().copied());
        let model = super::vision_transformer::VisionTransformer::new(path, vit);
        return Ok(Some(VisionModel::ImageClassification(Box::new(model))));
    }
    Ok(None)
}

fn tensor<'a>(tensors: &'a [(String, Tensor)], name: &str) -> Option<&'a Tensor> {
    tensors.iter().find(|(key, _)| key == name).map(|(_, value)| value)
}

fn invalid(message: &str) -> RthError {
    io::Error::new(io::ErrorKind::InvalidData, message).into()
}
