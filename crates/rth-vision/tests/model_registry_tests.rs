use std::fs;

use rth::{
    Device, Kind, Result, Tensor,
    nn::{self, Init, ModuleT},
};
use rth_vision::models::{
    self, ModelConfig, ModelTask, VisionModel,
    feature_extraction::{FeatureSource, NamedSequential, create_feature_extractor},
    weights::{self, WeightPreprocessing},
};

#[test]
fn catalog_resolves_versions_labels_and_weight_presets() -> Result<()> {
    let weights = models::get_weight("resnet50", "DEFAULT")?;
    assert_eq!(weights.version, "IMAGENET1K_V2");
    assert_eq!(
        models::get_weight_by_name("ResNet50_Weights.IMAGENET1K_V1")?.version,
        "IMAGENET1K_V1"
    );
    assert_eq!(weights.categories().len(), 1000);
    assert_eq!(weights.categories()[0], "tench");
    assert_eq!(weights.sha256_prefix, "11ad3fa6");
    assert!(weights.recipe.as_ref().is_some_and(|url| url.starts_with("https://")));
    let WeightPreprocessing::Classification(preset) = weights.preprocessing()? else {
        panic!("wrong preset for ResNet-50");
    };
    assert_eq!(preset.resize_size, rth_vision::transforms::Size::short_edge(232));
    assert_eq!(preset.crop_size, [224, 224]);

    let catalog = weights::weight_catalog();
    assert_eq!(catalog.torchvision_version, "0.28.0");
    assert_eq!(
        catalog.weights.iter().filter(|entry| entry.backend.is_some() && entry.is_default).count(),
        12
    );
    for entry in &catalog.weights {
        assert!(
            entry.preprocessing().is_ok(),
            "invalid preset for {} {}",
            entry.model,
            entry.version
        );
    }
    assert!(models::get_weight("resnet50", "UNKNOWN").is_err());
    assert!(models::quantization::get_model_weights("resnet50", "DEFAULT").is_err());
    assert_eq!(
        models::quantization::get_model_weights("quantized_mobilenet_v2", "DEFAULT")?.sha256_prefix,
        "a9225f174880dcd1a662adaa01ea71b06b6a78822d3a4a5a4bd2d4ee5709a8da",
    );
    let native = models::list_models(None);
    for entry in catalog.weights.iter().filter(|entry| entry.is_default && entry.backend.is_none())
    {
        assert!(
            native.contains(&entry.model.as_str()),
            "missing native builder for {}",
            entry.model
        );
    }
    assert_eq!(models::quantization::list_models().count(), 12);
    Ok(())
}

#[test]
fn cache_reuses_only_a_weight_file_with_matching_hash() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let path = folder.path().join("test-weights.pth");
    fs::write(&path, b"checkpoint")?;
    let mut weight = models::get_weight("resnet18", "DEFAULT")?.clone();
    weight.url = "https://unused.invalid/test-weights.pth".to_owned();
    weight.sha256_prefix =
        "47320987f9a49d5b00119b960f247a956773f57543982b8bfcb6da5bb3afd9ef".into();
    assert!(weight.verify(&path)?);
    assert_eq!(weight.download(folder.path())?, path);
    fs::write(&path, b"corrupted checkpoint")?;
    assert!(!weight.verify(&path)?);
    Ok(())
}

#[test]
fn state_loading_validates_names_and_shapes_before_copying() -> Result<()> {
    let folder = tempfile::tempdir()?;
    let file = folder.path().join("model.safetensors");
    let store = nn::VarStore::new(Device::Cpu);
    let weight = store.root().var("weight", &[2, 2], Init::Const(7.0));
    let bias = store.root().var("bias", &[2], Init::Const(9.0));
    Tensor::write_safetensors(
        &[
            ("module.weight", Tensor::ones([2, 2], rth::kind::DOUBLE_CPU)),
            ("module.bias", Tensor::zeros([1], rth::kind::DOUBLE_CPU)),
        ],
        &file,
    )?;
    let unprefix = |name: &str| name.strip_prefix("module.").map(str::to_owned);
    assert!(weights::load_state_dict_with(&store, &file, true, unprefix).is_err());
    assert_eq!(weight.sum(None).double_value(&[]), 28.0);
    assert_eq!(bias.sum(None).double_value(&[]), 18.0);

    Tensor::write_safetensors(
        &[
            ("module.weight", Tensor::ones([2, 2], rth::kind::DOUBLE_CPU)),
            ("module.bias", Tensor::zeros([2], rth::kind::DOUBLE_CPU)),
            ("module.num_batches_tracked", Tensor::from(1i64)),
        ],
        &file,
    )?;
    let report = weights::load_state_dict_with(&store, &file, true, unprefix)?;
    assert_eq!(report.loaded, 2);
    assert_eq!(report.unexpected, ["module.num_batches_tracked"]);
    assert_eq!(weight.kind(), Kind::Float);
    assert_eq!(weight.sum(None).double_value(&[]), 4.0);
    assert_eq!(bias.sum(None).double_value(&[]), 0.0);
    Ok(())
}

#[test]
fn named_features_preserve_alias_order_and_gradients() -> Result<()> {
    let model = NamedSequential::new()
        .with_stage("double", nn::func(|x| x * 2))?
        .with_stage("square", nn::func(|x| x * x))?;
    let extractor = create_feature_extractor(model, [("square", "out"), ("double", "early")])?;
    let input = Tensor::from_slice(&[1.0f32, 2.0]).set_requires_grad(true);
    let output = extractor.forward_t(&input, true)?;
    assert_eq!(output[0].0, "out");
    assert_eq!(Vec::<f32>::try_from(&output[0].1)?, [4.0, 16.0]);
    assert_eq!(output[1].0, "early");
    assert_eq!(Vec::<f32>::try_from(&output[1].1)?, [2.0, 4.0]);
    output[0].1.sum(None).backward();
    assert_eq!(Vec::<f32>::try_from(input.grad())?, [8.0, 16.0]);
    assert!(create_feature_extractor(extractor.model, [("absent", "out")]).is_err());
    Ok(())
}

#[test]
fn native_registry_builds_models_and_exposes_resnet_stages() -> Result<()> {
    let classified = models::list_models(Some(ModelTask::ImageClassification));
    assert!(classified.contains(&"resnet18") && classified.contains(&"convnext_tiny"));
    assert!(models::list_models(Some(ModelTask::VideoClassification)).contains(&"mvit_v2_s"));
    assert!(models::list_models(Some(ModelTask::Detection)).contains(&"fasterrcnn_resnet50_fpn"));
    let store = nn::VarStore::new(Device::Cpu);
    let config = ModelConfig { num_classes: Some(3), ..Default::default() };
    let model = models::get_model("ResNet18", &(&store.root() / "registered"), config)?;
    let VisionModel::ImageClassification(model) = model else { panic!("wrong model task") };
    let named = models::resnet::resnet18_with_features(&(&store.root() / "named"), Some(3));
    assert!(named.feature_nodes().contains(&"layer4".to_string()));
    let extractor = create_feature_extractor(named, [("layer2", "stride8"), ("fc", "logits")])?;
    let input = Tensor::ones([1, 3, 32, 32], rth::kind::FLOAT_CPU);
    let _guard = rth::no_grad_guard();
    let result = extractor.forward_t(&input, false)?;
    assert_eq!(result[0].1.size(), [1, 128, 4, 4]);
    assert_eq!(result[1].1.size(), [1, 3]);
    assert!(result[1].1.equal(&extractor.model.forward_t(&input, false)));
    assert_eq!(model.forward_t(&input, false).size(), [1, 3]);
    assert!(models::get_model_entry("missing_model").is_err());
    Ok(())
}

#[test]
fn dinov2_uses_stored_positions_and_captures_named_tokens() -> Result<()> {
    let store = nn::VarStore::new(Device::Cpu);
    let model = models::dinov2::DinoVisionTransformer::new(&store.root(), 2, 24, 4);
    let mut pos = store.variables().remove("pos_embed").unwrap();
    let _ = rth::no_grad(|| pos.f_fill_(0.25))?;
    let patch_count = pos.size()[1] - 1;
    let side = (patch_count as f64).sqrt() as i64 * 14;
    let tokens = Tensor::zeros(pos.size(), rth::kind::FLOAT_CPU);
    assert!(model.interpolate_pos_encoding(&tokens, side, side).equal(&pos));
    let extractor =
        create_feature_extractor(model, [("blocks.0", "tokens"), ("features", "last")])?;
    let x = Tensor::zeros([1, 3, 28, 28], rth::kind::FLOAT_CPU);
    let output = extractor.forward_t(&x, false)?;
    assert_eq!(output[0].1.size(), [1, 5, 24]);
    assert_eq!(output[1].1.size(), [1, 48]);
    Ok(())
}
