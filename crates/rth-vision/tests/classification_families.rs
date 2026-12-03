use rth::nn::{self, ModuleT};
use rth::{Device, Tensor};
use rth_vision::models::{
    alexnet, convnext, densenet, efficientnet, googlenet, inception, maxvit, mnasnet, mobilenet,
    regnet, resnet, shufflenetv2, squeezenet, swin_transformer, vision_transformer,
};

/// Hash the sorted state-dict names and shapes, excluding PyTorch's
/// unused num_batches_tracked batch-norm buffers.
fn state_signature(store: &nn::VarStore) -> (usize, u64) {
    let entries: std::collections::BTreeMap<_, _> = store.variables().into_iter().collect();
    let mut hash = 0xcbf29ce484222325u64;
    for (key, val) in &entries {
        let shape = val.size().iter().map(ToString::to_string).collect::<Vec<_>>().join(",");
        for byte in format!("{key}:{shape}\n").bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }
    (entries.len(), hash)
}

fn check(
    size: i64,
    signature: (usize, u64),
    expected: [f32; 4],
    make: impl FnOnce(&nn::Path<'_>) -> Box<dyn ModuleT>,
) {
    let store = nn::VarStore::new(Device::Cpu);
    let model = make(&store.root());
    assert_eq!(state_signature(&store), signature);
    rth::no_grad(|| {
        for (name, param) in store.variables() {
            if !param.requires_grad() {
                continue;
            }
            let shape = param.size();
            let shift = name.bytes().map(i64::from).sum::<i64>() % 17;
            let scale = if shape.len() > 1 {
                0.03 / (shape.iter().skip(1).product::<i64>() as f64).sqrt()
            } else {
                0.01
            };
            let offset = if shape.len() == 1 && name.ends_with(".weight") { 1.0 } else { 0.0 };
            let flat = param.reshape([-1]);
            for start in (0..param.numel() as i64).step_by(2_000_000) {
                let end = (start + 2_000_000).min(param.numel() as i64);
                let data = (Tensor::arange_start(start, end, rth::kind::FLOAT_CPU) + shift)
                    .remainder(23.0)
                    - 11.0;
                flat.narrow(0, start, end - start).copy_(&(data * scale + offset));
            }
        }
        let input =
            ((Tensor::arange(3 * size * size, rth::kind::FLOAT_CPU).remainder(53.0) - 26.0) / 53.0)
                .view([1, 3, size, size]);
        let output = model.forward_t(&input, false);
        let expected = Tensor::from_slice(&expected).view([1, 4]);
        assert!(
            output.allclose(&expected, 2e-4, 2e-5, false),
            "actual {:?}, expected {:?}",
            Vec::<f32>::try_from(output.reshape([-1])).unwrap(),
            Vec::<f32>::try_from(expected.reshape([-1])).unwrap()
        );
    });
}

macro_rules! fixture {
    ($name:ident,$size:literal,$signature:expr,$expected:expr,$builder:expr) => {
        #[test]
        fn $name() {
            check($size, $signature, $expected, |p| Box::new($builder(p)));
        }
    };
}

// Reference outputs and signatures are from torchvision 0.28, with
// deterministic parameter values instead of a checkpoint download.
fixture!(
    vit,
    32,
    (32, 0x52dcd7b5e899ca67),
    [-0.10219716, -0.5547654, 0.8807208, -0.34755185],
    |p| vision_transformer::VisionTransformer::new(
        p,
        vision_transformer::VisionTransformerConfig {
            image_size: 32,
            patch_size: 8,
            layers: 2,
            heads: 4,
            hidden_dim: 32,
            mlp_dim: 64,
            dropout: 0.0,
            attention_dropout: 0.0,
            representation_size: None,
            num_classes: 4,
        }
    )
);
fixture!(
    convnext,
    32,
    (56, 0xa76a4cf090d1bb6f),
    [-0.25637615, 0.025193654, 0.000291612, -0.006900646],
    |p| convnext::convnext(p, [8, 16, 32, 64], [1; 4], 0.1, 4)
);
fn swin_config(v2: bool) -> swin_transformer::SwinConfig {
    swin_transformer::SwinConfig {
        widths: 8,
        depths: [2, 2, 1, 1],
        heads: [1, 2, 4, 8],
        patch: 4,
        window: 4,
        stochastic_depth: 0.1,
        dropout: 0.0,
        attention_dropout: 0.0,
        v2,
    }
}
fixture!(
    swin,
    68,
    (101, 0xc7810603595dda38),
    [-0.06483920, 0.23420486, -0.15707028, -0.5741574],
    |p| swin_transformer::swin_transformer(p, swin_config(false), 4)
);
fixture!(
    swin_v2,
    68,
    (125, 0xc7a5f9de21c11e92),
    [0.02235223, 0.22938317, -0.061638728, -0.49120754],
    |p| swin_transformer::swin_transformer(p, swin_config(true), 4)
);
fixture!(
    maxvit,
    64,
    (212, 0x78d60362062427d3),
    [-0.011278469, 0.015930817, -0.07413833, 0.0418778],
    |p| maxvit::maxvit(
        p,
        maxvit::MaxVitConfig {
            stem_channels: 8,
            block_channels: [8, 16, 24, 32],
            block_layers: [1; 4],
            partition_size: 2,
            head_dim: 4,
            ..Default::default()
        },
        4
    )
);
fixture!(
    shufflenet,
    64,
    (282, 0x5f3beae0cfb19f8d),
    [0.18190695, -0.011530172, 0.13489491, 0.03662668],
    |p| shufflenetv2::shufflenet_v2_x0_5(p, 4)
);
fixture!(
    mobilenet_v3,
    64,
    (210, 0x8e2b2575f5090c9b),
    [-0.3048678, 0.11202961, -0.26061642, 0.11983285],
    |p| mobilenet::mobilenet_v3_small(p, 4)
);
fixture!(
    efficientnet_v2,
    64,
    (672, 0x27624c7482ce2e0c),
    [-0.4495759, 0.34158903, 0.42001057, 0.36825407],
    |p| efficientnet::efficientnet_v2_s(p, 4)
);
fixture!(
    googlenet,
    64,
    (287, 0xcf545215ba6fd003),
    [-0.014680646, 0.11447827, 0.010073289, 0.11829613],
    |p| googlenet::googlenet(p, 4)
);
fixture!(
    mnasnet,
    64,
    (262, 0xc9f6fb9a9194e6b8),
    [0.037858404, 0.039538786, -0.34077966, 0.16133659],
    |p| mnasnet::mnasnet0_5(p, 4)
);
fixture!(
    regnet,
    64,
    (331, 0x45a59ab97cd0bd52),
    [-0.27209777, 0.05964457, 0.44131404, 0.82250756],
    |p| regnet::regnet_y_400mf(p, 4)
);
fixture!(
    resnext,
    32,
    (267, 0x33d451f7c30923a4),
    [-0.44175994, -0.7931283, -0.9925694, -1.1998949],
    |p| resnet::resnext50_32x4d(p, 4)
);

fixture!(
    efficientnet_b0,
    64,
    (311, 0x9eabc48e88d359ae),
    [-0.28818807, 0.08993225, -0.03044241, -0.2637658],
    |p| efficientnet::efficientnet_b0(p, 4)
);
fixture!(
    efficientnet_b5,
    64,
    (738, 0xa2005d2dd7aba443),
    [0.27491012, -0.36747938, -0.37469095, -0.059994984],
    |p| efficientnet::efficientnet_b5(p, 4)
);

#[test]
fn googlenet_training_returns_auxiliary_predictions() {
    let store = nn::VarStore::new(Device::Cpu);
    let model = googlenet::GoogLeNet::new(&store.root(), 4, true, false);
    let x = Tensor::ones([2, 3, 64, 64], rth::kind::FLOAT_CPU);
    let output = model.forward_with_aux(&x, true);
    let aux1 = output.aux_logits1.unwrap();
    let aux2 = output.aux_logits2.unwrap();
    assert_eq!(output.logits.size(), [2, 4]);
    assert_eq!(aux1.size(), [2, 4]);
    assert_eq!(aux2.size(), [2, 4]);
    (output.logits.sum(None) + aux1.sum(None) + aux2.sum(None)).backward();
    let weights = store.variables();
    for key in ["aux1.fc2.weight", "aux2.fc2.weight", "fc.weight"] {
        assert!(weights[key].grad().defined());
    }
    assert!(model.forward_with_aux(&x, false).aux_logits1.is_none());
}

fixture!(
    alexnet,
    80,
    (16, 0xb34dea5bd3e49236),
    [-0.32064855, 0.06983901, 0.4603263, 0.8508136],
    |p| alexnet::torchvision_alexnet(p, 4)
);
fixture!(
    densenet121,
    64,
    (606, 0xcdcfb5bd2f63effb),
    [-0.07369198, 0.01324510, -0.01677904, 0.03000627],
    |p| densenet::torchvision_densenet121(p, 4)
);
fixture!(
    inception_v3,
    80,
    (484, 0x0bff91defacf7250),
    [-0.003797978, 0.001670633, 0.011058908, 0.025951069],
    |p| inception::inception_v3(p, 4)
);
fixture!(
    mobilenet_v2,
    64,
    (262, 0xc997dc574fdf5e09),
    [-0.12708065, 0.27211547, -0.17559966, -0.15429503],
    |p| mobilenet::v2(p, 4)
);
fixture!(
    resnet18,
    64,
    (102, 0x4839c45ddfc0b1f2),
    [0.23629227, -0.20112979, -0.07057311, 0.28987116],
    |p| resnet::resnet18(p, 4)
);
fixture!(squeezenet1_1, 64, (52, 0x36daa64abe7cffe8), [0.0, 0.0, 0.0, 0.059235528], |p| {
    squeezenet::v1_1(p, 4)
});

#[test]
#[ignore = "the dense VGG classifier allocates upwards of 500 MiB"]
fn vgg11() {
    check(64, (22, 0xd37eb0a2b5db06ab), [0.25842014, 0.68298316, 0.8574088, -0.25116038], |p| {
        Box::new(rth_vision::models::vgg::vgg11(p, 4))
    });
}
