use rth::{Device, Kind, Tensor, nn, nn::ModuleT, no_grad};
use rth_vision::{
    models::{detection as det, segmentation as seg},
    tv_tensors::{BoundingBoxes, BoxFormat, Image, KeyPoints, Mask, Sample},
};

fn image() -> Tensor {
    Tensor::zeros([3, 64, 64], (Kind::Float, Device::Cpu))
}

fn target(extra: bool) -> rth::Result<Sample> {
    let boxes = BoundingBoxes::new(
        Tensor::from_slice(&[12f32, 10., 37., 41.]).view([1, 4]),
        BoxFormat::Xyxy,
        [64, 64],
    )?;
    let mut target = Sample::new(Image::new(image())?)
        .with_boxes(boxes)?
        .with_labels(Tensor::from_slice(&[1i64]))?;
    if extra {
        target = target
            .with_masks(Mask::new(Tensor::ones([1, 64, 64], (Kind::Uint8, Device::Cpu)))?)?
            .with_keypoints(KeyPoints::new(
                Tensor::from_slice(&[15f32, 14., 24., 30.]).view([1, 2, 2]),
                [64, 64],
            )?)?
            .with_visibility(Tensor::from_slice(&[2i64, 1]).view([1, 2]))?;
    }
    Ok(target)
}

fn tiny() -> det::FasterRcnnConfig {
    let mut cfg = det::FasterRcnnConfig::new(3);
    cfg.transform.min_size = 64;
    cfg.transform.max_size = 64;
    cfg.rpn.pre_nms_eval = 20;
    cfg.rpn.post_nms_eval = 8;
    cfg.rpn.pre_nms_train = 20;
    cfg.rpn.post_nms_train = 8;
    cfg.detections_per_image = 3;
    cfg.score_threshold = 0.;
    cfg.frozen_batch_norm = true;
    cfg
}

#[test]
fn detection_preprocessor_and_anchor_order() -> rth::Result<()> {
    let mut cfg = det::DetectionTransform {
        min_size: 8,
        max_size: 12,
        size_divisible: 4,
        ..Default::default()
    };
    cfg.mean = [0.; 3];
    cfg.std = [1.; 3];
    let rgb = Tensor::ones([3, 3, 6], (Kind::Float, Device::Cpu));
    let batch = cfg.forward(&[rgb])?;
    assert_eq!(batch.sizes, [[6, 12]]);
    assert_eq!(batch.original_sizes, [[3, 6]]);
    assert_eq!(batch.tensors.size(), [1, 3, 8, 12]);
    assert_eq!(batch.tensors.double_value(&[0, 0, 7, 0]), 0.);
    let feature = Tensor::zeros([1, 2, 2, 3], (Kind::Float, Device::Cpu));
    let anchors = det::AnchorGenerator::new(vec![vec![4.]], vec![vec![1.]])?
        .grid_anchors([8, 12], &[&feature])?;
    assert_eq!(
        Vec::<f32>::try_from(anchors[0].view([-1]))?,
        [
            -2., -2., 2., 2., 2., -2., 6., 2., 6., -2., 10., 2., -2., 2., 2., 6., 2., 2., 6., 6.,
            6., 2., 10., 6.
        ]
    );
    Ok(())
}

#[test]
fn faster_rcnn_trains_and_preserves_detection_contract() -> rth::Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    let model = det::FasterRcnn::new(&vs.root(), tiny())?;
    let result = no_grad(|| model.predict(&[image()]))?;
    assert_eq!(result.len(), 1);
    let output = &result[0];
    assert_eq!(output.boxes.size()[1], 4);
    assert!(output.boxes.size()[0] <= 3);
    assert_eq!(output.labels.kind(), Kind::Int64);
    assert_eq!(output.scores.size(), output.labels.size());
    let loss = model.train(&[target(false)?])?.total();
    assert_eq!(loss.isfinite().int64_value(&[]), 1);
    loss.backward();
    assert!(vs.variables()["roi_heads.box_predictor.cls_score.weight"].grad().defined());
    Ok(())
}

#[test]
fn mask_and_keypoint_training_use_their_targets() -> rth::Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    let model = det::maskrcnn_resnet50_fpn_with_config(&vs.root(), tiny())?;
    let loss = model.train(&[target(true)?])?.loss_mask.unwrap();
    assert_eq!(loss.isfinite().int64_value(&[]), 1);
    drop(loss);
    let result = no_grad(|| model.predict(&[image()]))?;
    assert_eq!(result[0].masks.as_ref().unwrap().size()[1..], [1, 64, 64]);
    drop(model);
    drop(vs);
    let vs = nn::VarStore::new(Device::Cpu);
    let model = det::keypointrcnn_resnet50_fpn_with_config(&vs.root(), tiny(), 2)?;
    let loss = model.train(&[target(true)?])?.loss_keypoint.unwrap();
    assert_eq!(loss.isfinite().int64_value(&[]), 1);
    drop(loss);
    let result = no_grad(|| model.predict(&[image()]))?;
    assert_eq!(result[0].keypoints.as_ref().unwrap().size()[1..], [2, 3]);
    Ok(())
}

#[test]
fn dense_detectors_run_focal_regression_and_centerness_losses() -> rth::Result<()> {
    for architecture in [
        det::DenseArchitecture::RetinaNet,
        det::DenseArchitecture::RetinaNetV2,
        det::DenseArchitecture::Fcos,
    ] {
        let vs = nn::VarStore::new(Device::Cpu);
        let mut cfg = match architecture {
            det::DenseArchitecture::RetinaNet | det::DenseArchitecture::RetinaNetV2 => {
                det::DenseConfig::retinanet(3)
            }
            det::DenseArchitecture::Fcos => det::DenseConfig::fcos(3),
        };
        cfg.frozen_batch_norm = true;
        cfg.transform.min_size = 64;
        cfg.transform.max_size = 64;
        cfg.detections_per_image = 4;
        cfg.topk_per_level = 12;
        let model = det::DenseDetector::new(&vs.root(), architecture, cfg)?;
        let output = no_grad(|| model.predict(&[image()]))?;
        assert_eq!(output[0].boxes.size()[1], 4);
        let losses = model.train(&[target(false)?])?;
        assert_eq!(losses.bbox_ctrness.is_some(), architecture == det::DenseArchitecture::Fcos);
        let loss = losses.total();
        assert_eq!(loss.isfinite().int64_value(&[]), 1);
        loss.backward();
        assert!(vs.variables()["head.classification_head.cls_logits.weight"].grad().defined());
    }
    Ok(())
}

#[test]
fn ssd_families_use_six_feature_levels_and_checkpoint_paths() -> rth::Result<()> {
    for architecture in [det::SsdArchitecture::Ssd300, det::SsdArchitecture::SsdLite320] {
        let vs = nn::VarStore::new(Device::Cpu);
        let mut cfg = det::SsdConfig::new(2);
        cfg.topk_per_class = 8;
        cfg.detections_per_image = 4;
        let model = det::Ssd::new(&vs.root(), architecture, cfg)?;
        let results = no_grad(|| model.predict(&[image()]))?;
        assert_eq!(results[0].boxes.size()[1], 4);
        assert!(results[0].boxes.size()[0] <= 4);
        let keys = vs.variables();
        let key = match architecture {
            det::SsdArchitecture::Ssd300 => "head.classification_head.module_list.5.weight",
            det::SsdArchitecture::SsdLite320 => "head.classification_head.module_list.5.1.weight",
        };
        assert!(keys.contains_key(key));
    }
    Ok(())
}

#[test]
fn semantic_segmentation_outputs_and_ignore_index() -> rth::Result<()> {
    let input = image().unsqueeze(0);
    let vs = nn::VarStore::new(Device::Cpu);
    let model = seg::fcn_resnet50(&vs.root(), 3, true)?;
    for (_, mut var) in vs.variables() {
        if var.requires_grad() {
            no_grad(|| {
                let _ = var.fill_(0.);
            });
        }
    }
    let out = no_grad(|| model.forward_outputs(&input, false));
    assert_eq!(out.out.size(), [1, 3, 64, 64]);
    assert_eq!(out.aux.as_ref().unwrap().size(), out.out.size());
    let mask = Tensor::zeros([1, 64, 64], (Kind::Int64, Device::Cpu));
    let _ = mask.narrow(1, 0, 4).fill_(255);
    assert!(
        (seg::segmentation_loss(&out, &mask)?.double_value(&[]) - 1.5 * (3f64).ln()).abs() < 1e-5
    );
    drop(model);
    drop(vs);
    let vs = nn::VarStore::new(Device::Cpu);
    let model = seg::deeplabv3_resnet50(&vs.root(), 3, false)?;
    assert_eq!(no_grad(|| model.forward_t(&input, false)).size(), [1, 3, 64, 64]);
    let vs = nn::VarStore::new(Device::Cpu);
    let model = seg::lraspp_mobilenet_v3_large(&vs.root(), 3)?;
    assert_eq!(no_grad(|| model.forward_t(&input, false)).size(), [1, 3, 64, 64]);
    let vs = nn::VarStore::new(Device::Cpu);
    let model = seg::deeplabv3_mobilenet_v3_large(&vs.root(), 3, true)?;
    assert_eq!(
        no_grad(|| model.forward_outputs(&input, false)).aux.unwrap().size(),
        [1, 3, 64, 64]
    );
    Ok(())
}

#[test]
fn torchvision_028_checkpoint_keys_and_shapes_match() -> rth::Result<()> {
    // Digests of sorted torchvision state_dict entries, excluding BatchNorm counters.
    fn check<T>(
        name: &str,
        n: usize,
        expected: u64,
        build: impl FnOnce(&nn::Path) -> rth::Result<T>,
    ) -> rth::Result<()> {
        let vs = nn::VarStore::new(Device::Cpu);
        let _model = build(&vs.root())?;
        let entries: std::collections::BTreeMap<_, _> = vs.variables().into_iter().collect();
        assert_eq!(entries.len(), n, "{name} state_dict entry count");
        let mut hash = 14695981039346656037u64;
        for (name, var) in entries {
            let dims: String = var.size().iter().map(|d| format!("{d},")).collect();
            for byte in format!("{name}:{dims}\n").bytes() {
                hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
            }
        }
        assert_eq!(hash, expected, "{name} keys and shapes mismatch ({hash:#018x})");
        Ok(())
    }

    check("fcn_resnet50", 279, 0xf9c2a830c38c7e1f, |p| seg::fcn_resnet50(p, 3, true))?;
    check("fcn_resnet101", 534, 0x81195d4578a9ffc1, |p| seg::fcn_resnet101(p, 3, true))?;
    check("deeplabv3_resnet50", 309, 0xa1bec29ea466ee75, |p| seg::deeplabv3_resnet50(p, 3, true))?;
    check("deeplabv3_resnet101", 564, 0x1d1f7c3f40ff1a3f, |p| {
        seg::deeplabv3_resnet101(p, 3, true)
    })?;
    check("deeplabv3_mobilenet_v3_large", 306, 0x06101cd55b24e8b4, |p| {
        seg::deeplabv3_mobilenet_v3_large(p, 3, true)
    })?;
    check("lraspp_mobilenet_v3_large", 272, 0x5f558644b941ddd8, |p| {
        seg::lraspp_mobilenet_v3_large(p, 3)
    })?;
    check("fasterrcnn_resnet50_fpn", 295, 0xc91e2c86db6e9eea, |p| {
        det::fasterrcnn_resnet50_fpn(p, 3)
    })?;
    check("maskrcnn_resnet50_fpn", 307, 0x3d8df1d0f765dc8e, |p| det::maskrcnn_resnet50_fpn(p, 3))?;
    check("keypointrcnn_resnet50_fpn", 313, 0xfda89bf24c28567a, |p| {
        det::keypointrcnn_resnet50_fpn(p, 3, 2)
    })?;
    check("retinanet_resnet50_fpn", 301, 0x8421f42da4cf252d, |p| {
        det::retinanet_resnet50_fpn(p, 3)
    })?;
    check("fcos_resnet50_fpn", 319, 0x7a10ce86b36b8617, |p| det::fcos_resnet50_fpn(p, 3))?;
    check("ssd300_vgg16", 71, 0x907d9bf89635fc08, |p| det::ssd300_vgg16(p, 3))?;
    check("ssdlite320_mobilenet_v3_large", 406, 0xefc60690e9eee789, |p| {
        det::ssdlite320_mobilenet_v3_large(p, 3)
    })?;
    check("fasterrcnn_resnet50_fpn_v2", 339, 0xa0dcb3c566aeae84, |p| {
        det::fasterrcnn_resnet50_fpn_v2(p, 3)
    })?;
    check("maskrcnn_resnet50_fpn_v2", 363, 0xefcd94290bcd5d98, |p| {
        det::maskrcnn_resnet50_fpn_v2(p, 3)
    })?;
    check("retinanet_resnet50_fpn_v2", 309, 0x4926542d1e730516, |p| {
        det::retinanet_resnet50_fpn_v2(p, 3)
    })?;
    check("fasterrcnn_mobilenet_v3_large_fpn", 284, 0x0bfb1434efb39b17, |p| {
        det::fasterrcnn_mobilenet_v3_large_fpn(p, 3)
    })?;
    check("fasterrcnn_mobilenet_v3_large_320_fpn", 284, 0x0bfb1434efb39b17, |p| {
        det::fasterrcnn_mobilenet_v3_large_320_fpn(p, 3)
    })?;
    Ok(())
}

#[test]
fn deterministic_detection_and_segmentation_match_torchvision_forward() -> rth::Result<()> {
    // Match torchvision 0.28.0 on a shared analytical parameter fixture. This
    // avoids checking in checkpoint files or relying on initialization order.
    fn init(vs: &nn::VarStore) {
        no_grad(|| {
            for (name, mut var) in vs.variables() {
                if name.ends_with("running_mean") || name.ends_with("running_var") {
                    continue;
                }
                let hash = f64::from(name.bytes().map(u32::from).sum::<u32>() % 17);
                if var.dim() >= 2 {
                    let fan_in = var.size()[1..].iter().product::<i64>();
                    let _ = var.fill_((0.65 + hash / 50.) / fan_in as f64);
                } else if name.ends_with("weight") {
                    let _ = var.fill_(0.95 + hash / 100.);
                } else {
                    let values = Tensor::arange(var.numel() as i64, (Kind::Int64, var.device()))
                        .remainder(5)
                        .to_kind(var.kind())
                        * 0.002
                        + hash / 500.;
                    var.copy_(&values.view(var.size().as_slice()));
                }
            }
        });
    }

    fn compare_logits(output: Tensor, expected: [f32; 7]) -> rth::Result<()> {
        let sites = Tensor::from_slice(&[0i64, 32, 2016, 4095, 5444, 10000, 12287]);
        let output = output.flatten(0, -1).index_select(0, &sites);
        // CPU convolution kernels can accumulate FP32 values in different orders
        // across machines. Allow the resulting drift through the deep backbone.
        assert!(
            output.allclose(&Tensor::from_slice(&expected), 5e-5, 2e-6, false),
            "segmentation fixture differed: expected {expected:?}, got {:?}",
            Vec::<f32>::try_from(&output)?
        );
        Ok(())
    }

    let input = Tensor::linspace(0., 1., 3 * 64 * 64, (Kind::Float, Device::Cpu)).view([3, 64, 64]);
    let golden_resnet_aux =
        [8.356254, 20.40812, 54.37884, 11.130928, 20.200708, 43.23801, 11.134929];
    {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = seg::fcn_resnet50(&vs.root(), 3, true)?;
        init(&vs);
        let output = no_grad(|| model.forward_outputs(&input.unsqueeze(0), false));
        compare_logits(
            output.out,
            [31.411827, 60.031227, 128.31029, 35.79407, 61.00824, 110.670235, 35.79807],
        )?;
        compare_logits(output.aux.unwrap(), golden_resnet_aux)?;
    }
    {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = seg::deeplabv3_resnet50(&vs.root(), 3, true)?;
        init(&vs);
        let output = no_grad(|| model.forward_outputs(&input.unsqueeze(0), false));
        compare_logits(
            output.out,
            [11.948996, 20.109201, 36.65389, 12.693134, 20.585903, 33.661617, 12.697135],
        )?;
        compare_logits(output.aux.unwrap(), golden_resnet_aux)?;
    }
    {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = seg::deeplabv3_mobilenet_v3_large(&vs.root(), 3, true)?;
        init(&vs);
        let output = no_grad(|| model.forward_outputs(&input.unsqueeze(0), false));
        compare_logits(
            output.out,
            [0.02982636, 0.036494605, 0.04649698, 0.029826362, 0.03745269, 0.045808367, 0.03382636],
        )?;
        compare_logits(
            output.aux.unwrap(),
            [0.056021817, 0.07764549, 0.12666436, 0.06916383, 0.082741946, 0.12281513, 0.07316383],
        )?;
    }
    {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = seg::lraspp_mobilenet_v3_large(&vs.root(), 3)?;
        init(&vs);
        let output = no_grad(|| model.forward_outputs(&input.unsqueeze(0), false));
        compare_logits(
            output.out,
            [0.14377204, 0.17644054, 0.25536013, 0.20895863, 0.18850262, 0.2563326, 0.21695864],
        )?;
    }
    {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = det::FasterRcnn::new(&vs.root(), tiny())?;
        init(&vs);
        let output = no_grad(|| model.predict(&[input]))?;
        assert!(output[0].boxes.allclose(
            &Tensor::from_slice(&[0f32, 0., 64., 64.]).repeat([2, 1]),
            1e-5,
            2e-6,
            false
        ));
        assert!(output[0].scores.allclose(
            &Tensor::from_slice(&[0.33399984f32, 0.33333287]),
            1e-5,
            2e-6,
            false
        ));
        assert_eq!(Vec::<i64>::try_from(&output[0].labels)?, [2, 1]);
    }
    Ok(())
}

#[test]
fn ssd_training_selects_foreground_and_hard_negatives() -> rth::Result<()> {
    for architecture in [det::SsdArchitecture::Ssd300, det::SsdArchitecture::SsdLite320] {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = det::Ssd::new(&vs.root(), architecture, det::SsdConfig::new(3))?;
        // SSDLite has BatchNorm at 1×1, so its train batch needs two images.
        let losses = model.train(&[target(false)?, target(false)?])?;
        let loss = losses.total();
        assert_eq!(loss.isfinite().int64_value(&[]), 1);
        assert!(losses.classification.double_value(&[]) > 0.0);
        drop(loss);
    }
    Ok(())
}

#[test]
fn faster_variants_run_new_roi_and_mobile_pyramid_paths() -> rth::Result<()> {
    type Builder = fn(&nn::Path<'_>, i64) -> rth::Result<det::FasterRcnn>;
    let builders: [Builder; 4] = [
        det::fasterrcnn_resnet50_fpn_v2,
        det::maskrcnn_resnet50_fpn_v2,
        det::fasterrcnn_mobilenet_v3_large_fpn,
        det::fasterrcnn_mobilenet_v3_large_320_fpn,
    ];
    for builder in builders {
        let vs = nn::VarStore::new(Device::Cpu);
        let mut model = builder(&vs.root(), 3)?;
        model.config.transform.min_size = 64;
        model.config.transform.max_size = 64;
        model.config.detections_per_image = 2;
        let results = no_grad(|| model.predict(&[image()]))?;
        assert_eq!(results[0].boxes.size()[1], 4);
        assert!(results[0].boxes.size()[0] <= 2);
    }
    Ok(())
}
