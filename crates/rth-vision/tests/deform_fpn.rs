use rth::{Cuda, Device, Kind, Result, Tensor, nn, no_grad};
use rth_vision::ops::{
    DeformConv2d, DeformConv2dConfig, FeaturePyramidNetwork, LastLevelMaxPool, LastLevelP6P7,
    deform_conv2d,
};

fn tensor(values: &[f64], shape: &[i64], device: Device) -> Tensor {
    Tensor::from_slice(values).view(shape).to_device(device).set_requires_grad(true)
}

fn close(actual: &Tensor, shape: &[i64], expected: &[f64]) -> Result<()> {
    assert_eq!(actual.size(), shape);
    let values: Vec<f64> = actual.to_device(Device::Cpu).reshape([-1]).try_into()?;
    assert_eq!(values.len(), expected.len());
    for (index, (value, reference)) in values.into_iter().zip(expected).enumerate() {
        assert!((value - reference).abs() < 1e-10, "at {index}: {value} != {reference}");
    }
    Ok(())
}

#[test]
fn deform_convolution_matches_torchvision_values_and_derivatives() -> Result<()> {
    let devices =
        if Cuda::is_available() { vec![Device::Cpu, Device::Cuda(0)] } else { vec![Device::Cpu] };
    for device in devices {
        let input = tensor(&[-1.0, 0.25, 0.5, 1.0, -2.0, 0.75], &[1, 1, 2, 3], device);
        let offset = tensor(
            &[
                -0.3, 0.4, 0.2, -0.3, 0.25, -0.6, 0.1, 0.5, 0.35, -0.45, 0.2, 0.75, 0.3, 0.15, 0.4,
                -0.25,
            ],
            &[1, 4, 2, 2],
            device,
        );
        let weight = tensor(&[0.4, -1.1], &[1, 1, 1, 2], device);
        let bias = tensor(&[0.1], &[1], device);
        let mask = tensor(&[-0.2, 0.3, 0.9, 0.55, 1.25, -0.15, 0.2, 0.6], &[1, 2, 2, 2], device);
        let out = deform_conv2d(
            &input,
            &offset,
            &weight,
            Some(&bias),
            [1, 2],
            [0, 1],
            [1, 2],
            Some(&mask),
        )?;
        // torchvision CPU reference with asymmetric stride, padding, dilation and modulation.
        close(&out, &[1, 1, 2, 2], &[0.389, 0.0544, 0.2872, -0.0024375])?;
        let factors =
            Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0]).view([1, 1, 2, 2]).to_device(device);
        (&out * &factors).sum(Kind::Double).backward();
        close(
            &input.grad(),
            &[1, 1, 2, 3],
            &[0.0724, -0.436025, -0.136125, 0.144, -0.307275, -0.212575],
        )?;
        close(
            &offset.grad(),
            &[1, 4, 2, 2],
            &[
                0.02, 0.072, -0.108, -0.88, 0.056, -0.108, 0.864, 1.76, 2.0625, 0.0, -0.594, 0.495,
                -1.546875, 0.0, -1.452, 0.495,
            ],
        )?;
        close(&weight.grad(), &[1, 1, 1, 2], &[-0.692, -0.5695])?;
        close(&bias.grad(), &[1], &[10.0])?;
        close(
            &mask.grad(),
            &[1, 2, 2, 2],
            &[-0.07, -0.304, 0.096, -0.52, 0.22, 0.0, 2.376, -0.20625],
        )?;
    }
    Ok(())
}

#[test]
fn offset_groups_can_straddle_weight_groups() -> Result<()> {
    let input = Tensor::arange_start(1, 19, (Kind::Double, Device::Cpu)).view([1, 6, 1, 3]);
    let offset = Tensor::from_slice(&[
        0., 0., 0., 0., 0., 0., 0., 0., 0., 0.5, 0.5, 0.5, 0., 0., 0., -1., -1., -1.,
    ])
    .view([1, 6, 1, 3]);
    let weight = Tensor::from_slice(&[1., 2., 3., -1., 1., 2.]).view([2, 3, 1, 1]);
    let mask = Tensor::from_slice(&[1., 1., 1., 2., 2., 2., 3., 3., 3.]).view([1, 3, 1, 3]);
    let result =
        deform_conv2d(&input, &offset, &weight, None, [1; 2], [0; 2], [1; 2], Some(&mask))?;
    close(&result, &[1, 2, 1, 3], &[54., 63., 42., -21., 112., 132.])
}

#[test]
fn deform_convolution_handles_groups_reduced_precision_and_empty_batch() -> Result<()> {
    let var_store = nn::VarStore::new(Device::Cpu);
    let config = DeformConv2dConfig { groups: 2, padding: [0, 1], ..Default::default() };
    let layer = DeformConv2d::new(&var_store.root(), 6, 4, [2, 2], config)?;
    let input =
        Tensor::arange(120, (Kind::Float, Device::Cpu)).reshape([1, 6, 5, 4]).transpose(2, 3);
    let offset = Tensor::zeros([1, 24, 6, 3], (Kind::Float, Device::Cpu)).transpose(2, 3);
    let mask = Tensor::ones([1, 12, 6, 3], (Kind::Float, Device::Cpu)).transpose(2, 3);
    assert!(!input.is_contiguous());
    assert!(!offset.is_contiguous());
    let out = layer.forward(&input, &offset, Some(&mask))?;
    let expected = input.f_conv2d(&layer.weight, layer.bias.as_ref(), [1, 1], [0, 1], [1, 1], 2)?;
    assert!(out.allclose(&expected, 1e-5, 1e-5, false));

    let half_input = input.to_kind(Kind::Half);
    let half_weight = layer.weight.to_kind(Kind::Half);
    let half_bias = layer.bias.as_ref().map(|bias| bias.to_kind(Kind::Half));
    let half = deform_conv2d(
        &half_input,
        &offset.to_kind(Kind::Half),
        &half_weight,
        half_bias.as_ref(),
        [1, 1],
        [0, 1],
        [1, 1],
        None,
    )?;
    let expected_half = half_input
        .to_kind(Kind::Float)
        .f_conv2d(
            &half_weight.to_kind(Kind::Float),
            half_bias.map(|bias| bias.to_kind(Kind::Float)),
            [1, 1],
            [0, 1],
            [1, 1],
            2,
        )?
        .to_kind(Kind::Half);
    assert_eq!(half.kind(), Kind::Half);
    assert!(half.allclose(&expected_half, 1e-3, 1e-3, false));

    let input = input.narrow(0, 0, 0).set_requires_grad(true);
    let offset = offset.narrow(0, 0, 0).set_requires_grad(true);
    let empty = layer.forward(&input, &offset, None)?;
    assert_eq!(empty.size(), [0, 4, 3, 6]);
    empty.sum(Kind::Float).backward();
    assert_eq!(input.grad().size(), input.size());
    assert_eq!(offset.grad().size(), offset.size());
    assert_eq!(layer.weight.grad().abs().sum(Kind::Float).double_value(&[]), 0.0);

    assert!(layer.forward(&input, &offset.narrow(1, 0, 23), None).is_err());
    assert!(
        DeformConv2d::new(
            &var_store.root(),
            6,
            4,
            [2, 2],
            DeformConv2dConfig { groups: 4, ..config }
        )
        .is_err()
    );
    Ok(())
}

fn set_fpn_weights(store: &nn::VarStore) -> Result<()> {
    no_grad(|| {
        for (name, mut parameter) in store.variables() {
            let _ = parameter.f_zero_()?;
            if name.ends_with("weight") {
                let value = match name.as_str() {
                    "inner_blocks.0.0.weight" => 2.0,
                    "inner_blocks.1.0.weight" => 3.0,
                    "layer_blocks.0.0.weight" => 1.0,
                    "layer_blocks.1.0.weight" => 2.0,
                    "extra_blocks.p6.weight" => 4.0,
                    "extra_blocks.p7.weight" => 5.0,
                    _ => panic!("unexpected parameter {name:?}"),
                };
                let [_, _, kh, kw]: [i64; 4] = parameter.size().try_into().unwrap();
                let _ = parameter.narrow(2, kh / 2, 1).narrow(3, kw / 2, 1).f_fill_(value)?;
            }
        }
        Ok(())
    })
}

#[test]
fn feature_pyramid_matches_torchvision_and_runs_both_extension_paths() -> Result<()> {
    let devices =
        if Cuda::is_available() { vec![Device::Cpu, Device::Cuda(0)] } else { vec![Device::Cpu] };
    for device in devices {
        for learned in [false, true] {
            let mut store = nn::VarStore::new(device);
            store.set_kind(Kind::Double);
            let root = store.root();
            let fpn = FeaturePyramidNetwork::new(&root, &[1, 1], 1)?;
            let fpn = if learned {
                fpn.with_extra_block(LastLevelP6P7::new(&(&root / "extra_blocks"), 1, 1)?)
            } else {
                fpn.with_extra_block(LastLevelMaxPool)
            };
            set_fpn_weights(&store)?;
            let a = tensor(&[1., 4., 7., 2., 5., 8., 3., 6., 9.], &[1, 1, 3, 3], device);
            let b = tensor(&[10., 11., 12., 13.], &[1, 1, 2, 2], device);
            let features = [("low", a.transpose(2, 3)), ("high", b.shallow_clone())];
            assert!(!features[0].1.is_contiguous());

            let outputs = fpn.forward(&features)?;
            let names: Vec<_> = outputs.iter().map(|(name, _)| name.as_str()).collect();
            close(&outputs[0].1, &[1, 1, 3, 3], &[32., 34., 39., 38., 40., 45., 50., 52., 57.])?;
            close(&outputs[1].1, &[1, 1, 2, 2], &[60., 66., 72., 78.])?;
            if learned {
                assert_eq!(names, ["low", "high", "p6", "p7"]);
                close(&outputs[2].1, &[1, 1, 1, 1], &[240.])?;
                close(&outputs[3].1, &[1, 1, 1, 1], &[1200.])?;
            } else {
                assert_eq!(names, ["low", "high", "pool"]);
                close(&outputs[2].1, &[1, 1, 1, 1], &[60.])?;
            }
            let loss = Tensor::stack(
                &outputs.iter().map(|(_, t)| t.sum(Kind::Double)).collect::<Vec<_>>(),
                0,
            );
            loss.sum(Kind::Double).backward();
            close(&a.grad(), &[1, 1, 3, 3], &[2.; 9])?;
            close(&b.grad(), &[1, 1, 2, 2], &[if learned { 162. } else { 24. }, 12., 12., 9.])?;
        }
    }

    let store = nn::VarStore::new(Device::Cpu);
    let root = store.root();
    let fpn = FeaturePyramidNetwork::new(&root, &[1, 2], 1)?.with_extra_block(LastLevelP6P7::new(
        &(&root / "extra_blocks"),
        2,
        1,
    )?);
    set_fpn_weights(&store)?;
    let low = Tensor::ones([1, 1, 3, 3], (Kind::Float, Device::Cpu));
    let high = Tensor::ones([1, 2, 1, 1], (Kind::Float, Device::Cpu));
    let outputs = fpn.forward(&[("low", low), ("high", high)])?;
    assert_eq!(outputs[2].1.double_value(&[0, 0, 0, 0]), 8.0);
    assert_eq!(outputs[3].1.double_value(&[0, 0, 0, 0]), 40.0);
    Ok(())
}

#[test]
fn pyramid_validates_levels_and_supports_normalization_and_empty_batches() -> Result<()> {
    let store = nn::VarStore::new(Device::Cpu);
    let fpn = FeaturePyramidNetwork::new_with_norm(&store.root(), &[1], 2, |path, c| {
        nn::batch_norm2d(path, c, Default::default())
    })?;
    assert!(!store.variables().contains_key("inner_blocks.0.0.bias"));
    assert!(store.variables().contains_key("inner_blocks.0.1.running_mean"));
    let input = Tensor::ones([2, 1, 3, 5], (Kind::Float, Device::Cpu));
    let result = fpn.forward_t(&[("p", input)], true)?;
    assert_eq!(result[0].1.size(), [2, 2, 3, 5]);

    let empty = Tensor::zeros([0, 1, 3, 5], (Kind::Float, Device::Cpu));
    let result = fpn.forward(&[("p", empty)])?;
    assert_eq!(result[0].1.size(), [0, 2, 3, 5]);
    assert!(fpn.forward::<&str>(&[]).is_err());
    assert!(FeaturePyramidNetwork::new(&store.root(), &[0], 2).is_err());
    Ok(())
}
