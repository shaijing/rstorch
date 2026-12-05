use std::sync::Mutex;

use rth::{
    Cuda, Device, Kind, Reduction, Result, Tensor,
    nn::{self, Module, ModuleT},
};
use rth_vision::ops::{
    Conv2dNormActivation, Conv3dNormActivation, ConvNormActivationConfig, DropBlock2d, DropBlock3d,
    FrozenBatchNorm2d, Mlp, MlpConfig, Permute, SqueezeExcitation, StochasticDepth,
    StochasticDepthMode, drop_block2d, drop_block2d_, drop_block3d, sigmoid_focal_loss,
    stochastic_depth,
};

// Keep seeded CPU fixtures independent of parameter initialization in this binary.
static RNG: Mutex<()> = Mutex::new(());

fn check(t: &Tensor, expected: &[f64], atol: f64) -> Result<()> {
    let values: Vec<f64> =
        t.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?.try_into()?;
    assert_eq!(values.len(), expected.len());
    for (i, (&value, &target)) in values.iter().zip(expected).enumerate() {
        assert!((value - target).abs() < atol, "index {i}: {value} != {target}");
    }
    Ok(())
}

fn devices() -> impl Iterator<Item = Device> {
    std::iter::once(Device::Cpu).chain(Cuda::is_available().then_some(Device::Cuda(0)))
}

#[test]
fn focal_loss_matches_torchvision_forward_and_backward() -> Result<()> {
    for device in devices() {
        let inputs = Tensor::from_slice(&[-5.0f64, 0.0, 0.5, 3.0, 2.0, -1.0])
            .view([2, 3])
            .to_device(device)
            .transpose(0, 1)
            .set_requires_grad(true);
        let targets = Tensor::from_slice(&[0.0f64, 1.0, 0.0, 1.0, 0.0, 0.0])
            .view([2, 3])
            .to_device(device)
            .transpose(0, 1);
        assert!(!inputs.is_contiguous());
        let loss = sigmoid_focal_loss(&inputs, &targets, 0.25, 2.0, Reduction::None)?;
        assert_eq!(loss.device(), device);
        assert_eq!(loss.kind(), Kind::Double);
        check(
            &loss,
            &[
                2.2560676689511275e-7,
                2.7320831124249216e-5,
                0.04332169878499658,
                1.2375586345660565,
                0.28305870064455735,
                0.016993543131350493,
            ],
            1e-10,
        )?;
        loss.sum(None).backward();
        check(
            &inputs.grad(),
            &[
                6.730445745520408e-7,
                -7.871796162206977e-5,
                -0.07457169878499659,
                0.8075352978363615,
                0.3946138664059373,
                0.03943584748317046,
            ],
            1e-10,
        )?;

        let expected = inputs.f_binary_cross_entropy_with_logits(
            &targets,
            None::<&Tensor>,
            None,
            Reduction::Mean,
        )?;
        let bce = sigmoid_focal_loss(&inputs, &targets, -1.0, 0.0, Reduction::Mean)?;
        check(&bce, &[expected.double_value(&[])], 1e-10)?;

        let empty = Tensor::zeros([0, 4], (Kind::Float, device));
        assert_eq!(sigmoid_focal_loss(&empty, &empty, 0.25, 2.0, Reduction::None)?.size(), [0, 4]);
        assert_eq!(
            sigmoid_focal_loss(&empty, &empty, 0.25, 2.0, Reduction::Sum)?.double_value(&[]),
            0.0
        );
        assert!(sigmoid_focal_loss(&empty, &targets, 0.25, 2.0, Reduction::Mean).is_err());
        assert!(sigmoid_focal_loss(&empty, &empty, f64::NAN, 2.0, Reduction::None).is_err());
    }
    Ok(())
}

#[test]
fn stochastic_depth_and_drop_blocks_match_seeded_torchvision() -> Result<()> {
    let _guard = RNG.lock().unwrap();
    let opts = rth::kind::FLOAT_CPU;
    let a = Tensor::arange_start(1, 13, opts).view([3, 2, 2]).set_requires_grad(true);
    rth::manual_seed(21);
    let depth = StochasticDepth::new(0.5, StochasticDepthMode::Row)?;
    let result = depth.forward_t(&a, true);
    check(&result, &[0., 0., 0., 0., 10., 12., 14., 16., 0., 0., 0., 0.], 1e-6)?;
    result.sum(None).backward();
    check(&a.grad(), &[0., 0., 0., 0., 2., 2., 2., 2., 0., 0., 0., 0.], 1e-6)?;
    assert!(depth.forward_t(&a, false).equal(&a));

    let block = DropBlock2d::new(0.3, 3)?;
    let a = Tensor::ones([1, 1, 5, 5], opts).transpose(2, 3).set_requires_grad(true);
    let mask2: Vec<_> = b"0001100011000111111111111"
        .iter()
        .map(|&bit| if bit == b'1' { 1.562499761581421 } else { 0.0 })
        .collect();
    rth::manual_seed(1);
    let dropped = block.forward_t(&a, true);
    check(&dropped, &mask2, 1e-6)?;
    dropped.sum(None).backward();
    check(&a.grad(), &mask2, 1e-6)?;
    rth::manual_seed(1);
    let mut inplace = Tensor::ones([1, 1, 5, 5], opts);
    drop_block2d_(&mut inplace, 0.3, 3, 1e-6, true)?;
    check(&inplace, &mask2, 1e-6)?;

    let b = Tensor::ones([1, 1, 3, 3, 5], opts);
    let mask3: Vec<_> = b"000110001100011000110001100011000110001100011"
        .iter()
        .map(|&bit| if bit == b'1' { 2.499999761581421 } else { 0.0 })
        .collect();
    rth::manual_seed(1);
    check(&DropBlock3d::new(0.3, 3)?.forward_t(&b, true), &mask3, 1e-6)?;
    Ok(())
}

#[test]
fn regularizers_support_empty_and_low_precision_features() -> Result<()> {
    let _guard = RNG.lock().unwrap();
    for device in devices() {
        let kind = Kind::Half;
        let empty = Tensor::zeros([0, 2, 3, 3], (kind, device)).set_requires_grad(true);
        let result = drop_block2d(&empty, 0.5, 3, 1e-6, true)?;
        assert_eq!(result.size(), empty.size());
        result.sum(None).backward();
        assert_eq!(empty.grad().size(), empty.size());

        let input = Tensor::ones([2, 2, 3, 3], (kind, device)).set_requires_grad(true);
        let result = drop_block2d(&input, 1.0, 5, 1e-60, true)?;
        assert_eq!(result.kind(), kind);
        assert_eq!(result.device(), device);
        check(&result, &[0.0; 36], 1e-5)?;
        result.sum(None).backward();
        check(&input.grad(), &[0.0; 36], 1e-5)?;

        let input = Tensor::ones([5, 2, 2, 1], (kind, device));
        let result = stochastic_depth(&input, 1.0, StochasticDepthMode::Batch, true)?;
        check(&result, &[0.0; 20], 1e-5)?;
        assert!(stochastic_depth(&input, 0.25, StochasticDepthMode::Row, false)?.equal(&input));
        assert!(drop_block2d(&input, f64::NAN, 3, 1e-6, true).is_err());
        assert!(drop_block3d(&input, 0.1, 3, 1e-6, true).is_err());
    }
    Ok(())
}

fn assign(t: &Tensor, values: &[f64]) -> Result<()> {
    let source = Tensor::f_from_slice(values)?
        .f_to_device(t.device())?
        .f_to_kind(t.f_kind()?)?
        .f_reshape(t.size())?;
    rth::no_grad(|| t.shallow_clone().f_copy_(&source))
}

#[test]
fn frozen_norm_and_squeeze_excitation_match_torchvision() -> Result<()> {
    let _guard = RNG.lock().unwrap();
    for device in devices() {
        let mut store = nn::VarStore::new(device);
        store.set_kind(Kind::Double);
        let bn = FrozenBatchNorm2d::new(&(&store.root() / "bn"), 2, 0.01)?;
        assert!(store.trainable_variables().is_empty());
        assign(&bn.weight, &[2.0, 3.0])?;
        assign(&bn.bias, &[-1.0, 1.0])?;
        assign(&bn.running_mean, &[1.0, 2.0])?;
        assign(&bn.running_var, &[1.0, 4.0])?;
        let input =
            Tensor::arange(8, (Kind::Double, device)).view([1, 2, 2, 2]).set_requires_grad(true);
        let result = bn.f_forward(&input)?;
        check(
            &result,
            &[
                -2.9900743804199785,
                -1.0,
                0.9900743804199785,
                2.9801487608399575,
                3.996257016633534,
                5.494385524950301,
                6.992514033267069,
                8.490642541583835,
            ],
            1e-10,
        )?;
        result.sum(None).backward();
        check(
            &input.grad(),
            &[
                1.9900743804199785,
                1.9900743804199785,
                1.9900743804199785,
                1.9900743804199785,
                1.498128508316767,
                1.498128508316767,
                1.498128508316767,
                1.498128508316767,
            ],
            1e-10,
        )?;
        assert!(!bn.weight.requires_grad());

        let se = SqueezeExcitation::new(&(&store.root() / "se"), 2, 1)?;
        assign(&se.fc1.ws, &[1.0, -0.5])?;
        assign(se.fc1.bs.as_ref().unwrap(), &[0.25])?;
        assign(&se.fc2.ws, &[1.0, -2.0])?;
        assign(se.fc2.bs.as_ref().unwrap(), &[0.0, 0.5])?;
        let input = Tensor::from_slice(&[1.0f64, 2., 3., 4., 1., -1., 2., 0.])
            .to_device(device)
            .view([1, 2, 2, 2]);
        let result = se.forward(&input);
        check(
            &result,
            &[
                0.9241418199787566,
                1.848283639957513,
                2.7724254599362697,
                3.696567279915026,
                0.01098694263059318,
                -0.01098694263059318,
                0.02197388526118636,
                0.0,
            ],
            1e-10,
        )?;
        result.sum(None).backward();
        assert!(se.fc1.ws.grad().defined());
        assert!(se.fc2.ws.grad().defined());
    }
    Ok(())
}

#[test]
fn convolution_blocks_and_mlp_compose_on_cpu_and_cuda() -> Result<()> {
    let _guard = RNG.lock().unwrap();
    for device in devices() {
        let store = nn::VarStore::new(device);
        let conv = Conv2dNormActivation::with_norm(
            &(&store.root() / "conv"),
            1,
            1,
            [3, 1],
            ConvNormActivationConfig { dilation: [2, 1], ..Default::default() },
            None,
        )?;
        assign(&conv.conv.ws, &[1.0; 3])?;
        assign(conv.conv.bs.as_ref().unwrap(), &[0.0])?;
        let input = Tensor::from_slice(&[-1.0f32, 1., 2., -2., -3., 3.])
            .to_device(device)
            .view([1, 1, 3, 2]);
        check(&conv.forward_t(&input, true), &[0., 4., 2., 0., 0., 4.], 1e-6)?;
        let conv3 = Conv3dNormActivation::new(
            &(&store.root() / "conv3"),
            2,
            4,
            [1, 3, 3],
            Default::default(),
        )?;
        assert!(conv3.conv.bs.is_none());
        let input = Tensor::ones([1, 2, 3, 4, 4], (Kind::Float, device));
        assert_eq!(conv3.forward_t(&input, false).size(), [1, 4, 3, 4, 4]);
        assert_eq!(store.variables()["conv3.1.weight"].min().double_value(&[]), 1.0);

        let mlp = Mlp::new(
            &(&store.root() / "mlp"),
            2,
            &[2, 1],
            MlpConfig { dropout: 1.0, ..Default::default() },
        )?;
        let variables = store.variables();
        assign(&variables["mlp.0.weight"], &[1., 0., 0., 1.])?;
        assign(&variables["mlp.0.bias"], &[0.0, 0.0])?;
        assign(&variables["mlp.3.weight"], &[2., 3.])?;
        assign(&variables["mlp.3.bias"], &[0.0])?;
        let input = Tensor::from_slice(&[-2.0f32, 3., -5., -4.]).to_device(device).view([2, 2]);
        check(&mlp.forward_t(&input, false), &[9., 0.], 1e-6)?;
        check(&mlp.forward_t(&input, true), &[0., 0.], 1e-6)?;
        assert_eq!(Permute(vec![1, 0, 2]).forward(&input.unsqueeze(0)).size(), [2, 1, 2]);
    }
    Ok(())
}
