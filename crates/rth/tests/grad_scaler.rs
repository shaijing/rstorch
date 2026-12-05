use rth::amp::{AutocastOptions, GradScaler, GradScalerConfig, ScaledOptimizer, autocast_with};
use rth::optim::{Optimizer, Sgd};
use rth::{Device, Kind, Result, Tensor};

fn run_scaler(device: Device) -> Result<()> {
    let first = Tensor::ones([], (Kind::Float, device)).set_requires_grad(true);
    let second = Tensor::ones([], (Kind::Float, device)).set_requires_grad(true);
    let mut first_opt =
        ScaledOptimizer::new(Optimizer::new([first.shallow_clone()], Sgd::default(), 0.25)?);
    let mut second_opt =
        ScaledOptimizer::new(Optimizer::new([second.shallow_clone()], Sgd::default(), 0.25)?);
    let mut scaler = GradScaler::new(GradScalerConfig {
        initial_scale: 8.0,
        growth_interval: 2,
        ..Default::default()
    })?;

    let loss = autocast_with(device, AutocastOptions::default(), || -> Result<_> {
        let input = first.f_reshape([1, 1])?;
        let multiplier = Tensor::f_full([1, 1], 2.0, (Kind::Float, device))?;
        input.f_matmul(&multiplier)?.f_sum(Kind::Float)
    })??;
    scaler.scale(&loss)?.f_backward()?;
    scaler.scale(&(&second * f64::INFINITY))?.f_backward()?;
    assert!(scaler.state_dict().is_err());
    assert_eq!(first.grad().double_value(&[]), 16.0);
    assert!(!scaler.unscale(&mut first_opt)?);
    assert_eq!(first.grad().double_value(&[]), 2.0);
    assert!(scaler.unscale(&mut first_opt).is_err());
    first_opt.clip_grad_value(1.0);
    assert!(scaler.step(&mut first_opt)?);
    assert!(scaler.step(&mut first_opt).is_err());
    assert!(!scaler.step(&mut second_opt)?);
    assert_eq!(first.double_value(&[]), 0.75);
    assert_eq!(second.double_value(&[]), 1.0);
    scaler.update()?;
    assert_eq!(scaler.get_scale(), 4.0);

    second_opt.zero_grad();
    scaler.scale(&(&second * 2.0))?.f_backward()?;
    assert!(scaler.step(&mut second_opt)?);
    scaler.update()?;
    assert_eq!(second.double_value(&[]), 0.5);
    let state = scaler.state_dict()?;
    assert_eq!(state.growth_tracker, 1);

    let mut scaler = GradScaler::default();
    scaler.load_state_dict(&state)?;
    second_opt.zero_grad();
    scaler.scale(&second)?.f_backward()?;
    assert!(scaler.step(&mut second_opt)?);
    scaler.update()?;
    assert_eq!(second.double_value(&[]), 0.25);
    assert_eq!(scaler.get_scale(), 8.0);
    Ok(())
}

#[test]
fn dynamic_scaling_tracks_optimizers_independently() -> Result<()> {
    run_scaler(Device::Cpu)
}

#[cfg(feature = "cuda-tests")]
#[test]
fn dynamic_scaling_on_cuda() -> Result<()> {
    run_scaler(Device::Cuda(0))
}

#[test]
fn disabled_and_sparse_gradients() -> Result<()> {
    let weight = Tensor::ones([3, 2], (Kind::Float, Device::Cpu)).set_requires_grad(true);
    let mut optimizer =
        ScaledOptimizer::new(Optimizer::new([weight.shallow_clone()], Sgd::default(), 0.25)?);
    let mut scaler =
        GradScaler::new(GradScalerConfig { initial_scale: 8.0, ..Default::default() })?;
    let ids = Tensor::from_slice(&[0i64, 0, 2]);
    let loss = Tensor::f_embedding(&weight, &ids, -1, false, true)?.f_sum(Kind::Float)?;
    scaler.scale(&loss)?.f_backward()?;
    assert!(weight.grad().is_sparse());
    assert!(scaler.step(&mut optimizer)?);
    scaler.update()?;
    assert!(weight.equal(&Tensor::from_slice(&[0.5f32, 0.5, 1., 1., 0.75, 0.75]).reshape([3, 2])));

    optimizer.zero_grad();
    let mut disabled = GradScaler::new(GradScalerConfig { enabled: false, ..Default::default() })?;
    disabled.scale(&weight.sum(Kind::Float))?.f_backward()?;
    assert!(disabled.step(&mut optimizer)?);
    disabled.update()?;
    assert_eq!(disabled.get_scale(), 1.0);
    assert_eq!(weight.double_value(&[0, 0]), 0.25);
    Ok(())
}
