use rth::nn::{self, Module, ModuleT, utils as u};
use rth::{Device, Kind, Result, Tensor};

const CPU: (Kind, Device) = (Kind::Float, Device::Cpu);

#[test]
fn gradient_clipping_supports_norm_types_and_reuses_norms() -> Result<()> {
    let x = Tensor::ones([2], CPU).set_requires_grad(true);
    let unused = Tensor::from(1.0f32).set_requires_grad(true);
    (x.shallow_clone() * Tensor::from_slice(&[3.0f32, 4.0])).sum(Kind::Float).f_backward()?;
    let total = u::get_total_norm(
        &[x.grad()],
        u::ClipGradNormOptions { norm_type: f64::INFINITY, ..Default::default() },
    )?;
    assert_eq!(total.double_value(&[]), 4.0);
    u::clip_grads_with_norm(&[&x, &unused], 2.0, &total)?;
    assert!(x.grad().allclose(&Tensor::from_slice(&[1.5f32, 2.0]), 1e-6, 1e-6, false));
    let norm = u::clip_grad_norm(&[&x, &unused], 1.25, Default::default())?;
    assert!((norm.double_value(&[]) - 2.5).abs() < 1e-5);
    u::clip_grad_value(&[&x, &unused], 0.5)?;
    assert!(x.grad().equal(&Tensor::from_slice(&[0.5f32, 0.5])));
    assert!(!unused.grad().defined());

    let y = Tensor::from(1.0f32).set_requires_grad(true);
    (&y * f64::INFINITY).f_backward()?;
    assert!(
        u::clip_grad_norm(
            &[&y],
            1.0,
            u::ClipGradNormOptions { error_if_nonfinite: true, ..Default::default() }
        )
        .is_err()
    );
    assert!(y.grad().double_value(&[]).is_infinite());

    let weight = Tensor::ones([3, 1], CPU).set_requires_grad(true);
    let indices = Tensor::from_slice(&[0i64, 0, 2]);
    Tensor::f_embedding(&weight, &indices, -1, false, true)?.f_sum(Kind::Float)?.f_backward()?;
    let norm = u::clip_grad_norm(&[&weight], 1.0, Default::default())?;
    assert!((norm.double_value(&[]) - 5f64.sqrt()).abs() < 1e-6);
    assert!(weight.grad().is_sparse());
    let clipped = u::get_total_norm(&[weight.grad()], Default::default())?;
    assert!((clipped.double_value(&[]) - 1.0).abs() < 1e-6);
    Ok(())
}

#[test]
fn vectors_preserve_parameter_storage_and_validate_length_before_writing() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f32, 2.0]).set_requires_grad(true);
    let y = Tensor::from_slice(&[3.0f32, 4.0, 5.0, 6.0])
        .reshape([2, 2])
        .transpose(0, 1)
        .set_requires_grad(true);
    let vector = u::parameters_to_vector(&[&x, &y])?;
    assert!(vector.equal(&Tensor::from_slice(&[1.0f32, 2.0, 3.0, 5.0, 4.0, 6.0])));
    vector.sum(Kind::Float).f_backward()?;
    assert!(x.grad().equal(&Tensor::ones_like(&x)));
    let before = x.data_ptr();
    let alias = x.shallow_clone();
    assert!(u::vector_to_parameters(&Tensor::zeros([7], CPU), &[&x, &y]).is_err());
    assert!(x.equal(&Tensor::from_slice(&[1.0f32, 2.0])));
    u::vector_to_parameters(&(vector * 2.0), &[&x, &y])?;
    assert_eq!(x.data_ptr(), before);
    assert!(alias.equal(&Tensor::from_slice(&[2.0f32, 4.0])));
    assert!(x.requires_grad() && y.requires_grad());
    assert!(y.equal(&Tensor::from_slice(&[6.0f32, 10.0, 8.0, 12.0]).reshape([2, 2])));
    Ok(())
}

#[test]
fn weight_and_spectral_norm_register_trainable_weights_and_frozen_buffers() -> Result<()> {
    let vs = nn::VarStore::new(Device::Cpu);
    let initial = Tensor::from_slice(&[3.0f32, 4.0, 0.0, 2.0]).reshape([2, 2]);
    let weight = u::weight_norm(&(vs.root() / "weight_norm"), &initial, Some(-2))?;
    assert!(weight.magnitude.equal(&Tensor::from_slice(&[5.0f32, 2.0]).reshape([2, 1])));
    assert!(weight.weight()?.allclose(&initial, 1e-6, 1e-6, false));
    weight.weight()?.sum(Kind::Float).f_backward()?;
    assert!(weight.magnitude.grad().defined() && weight.direction.grad().defined());

    let initial = Tensor::from_slice(&[4.0f32, 0.0, 0.0, 1.0]).reshape([2, 2]);
    let spectral = u::spectral_norm(&(vs.root() / "spectral"), &initial, Default::default())?;
    let first = spectral.weight(true)?;
    let second = spectral.weight(true)?;
    let expected = &initial / 4.0;
    assert!(first.allclose(&expected, 1e-5, 1e-5, false));
    (&first.sum(Kind::Float) + &second.sum(Kind::Float)).f_backward()?;
    assert!(spectral.original.grad().defined());
    let buffers = vs.variables();
    assert!(!buffers["spectral.u"].requires_grad() && !buffers["spectral.v"].requires_grad());
    let snapshot = buffers["spectral.u"].f_clone_with_memory_format(None)?;
    assert!(spectral.weight(false)?.allclose(&expected, 1e-5, 1e-5, false));
    assert!(snapshot.equal(&buffers["spectral.u"]));
    assert_eq!(vs.trainable_variables().len(), 3);
    Ok(())
}

#[test]
fn fused_layers_match_unfused_eval_with_and_without_affine_parameters() -> Result<()> {
    let store = nn::VarStore::new(Device::Cpu);
    let conv = nn::conv2d(
        store.root() / "conv",
        1,
        2,
        3,
        nn::ConvConfig {
            bias: false,
            padding: 1,
            padding_mode: nn::PaddingMode::Reflect,
            ..Default::default()
        },
    );
    let bn = nn::batch_norm2d(store.root() / "bn", 2, Default::default());
    bn.running_mean.shallow_clone().copy_(&Tensor::from_slice(&[0.2f32, 0.7]));
    bn.running_var.shallow_clone().copy_(&Tensor::from_slice(&[1.5f32, 0.5]));
    let input = Tensor::randn([2, 1, 5, 5], CPU);
    let fused = u::fuse_conv_bn_eval(&conv, &bn)?;
    assert!(fused.forward(&input).allclose(
        &bn.forward_t(&conv.forward(&input), false),
        1e-5,
        1e-6,
        false
    ));

    let linear = nn::linear(store.root() / "linear", 3, 2, Default::default());
    let bn = nn::batch_norm1d(
        store.root() / "bn_linear",
        2,
        nn::BatchNormConfig { affine: false, eps: 0.05, ..Default::default() },
    );
    bn.running_var.shallow_clone().copy_(&Tensor::from_slice(&[0.5f32, 2.0]));
    let input = Tensor::randn([4, 3], CPU);
    let fused = u::fuse_linear_bn_eval(&linear, &bn)?;
    assert!(fused.forward(&input).allclose(
        &bn.forward_t(&linear.forward(&input), false),
        1e-5,
        1e-6,
        false
    ));
    Ok(())
}
