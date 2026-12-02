use tch::nn::functional as f;
use tch::{Device, Kind, Reduction, Result, Tensor};

const DOUBLE_CPU: (Kind, Device) = (Kind::Double, Device::Cpu);

#[test]
fn convolution_and_transpose_accept_explicit_options() {
    let x = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0]).reshape([1, 2, 3]);
    let kernel = Tensor::ones([2, 1, 3], DOUBLE_CPU);
    let output = f::conv1d(
        &x,
        &kernel,
        None,
        f::ConvOptions { padding: f::ConvPadding::Same, groups: 2, ..Default::default() },
    );
    assert!(
        output.equal(&Tensor::from_slice(&[3.0f64, 6.0, 5.0, 9.0, 15.0, 11.0]).reshape([1, 2, 3]))
    );
    assert_eq!(
        f::conv1d(
            &x,
            &kernel,
            None,
            f::ConvOptions { padding: f::ConvPadding::Valid, groups: 2, ..Default::default() }
        )
        .size(),
        [1, 2, 1]
    );

    let x = Tensor::ones([1, 1, 2, 2], DOUBLE_CPU);
    let kernel = Tensor::ones([1, 1, 2, 2], DOUBLE_CPU);
    let output = f::conv_transpose2d(
        &x,
        &kernel,
        None,
        f::ConvTransposeOptions { stride: [2, 2], output_padding: [1, 1], ..Default::default() },
    );
    assert_eq!(output.size(), [1, 1, 5, 5]);
    assert_eq!(output.sum(Kind::Double).double_value(&[]), 16.0);

    let x = Tensor::ones([1, 1, 2, 2, 2], DOUBLE_CPU);
    let kernel = Tensor::ones([1, 1, 2, 2, 2], DOUBLE_CPU);
    assert_eq!(
        f::conv3d(&x, &kernel, None, Default::default()).double_value(&[0, 0, 0, 0, 0]),
        8.0
    );
}

#[test]
fn normalization_uses_correct_axes_and_updates_running_stats() {
    let x = Tensor::from_slice(&[1.0f64, 3.0, 5.0, 7.0]).reshape([2, 1, 2]);
    let mean = Tensor::zeros([1], DOUBLE_CPU);
    let var = Tensor::ones([1], DOUBLE_CPU);
    let stats = f::RunningStats { mean: Some(&mean), var: Some(&var) };
    let options = f::NormOptions { momentum: 1.0, eps: 0.0 };
    let output = f::batch_norm(&x, stats, None, None, true, options);
    assert_eq!(mean.double_value(&[0]), 4.0);
    assert!((var.double_value(&[0]) - 20.0 / 3.0).abs() < 1e-12);
    assert!(output.allclose(&((&x - 4.0) / 5f64.sqrt()), 1e-12, 1e-12, false));
    let expected = Tensor::from_slice(&[-1.0f64, 1.0, -1.0, 1.0]).reshape([2, 1, 2]);
    assert!(f::instance_norm(&x, Default::default(), None, None, true, options).equal(&expected));
    assert!(f::group_norm(&x, 1, None, None, 0.0).equal(&expected));
    assert!(f::layer_norm(&x, &[2], None, None, 0.0).equal(&expected));
    let rms = f::rms_norm(&x, &[2], None, Some(0.0));
    assert!((rms.double_value(&[0, 0, 0]) - 1.0 / 5f64.sqrt()).abs() < 1e-12);
}

#[test]
fn affine_and_sample_support_images_and_volumes() -> Result<()> {
    for spatial_rank in [2, 3] {
        let mut shape = vec![1, 1];
        shape.extend(vec![2; spatial_rank as usize]);
        let data = Tensor::arange(1 << spatial_rank, DOUBLE_CPU).reshape(&shape[..]);
        let theta =
            Tensor::eye(spatial_rank + 1, DOUBLE_CPU).narrow(0, 0, spatial_rank).unsqueeze(0);
        for align_corners in [false, true] {
            let grid = f::affine_grid(&theta, &shape, align_corners)?;
            let output = f::grid_sample(
                &data,
                &grid,
                f::GridSampleOptions { align_corners, ..Default::default() },
            )?;
            assert!(output.equal(&data));
        }
        assert!(f::affine_grid(&theta, &[2, 1, 2, 2], false).is_err());
    }
    let input = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0]).reshape([1, 1, 2, 2]);
    let grid = Tensor::from_slice(&[2.0f64, 2.0]).reshape([1, 1, 1, 2]);
    assert_eq!(
        f::grid_sample(
            &input,
            &grid,
            f::GridSampleOptions {
                mode: f::GridSampleMode::Nearest,
                padding: f::GridSamplePadding::Border,
                align_corners: false,
            }
        )?
        .double_value(&[0, 0, 0, 0]),
        4.0
    );
    assert!(f::fold(
        &f::unfold(&input, [2, 2], Default::default()),
        [2, 2],
        [2, 2],
        Default::default()
    )
    .equal(&input));
    Ok(())
}

#[test]
fn loss_frontend_preserves_weighting_and_gradient_semantics() -> Result<()> {
    let input = Tensor::from_slice(&[1.0f64, 3.0]).set_requires_grad(true);
    let target = Tensor::zeros([2], DOUBLE_CPU);
    let weight = Tensor::from_slice(&[1.0f64, 3.0]);
    assert_eq!(
        f::weighted_l1_loss(&input, &target, &weight, Reduction::Mean).double_value(&[]),
        2.5
    );
    assert_eq!(
        f::weighted_mse_loss(&input, &target, &weight, Reduction::Mean).double_value(&[]),
        7.0
    );
    assert_eq!(
        f::weighted_huber_loss(&input, &target, &weight, Reduction::Mean, 1.0).double_value(&[]),
        4.0
    );
    assert_eq!(f::smooth_l1_loss(&input, &target, Reduction::Sum, 1.0).double_value(&[]), 3.0);

    let variance = Tensor::from_slice(&[2.0f64]).reshape([1, 1]);
    let loss = f::gaussian_nll_loss(
        &input.reshape([1, 2]),
        &target,
        &variance,
        false,
        1e-6,
        Reduction::Sum,
    );
    assert!((loss.double_value(&[]) - (2.5 + 2f64.ln())).abs() < 1e-12);
    loss.f_backward()?;
    assert!(input.grad().equal(&Tensor::from_slice(&[0.5f64, 1.5])));

    let weight = Tensor::eye(2, DOUBLE_CPU);
    let target = Tensor::from(1i64);
    let output = f::linear_cross_entropy(&input, &weight, &target, Default::default())?;
    let expected = f::cross_entropy(&input, &target, None, Reduction::Mean, -100, 0.0);
    assert!(output.equal(&expected));
    Ok(())
}
