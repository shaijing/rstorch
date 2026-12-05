use rth::{Cuda, Device, Kind, Result, Tensor};
use rth_vision::ops::{
    MultiScaleRoIAlign, PSRoIAlign, PSRoIPool, RoIAlign, RoIPool, ps_roi_align, ps_roi_pool,
    roi_align, roi_pool,
};

fn assert_values(output: &Tensor, expected: &[f64], atol: f64) -> Result<()> {
    let output = Vec::<f64>::try_from(
        output.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?,
    )?;
    assert_eq!(output.len(), expected.len());
    for (index, (actual, expected)) in output.into_iter().zip(expected).enumerate() {
        assert!((actual - expected).abs() < atol, "entry {index}: {actual} != {expected}");
    }
    Ok(())
}

fn assert_gradient(
    input: &Tensor,
    output: &Tensor,
    sum: f64,
    check: &[(usize, f64)],
    atol: f64,
) -> Result<()> {
    output.f_sum(Kind::Double)?.f_backward()?;
    let grad = input.grad();
    let flat = Vec::<f64>::try_from(
        grad.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?,
    )?;
    assert!((flat.iter().sum::<f64>() - sum).abs() < atol);
    for &(index, expected) in check {
        assert!(
            (flat[index] - expected).abs() < atol,
            "gradient {index}: {} != {expected}",
            flat[index]
        );
    }
    Ok(())
}

fn fixture_features(device: Device, kind: Kind) -> Result<Tensor> {
    Tensor::f_arange(80, (kind, device))?
        .f_reshape([2, 2, 5, 4])?
        .f_div_scalar(10.0)?
        .f_transpose(-1, -2)?
        .f_set_requires_grad(true)
}

fn packed(device: Device, kind: Kind) -> Result<Tensor> {
    Tensor::f_from_slice(&[1.0f64, 0.3, 0.5, 3.7, 2.6, 0.0, 0.0, 0.1, 1.9, 3.7])?
        .f_to_device(device)?
        .f_to_kind(kind)?
        .f_reshape([2, 5])
}

// Reference values and gradients were produced by the native torchvision 0.28 operators.
const ALIGNED: [f64; 24] = [
    4.199166666666668,
    4.6525,
    5.105833333333334,
    4.304166666666666,
    4.7575,
    5.210833333333333,
    6.199166666666668,
    6.6525,
    7.105833333333334,
    6.304166666666667,
    6.7575,
    7.210833333333333,
    0.05,
    0.23,
    0.48333333333333334,
    0.23,
    0.41,
    0.6633333333333333,
    2.05,
    2.23,
    2.4833333333333334,
    2.23,
    2.41,
    2.6633333333333336,
];

const ADAPTIVE: [f64; 24] = [
    4.449166666666668,
    4.9025,
    5.355833333333334,
    4.554166666666667,
    5.0075,
    5.460833333333333,
    6.449166666666667,
    6.9025,
    7.355833333333334,
    6.554166666666667,
    7.0075,
    7.460833333333333,
    0.22666666666666666,
    0.48,
    0.7333333333333334,
    0.39416666666666667,
    0.6475,
    0.9008333333333334,
    2.2266666666666666,
    2.48,
    2.7333333333333334,
    2.394166666666667,
    2.6475,
    2.9008333333333334,
];

const MAX_POOL: [f64; 24] = [
    4.6, 5.4, 5.8, 4.7, 5.5, 5.9, 6.6, 7.4, 7.8, 6.7, 7.5, 7.9, 0.2, 0.6, 1.0, 0.3, 0.7, 1.1, 2.2,
    2.6, 3.0, 2.3, 2.7, 3.1,
];

fn ordinary_roi_oracle(device: Device, kind: Kind, atol: f64) -> Result<()> {
    let x = fixture_features(device, kind)?;
    let r = packed(device, kind)?;
    assert!(!x.is_contiguous());
    let y = RoIAlign::new([2, 3], 1.0, 2, true).forward(&x, &r)?;
    assert_eq!(y.size(), [2, 2, 2, 3]);
    assert_eq!((y.kind(), y.device()), (kind, device));
    assert_values(&y, &ALIGNED, atol)?;
    assert_gradient(&x, &y, 24.0, &[(0, 0.79375), (1, 0.6458333333333334), (10, 0.873125)], atol)?;

    let x = fixture_features(device, kind)?;
    let y = roi_align(&x, &r, [2, 3], 1.0, -1, false)?;
    assert_values(&y, &ADAPTIVE, atol)?;
    assert_gradient(&x, &y, 24.0, &[(0, 0.165), (1, 0.37875), (10, 0.4033333333333333)], atol)?;

    let x = fixture_features(device, kind)?;
    let y = RoIPool::new([2, 3], 1.0).forward(&x, &r)?;
    assert_values(&y, &MAX_POOL, atol)?;
    assert_gradient(&x, &y, 24.0, &[(0, 0.0), (10, 1.0), (15, 1.0)], atol)?;
    Ok(())
}

fn position_sensitive_oracle(device: Device, kind: Kind, atol: f64) -> Result<()> {
    let x =
        || Tensor::f_arange(80, (kind, device))?.f_reshape([1, 4, 4, 5])?.f_set_requires_grad(true);
    let r = Tensor::f_from_slice(&[0.3f64, 0.4, 3.7, 2.6, 0.0, 0.0, 3.0, 2.0])?
        .f_reshape([2, 4])?
        .f_to_device(device)?
        .f_to_kind(kind)?;
    let input = x()?;
    let output = PSRoIAlign::new([2, 2], 1.0, 2).forward(&input, &[r.shallow_clone()])?;
    assert_values(&output, &[2.9, 24.6, 48.4, 70.1, 0.9375, 22.375, 45.3125, 66.75], atol)?;
    assert_gradient(
        &input,
        &output,
        8.0,
        &[(0, 0.8146875), (1, 0.5896875), (26, 0.0559375)],
        atol,
    )?;
    let input = x()?;
    let output = PSRoIPool::new([2, 2], 1.0).forward(&input, &[r])?;
    assert_values(&output, &[3.0, 25.0, 48.0, 70.0, 0.5, 21.5, 45.5, 66.5], atol)?;
    assert_gradient(&input, &output, 8.0, &[(0, 0.75), (1, 0.75), (26, 0.0), (27, 0.25)], atol)?;
    Ok(())
}

#[test]
fn ordinary_roi_cpu_torchvision_oracle() -> Result<()> {
    ordinary_roi_oracle(Device::Cpu, Kind::Double, 1e-10)
}

#[test]
fn position_sensitive_cpu_torchvision_oracle() -> Result<()> {
    position_sensitive_oracle(Device::Cpu, Kind::Double, 1e-10)
}

#[test]
fn multiscale_selects_levels_and_restores_box_order() -> Result<()> {
    let fine = Tensor::f_arange(64, (Kind::Double, Device::Cpu))?
        .f_reshape([1, 1, 8, 8])?
        .f_set_requires_grad(true)?;
    let coarse = Tensor::f_arange(16, (Kind::Double, Device::Cpu))?
        .f_reshape([1, 1, 4, 4])?
        .f_add_scalar(100.0)?
        .f_set_requires_grad(true)?;
    let unused = Tensor::f_full([1, 1, 4, 4], 99.0, (Kind::Double, Device::Cpu))?;
    let boxes =
        [Tensor::f_from_slice(&[1.0f64, 1.0, 5.0, 5.0, 0.0, 0.0, 2.0, 2.0])?.f_reshape([2, 4])?];
    let pooler = MultiScaleRoIAlign {
        canonical_scale: 2,
        canonical_level: 0,
        ..MultiScaleRoIAlign::new(["fine", "coarse"], [2, 2], 2)
    };
    let output = pooler.forward(
        &[("fine", &fine), ("ignored", &unused), ("coarse", &coarse)],
        &boxes,
        &[[8, 8]],
    )?;
    assert_values(&output, &[105.0, 106.0, 109.0, 110.0, 4.5, 5.5, 12.5, 13.5], 1e-10)?;
    output.f_sum(Kind::Double)?.f_backward()?;
    assert!((fine.grad().sum(Kind::Double).double_value(&[]) - 4.0).abs() < 1e-10);
    assert!((coarse.grad().sum(Kind::Double).double_value(&[]) - 4.0).abs() < 1e-10);
    Ok(())
}

#[test]
fn out_of_bounds_empty_and_invalid_inputs() -> Result<()> {
    let input = Tensor::f_arange(20, (Kind::Double, Device::Cpu))?
        .f_reshape([1, 1, 4, 5])?
        .f_set_requires_grad(true)?;
    let boxes = Tensor::f_from_slice(&[0.0f64, -8., -8., -3., -3., 0., 0.2, 0.1, 3., 3.])?
        .f_reshape([2, 5])?;
    let aligned = roi_align(&input, &boxes, [2, 2], 1.0, -1, true)?;
    assert_values(&aligned, &[0., 0., 0., 0., 2.11875, 3.51875, 9.275, 10.675], 1e-10)?;
    let pooled = roi_pool(&input, &boxes, [2, 2], 0.5)?;
    assert_values(&pooled, &[0., 0., 0., 0., 6., 7., 11., 12.], 1e-10)?;

    let feature =
        Tensor::f_ones([1, 4, 4, 5], (Kind::Float, Device::Cpu))?.f_set_requires_grad(true)?;
    let empty = Tensor::f_zeros([0, 5], (Kind::Float, Device::Cpu))?;
    let pooled = ps_roi_pool(&feature, &empty, [2, 2], 1.0)?;
    let aligned = ps_roi_align(&feature, &empty, [2, 2], 1.0, 1)?;
    assert_eq!(pooled.size(), [0, 1, 2, 2]);
    assert_eq!(aligned.size(), [0, 1, 2, 2]);
    assert_gradient(&feature, &pooled.f_add(&aligned)?, 0.0, &[(0, 0.0)], 1e-10)?;

    let invalid = Tensor::f_from_slice(&[1.0f64, 0.0, 0.0, 2.0, 2.0])?.f_reshape([1, 5])?;
    assert!(roi_pool(&input, &invalid, [2, 2], 1.0).is_err());
    assert!(ps_roi_align(&input, &boxes, [2, 2], 1.0, 1).is_err());
    assert!(roi_align(&input, &boxes, [0, 2], 1.0, 1, false).is_err());
    Ok(())
}

#[test]
fn half_and_bfloat_output_dtype() -> Result<()> {
    for kind in [Kind::Half, Kind::BFloat16] {
        let feature =
            Tensor::f_ones([1, 4, 4, 4], (kind, Device::Cpu))?.f_set_requires_grad(true)?;
        let boxes = [Tensor::f_from_slice(&[0.0f32, 0.0, 2.0, 2.0])?.f_reshape([1, 4])?];
        for output in [
            roi_align(&feature, &boxes, [2, 2], 1.0, 2, true)?,
            roi_pool(&feature, &boxes, [2, 2], 1.0)?,
            ps_roi_align(&feature, &boxes, [2, 2], 1.0, 2)?,
            ps_roi_pool(&feature, &boxes, [2, 2], 1.0)?,
        ] {
            assert_eq!(output.kind(), kind);
            assert_values(&output, &vec![1.0; output.numel()], 1e-6)?;
        }
    }
    Ok(())
}

#[test]
fn cuda_forward_and_backward_torchvision_oracles() -> Result<()> {
    if Cuda::is_available() {
        ordinary_roi_oracle(Device::Cuda(0), Kind::Float, 1e-5)?;
        position_sensitive_oracle(Device::Cuda(0), Kind::Float, 1e-5)?;
    }
    Ok(())
}

#[test]
fn position_sensitive_pool_border_gradient_matches_forward_window() -> Result<()> {
    let input = Tensor::f_arange(4, (Kind::Double, Device::Cpu))?
        .f_reshape([1, 1, 2, 2])?
        .f_set_requires_grad(true)?;
    let boxes = Tensor::f_from_slice(&[0.0f64, 0., 0., 2., 2.])?.f_reshape([1, 5])?;
    let output = ps_roi_pool(&input, &boxes, [1, 1], 1.0)?;
    // The torchvision forward kernel clips the exclusive upper bound to
    // H-1/W-1, so this bin reads only the top-left pixel.
    assert_values(&output, &[0.0], 1e-10)?;
    output.f_sum(Kind::Double)?.f_backward()?;
    assert_values(&input.grad(), &[1.0, 0.0, 0.0, 0.0], 1e-10)
}
