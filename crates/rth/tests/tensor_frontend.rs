use rth::distributions::{self as d, Distribution};
use rth::quantization::{
    self as q, LinearQuantizationConfig, MinMaxObserver, ObserverConfig, QuantizationMode,
};
use rth::random::{fork_rng, SobolEngine, SobolScramble};
use rth::signal::windows as w;
use rth::{
    masked, nested::JaggedTensor, nn, sparse, Device, Generator, Kind, Layout, Result, Tensor,
};

const DOUBLE: (Kind, Device) = (Kind::Double, Device::Cpu);
const FLOAT: (Kind, Device) = (Kind::Float, Device::Cpu);
static RNG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[test]
fn window_functions_match_periodic_pytorch_reference() -> Result<()> {
    let options = w::WindowOptions { symmetric: false, kind: Kind::Double, ..Default::default() };
    for (window, expected) in [
        (w::cosine(4, options)?, [0.309016994375, 0.809016994375, 1., 0.809016994375]),
        (
            w::exponential(4, None, 1.7, options)?,
            [0.308365167897, 0.555306373002, 1., 0.555306373002],
        ),
        (w::gaussian(4, 1.3, options)?, [0.306225980058, 0.743893062138, 1., 0.743893062138]),
        (w::general_cosine(4, &[0.5, 0.5], options)?, [0., 0.5, 1., 0.5]),
        (w::general_hamming(4, 0.54, options)?, [0.08, 0.54, 1., 0.54]),
        (w::nuttall(4, options)?, [0.0003628, 0.2269824, 1., 0.2269824]),
    ] {
        assert!(window.allclose(&Tensor::from_slice(&expected), 1e-11, 1e-11, false));
    }
    assert_eq!(w::gaussian(0, 1., options)?.size(), [0]);
    assert_eq!(w::nuttall(1, options)?.double_value(&[0]), 1.);
    assert!(w::exponential(3, Some(1.), 1., Default::default()).is_err());
    Ok(())
}

#[test]
fn sobol_state_matches_pytorch() -> Result<()> {
    let mut plain = SobolEngine::new(2, SobolScramble::Disabled)?;
    let expected =
        Tensor::from_slice(&[0f64, 0., 0.5, 0.5, 0.75, 0.25, 0.25, 0.75]).reshape([4, 2]);
    assert!(plain.draw_base2(2, Kind::Double)?.equal(&expected));
    plain.reset()?;
    plain.fast_forward(2)?;
    assert!(plain.draw(2, Kind::Double)?.equal(&expected.narrow(0, 2, 2)));
    assert!(plain.draw_base2(1, Kind::Double).is_err());

    let generator = Generator::new(Device::Cpu, 42)?;
    let mut scrambled = SobolEngine::new(2, SobolScramble::Generator(&generator))?;
    let expected = Tensor::from_slice(&[
        0.9975133538246155f64,
        0.10436639189720154,
        0.11113402433693409,
        0.7879766123369336,
        0.3651878656819463,
        0.35327498987317085,
        0.7434499682858586,
        0.5370968850329518,
    ])
    .reshape([4, 2]);
    assert!(scrambled.draw(4, Kind::Double)?.allclose(&expected, 1e-7, 1e-8, false));
    Ok(())
}

#[test]
fn rng_scope_restores_on_error() -> Result<()> {
    let _rng = RNG_LOCK.lock().unwrap();
    let device = Device::Cpu;
    let generator = Generator::default_for(device)?;
    let result = fork_rng(&[device], || {
        let before = generator.state()?;
        let failure: Result<()> = fork_rng(&[device], || {
            rth::manual_seed(91);
            Err(rth::RthError::Torch("callback failed".into()))
        });
        assert!(failure.is_err());
        assert!(before.equal(&generator.state()?));
        Ok(())
    });
    result
}

#[test]
fn jagged_conversions_keep_gradients_and_row_boundaries() -> Result<()> {
    let input =
        Tensor::from_slice(&[1.0f64, 2., 3., 4., 5., 6.]).reshape([2, 3]).set_requires_grad(true);
    let jagged = JaggedTensor::from_padded(&input, &[1, 0], &[2, 1])?;
    assert_eq!(jagged.offsets(), &[0, 2, 3]);
    let padded = jagged.to_padded(-1., Some(3))?;
    assert!(padded.equal(&Tensor::from_slice(&[2.0f64, 3., -1., 4., -1., -1.]).reshape([2, 3])));
    let narrow = jagged.narrow(&[1, 0], &[1, 1])?;
    assert!(narrow.values().equal(&Tensor::from_slice(&[3.0f64, 4.])));
    let mask = JaggedTensor::from_offset_tensor(
        Tensor::from_slice(&[false, true, true]),
        &jagged.offsets_tensor()?,
    )?;
    let selected = jagged.masked_select(&mask)?;
    assert_eq!(selected.offsets(), &[0, 1, 2]);
    selected.values().f_sum(Kind::Double)?.f_backward()?;
    assert!(input.grad().equal(&Tensor::from_slice(&[0f64, 0., 1., 1., 0., 0.]).reshape([2, 3])));
    assert!(JaggedTensor::from_offsets(Tensor::zeros([3], DOUBLE), vec![0, 4]).is_err());
    Ok(())
}

#[test]
fn native_sparse_invariants_validate_coo_and_compressed_indices() -> Result<()> {
    let values = Tensor::from_slice(&[1., 2.]);
    let coo = Tensor::from_slice(&[0i64, 1, 1, 0]).reshape([2, 2]);
    sparse::check_coo_invariants(&coo, &values, &[2, 2], true)?;
    assert!(sparse::check_coo_invariants(&coo, &values, &[1, 2], true).is_err());
    let rowptr = Tensor::from_slice(&[0i64, 1, 2]);
    let cols = Tensor::from_slice(&[1i64, 0]);
    sparse::check_compressed_invariants(&rowptr, &cols, &values, &[2, 2], Layout::SparseCsr)?;
    assert!(sparse::check_compressed_invariants(
        &rowptr,
        &cols,
        &values,
        &[2, 1],
        Layout::SparseCsr
    )
    .is_err());
    assert!(sparse::to_sparse_semi_structured(&Tensor::zeros([32, 64], FLOAT)).is_err());
    Ok(())
}

#[cfg(feature = "cuda-tests")]
#[test]
fn semi_structured_cutlass_uses_packed_values_and_native_multiplication() -> Result<()> {
    let device = Device::Cuda(0);
    let matrix = Tensor::from_slice(&[1f32, 0., 2., 0.])
        .to_device(device)
        .to_kind(Kind::Half)
        .repeat([32, 16]);
    let packed = sparse::to_sparse_semi_structured(&matrix)?;
    assert_eq!(packed.values().size(), [32, 32]);
    assert_eq!(packed.shape(), [32, 64]);
    let rhs = Tensor::ones([64, 32], (Kind::Half, device));
    let output = packed.mm(&rhs, None)?;
    assert!(output.equal(&matrix.matmul(&rhs)));
    let linear = packed.linear(&rhs.transpose(0, 1).contiguous(), None, None)?;
    assert!(linear.equal(&output.transpose(0, 1)));
    let bias = Tensor::ones([32], (Kind::Half, device));
    let linear = packed.linear(&rhs.transpose(0, 1).contiguous(), Some(&bias), None)?;
    assert!(linear.equal(&(output.transpose(0, 1) + bias)));
    Ok(())
}

#[test]
fn masked_operations_respect_broadcast_and_keep_empty_softmax_gradients_finite() -> Result<()> {
    let input =
        Tensor::from_slice(&[1.0f64, 9., 3., 2., 8., 4.]).reshape([2, 3]).set_requires_grad(true);
    let mask = Tensor::from_slice(&[true, false, true, false, false, false]).reshape([2, 3]);
    assert!(
        masked::sum(&input, &mask, &[1], false, None)?.equal(&Tensor::from_slice(&[4.0f64, 0.]))
    );
    assert!(masked::prod(&input, &mask, 1, false, None)?.equal(&Tensor::from_slice(&[3.0f64, 1.])));
    let mean = masked::mean(&input, &mask, &[1], false, None)?;
    assert_eq!(mean.double_value(&[0]), 2.);
    assert!(mean.double_value(&[1]).is_nan());
    let variance = masked::var(&input, &mask, &[1], 1, false)?;
    assert_eq!(variance.double_value(&[0]), 2.);
    let output = masked::softmax(&input, &mask, 1, None)?;
    assert_eq!(output.double_value(&[0, 1]), 0.);
    assert!(output.get(1).equal(&Tensor::zeros([3], DOUBLE)));
    output.f_sum(Kind::Double)?.f_backward()?;
    assert!(input.grad().isfinite().all().int64_value(&[]) != 0);
    let normalized =
        masked::normalize(&input, &Tensor::from_slice(&[true, false, true]), 2., 1, 1e-12)?;
    assert_eq!(normalized.double_value(&[1, 1]), 0.);
    let ints = Tensor::from_slice(&[i64::MIN + 5, i64::MAX]).reshape([1, 2]);
    let valid = Tensor::from_slice(&[true, false]);
    assert_eq!(masked::amax(&ints, &valid, &[1], false)?.int64_value(&[0]), i64::MIN + 5);
    Ok(())
}

#[test]
fn distribution_shapes_densities_kl_and_reparameterized_gradients() -> Result<()> {
    let _rng = RNG_LOCK.lock().unwrap();
    let mut loc = Tensor::from_slice(&[1.0f64, 2.]).set_requires_grad(true);
    let normal = d::Normal::new(&loc, &Tensor::from(2.0f64))?;
    let samples = normal.rsample(&[3, 4])?;
    assert_eq!(samples.size(), [3, 4, 2]);
    samples.f_sum(Kind::Double)?.f_backward()?;
    assert!(loc.grad().equal(&Tensor::from_slice(&[12.0f64, 12.])));
    loc.zero_grad();
    assert_eq!(normal.batch_shape(), [2]);
    normal.log_prob(&Tensor::zeros([2], DOUBLE))?.f_sum(Kind::Double)?.f_backward()?;
    assert!(loc.grad().equal(&Tensor::from_slice(&[-0.25f64, -0.5])));
    let centered = d::Normal::new(&Tensor::from(0.0f64), &Tensor::from(2.0f64))?;
    let kl = d::kl_divergence(&normal, &centered)?;
    assert!(kl.allclose(&Tensor::from_slice(&[0.125f64, 0.5]), 1e-10, 1e-10, false));

    let log_normal = d::Transformed { base: centered, transform: d::ExpTransform };
    let density = log_normal.log_prob(&Tensor::from_slice(&[1.0f64, 0.]))?;
    assert!((density.double_value(&[0]) + (2. * std::f64::consts::TAU.sqrt()).ln()).abs() < 1e-12);
    assert_eq!(density.double_value(&[1]), f64::NEG_INFINITY);

    let categorical =
        d::Categorical::new(&Tensor::from_slice(&[1.0f64, 3., 3., 1.]).reshape([2, 2]))?;
    let prob = categorical.log_prob(&Tensor::from_slice(&[1i64, 0]))?.f_exp()?;
    assert!(prob.equal(&Tensor::from_slice(&[0.75f64, 0.75])));
    assert!(categorical.rsample(&[]).is_err());

    let gamma = d::Gamma::new(&Tensor::from(2.0f64), &Tensor::from(3.0f64))?;
    let density = gamma.log_prob(&Tensor::from(0.5f64))?.double_value(&[]);
    assert!((density - (4.5f64.ln() - 1.5)).abs() < 1e-12);
    let dirichlet = d::Dirichlet::new(&Tensor::from_slice(&[2.0f64, 3., 4.]))?;
    assert_eq!(dirichlet.event_shape(), [3]);
    assert!(
        (dirichlet.log_prob(&Tensor::from_slice(&[0.2f64, 0.3, 0.5]))?.double_value(&[])
            - 7.56f64.ln())
        .abs()
            < 1e-12
    );
    Ok(())
}

#[test]
fn calibration_qat_and_native_quantized_linear_execute() -> Result<()> {
    let mut observer = MinMaxObserver::new(ObserverConfig::default())?;
    observer.observe(&Tensor::from_slice(&[-1f32, 1.]))?;
    observer.observe(&Tensor::from_slice(&[-2f32, 3.]))?;
    let params = observer.calculate_qparams()?;
    assert!((params.scales.double_value(&[]) - 5. / 255.).abs() < 1e-8);
    assert_eq!(params.zero_points.int64_value(&[]), 102);

    let weight = Tensor::from_slice(&[1.0f32, 0., 0., 2.]).reshape([2, 2]).set_requires_grad(true);
    let linear = nn::Linear { ws: weight, bs: Some(Tensor::from_slice(&[0.1f32, -0.2])) };
    let input = Tensor::from_slice(&[1f32, 2., -1., -2.]).reshape([2, 2]);
    let mut calibrated = q::prepare_linear(
        &linear,
        LinearQuantizationConfig::default(),
        QuantizationMode::Calibration,
    )?;
    assert!(calibrated.convert().is_err());
    let reference = calibrated.forward(&input)?;
    let inference = calibrated.convert()?;
    assert_eq!(inference.forward_quantized(&input)?.kind(), Kind::QUInt8);
    assert!(inference.forward(&input)?.allclose(&reference, 0.02, 0.04, false));

    let mut qat =
        q::prepare_linear(&linear, LinearQuantizationConfig::default(), QuantizationMode::Qat)?;
    qat.forward(&input)?.f_sum(Kind::Float)?.f_backward()?;
    assert!(linear.ws.grad().defined());
    assert!(linear.ws.grad().isfinite().all().int64_value(&[]) != 0);
    Ok(())
}
