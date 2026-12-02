use rth::{Device, Generator, Kind, MemoryFormat, Tensor};

#[test]
fn generated_assert_async() -> rth::Result<()> {
    Tensor::from(1i64).f_internal_assert_async()?;
    let error =
        Tensor::from(0i64).f_internal_assert_async_msg("expected a nonzero tensor").unwrap_err();
    assert!(error.to_string().contains("expected a nonzero tensor"));
    Ok(())
}

#[test]
fn generated_cumulative_extrema_helpers() -> rth::Result<()> {
    let input = Tensor::from_slice(&[3i64, 1, 4, 2]);
    let mut values = Tensor::zeros([4], (Kind::Int64, Device::Cpu));
    let mut indices = Tensor::zeros_like(&values);

    input.f_internal_cummin_helper(&mut values, &mut indices, 0)?;
    assert!(values.equal(&Tensor::from_slice(&[3i64, 1, 1, 1])));
    assert!(indices.equal(&Tensor::from_slice(&[0i64, 1, 1, 1])));

    input.f_internal_cummax_helper(&mut values, &mut indices, 0)?;
    assert!(values.equal(&Tensor::from_slice(&[3i64, 3, 4, 4])));
    assert!(indices.equal(&Tensor::from_slice(&[0i64, 0, 2, 2])));
    Ok(())
}

#[test]
fn generated_sparse_coo_validation() -> rth::Result<()> {
    let indices = Tensor::from_slice(&[0i64, 1]).reshape([1, 2]);
    let values = Tensor::from_slice(&[1f32, 2.]);
    Tensor::f_internal_validate_sparse_coo_tensor_args(&indices, &values, [2], true, false)?;
    assert!(Tensor::f_internal_validate_sparse_coo_tensor_args(
        &indices,
        &values,
        [1],
        true,
        false,
    )
    .is_err());
    Ok(())
}

#[test]
fn generator_state_replays_sampling() -> rth::Result<()> {
    let mut generator = Generator::new(Device::Cpu, 123)?;
    let state = generator.state()?;
    let options = (Kind::Int64, Device::Cpu);
    let first = Tensor::f_randperm_generator(32, Some(&generator), options)?;
    tensor_uniform(&generator)?;
    generator.set_state(&state)?;
    let replay = Tensor::f_randperm_generator(32, Some(&generator), options)?;
    assert!(first.equal(&replay));
    Ok(())
}

fn tensor_uniform(generator: &Generator) -> rth::Result<()> {
    let mut tensor = Tensor::zeros([8], (Kind::Float, Device::Cpu));
    let sampled = tensor.f_uniform_with_generator_(1., 2., Some(generator))?;
    assert!(sampled.min().double_value(&[]) >= 1.);
    assert!(sampled.max().double_value(&[]) < 2.);
    Ok(())
}

#[test]
fn configured_activation_and_foreach_clone() -> rth::Result<()> {
    let tensor = Tensor::from_slice(&[-4f32, 2.]);
    let explicit = tensor.f_leaky_relu_with_params(0.25)?;
    assert!(explicit.equal(&Tensor::from_slice(&[-1f32, 2.])));

    let input = Tensor::zeros([2, 3, 4, 5], (Kind::Float, Device::Cpu));
    let cloned = Tensor::f_internal_foreach_clone_with_memory_format(
        &[input],
        Some(MemoryFormat::ChannelsLast),
    )?;
    assert_eq!(cloned[0].stride(), [60, 1, 15, 3]);
    Ok(())
}

#[test]
fn fused_sgd_and_batch_amp() -> rth::Result<()> {
    let mut params = [Tensor::from_slice(&[1f32, 2.])];
    let mut grads = [Tensor::from_slice(&[2f32, 4.])];
    Tensor::f_internal_fused_sgd_(
        &mut params,
        &mut grads,
        &mut [],
        0.,
        0.,
        0.125,
        0.,
        false,
        false,
        true,
        None::<Tensor>,
        None,
    )?;
    assert!(params[0].equal(&Tensor::from_slice(&[0.75f32, 1.5])));
    let mut found_inf = Tensor::from(0f32);
    let inv_scale = Tensor::from(0.5f32);
    let (unscaled, found_inf_out) = Tensor::f_internal_amp_foreach_non_finite_check_and_unscale(
        &params, &found_inf, &inv_scale,
    )?;
    assert!(unscaled[0].equal(&Tensor::from_slice(&[0.375f32, 0.75])));
    assert_eq!(found_inf_out.double_value(&[]), 0.);
    assert!(params[0].equal(&Tensor::from_slice(&[0.75f32, 1.5])));
    Tensor::f_internal_amp_foreach_non_finite_check_and_unscale_(
        &mut params,
        &mut found_inf,
        &inv_scale,
    )?;
    assert!(params[0].equal(&Tensor::from_slice(&[0.375f32, 0.75])));
    assert_eq!(found_inf.double_value(&[]), 0.);
    Ok(())
}

#[test]
#[cfg(feature = "cuda-tests")]
fn cuda_stream_record_and_event_timing() -> rth::Result<()> {
    use rth::{Cuda, CudaEvent, CudaStream};
    if !Cuda::is_available() {
        return Ok(());
    }
    let default = CudaStream::current(0)?;
    let stream = CudaStream::pooled(0, false)?;
    let mut start = CudaEvent::new(true)?;
    let mut end = CudaEvent::new(true)?;
    let mut tensor = Tensor::zeros([4], (Kind::Float, Device::Cuda(0)));
    start.record(&default)?;
    start.wait(&stream)?;
    stream.with_current(|| -> rth::Result<()> {
        assert_eq!(CudaStream::current(0)?.raw_handle()?, stream.raw_handle()?);
        tensor.f_record_stream(&stream)?;
        end.record(&stream)
    })??;
    assert_eq!(CudaStream::current(0)?.raw_handle()?, default.raw_handle()?);
    end.synchronize()?;
    assert!(end.query()?);
    assert!(start.elapsed_ms(&end)? >= 0.);
    Ok(())
}

#[test]
#[cfg(feature = "cuda-tests")]
fn flash_attention_mixed_return() -> rth::Result<()> {
    if !rth::Cuda::is_available() {
        return Ok(());
    }
    let q = Tensor::ones([1, 2, 8, 32], (Kind::Half, Device::Cuda(0)));
    let backend =
        Tensor::f_internal_fused_sdp_choice::<&Tensor>(&q, &q, &q, None, 0., false, None, false)?;
    if backend != 1 {
        // Flash availability depends on the GPU and the LibTorch build.
        return Ok(());
    }
    let (output, logsumexp, _, _, max_q, max_k, _, _, _) =
        Tensor::f_internal_scaled_dot_product_flash_attention(&q, &q, &q, 0., false, false, None)?;
    assert!(output.equal(&q));
    assert_eq!(logsumexp.size(), [1, 2, 8]);
    assert_eq!((max_q, max_k), (8, 8));
    Ok(())
}

#[test]
fn generated_norms_gradient_and_normal_sampling() -> rth::Result<()> {
    let vector = Tensor::from_slice(&[3f32, 4.]);
    assert_eq!(vector.f_linalg_vector_norm(2, 0, false, None)?.double_value(&[]), 5.);
    assert_eq!(vector.f_linalg_powsum(2, 0, false, None)?.double_value(&[]), 25.);
    let matrix = vector.reshape([1, 2]);
    assert_eq!(
        matrix.f_linalg_matrix_norm_str_ord("fro", [0, 1], false, None)?.double_value(&[]),
        5.
    );

    let spacing = rth::Scalar::float(2.);
    let ramp = Tensor::from_slice(&[0f32, 2., 4.]);
    let derivatives = ramp.f_gradient_scalarint(Some(&spacing), 0, 1)?;
    assert!(derivatives[0].equal(&Tensor::ones_like(&ramp)));

    let generator = Generator::new(Device::Cpu, 1)?;
    let mut out = Tensor::empty_like(&vector);
    assert!(Tensor::f_normal(&vector, 0., Some(&generator))?.equal(&vector));
    let _ = Tensor::f_normal_tensor_float_out(&mut out, &vector, 0., Some(&generator))?;
    assert!(out.equal(&vector));
    Ok(())
}

#[test]
fn generated_backward_mask_controls_outputs() -> rth::Result<()> {
    let x = Tensor::from_slice(&[1f32, 2., 3.]).view([1, 3]);
    let weight = Tensor::ones([3], (Kind::Float, Device::Cpu));
    let bias = Tensor::zeros_like(&weight);
    let (_, mean, rstd) = x.f_native_layer_norm([3], Some(&weight), Some(&bias), 1e-5)?;
    let (dx, dw, db) = x.f_native_layer_norm_backward(
        &Tensor::ones_like(&x),
        [3],
        &mean,
        &rstd,
        Some(&weight),
        Some(&bias),
        [true, false, true],
    )?;
    assert!(dx.defined());
    assert!(!dw.defined());
    assert!(db.equal(&weight));
    Ok(())
}

#[test]
fn generated_nested_and_jagged_ops() -> rth::Result<()> {
    let parts = [Tensor::from_slice(&[1f32]), Tensor::from_slice(&[2f32, 3.])];
    let nested = Tensor::f_internal_nested_tensor_from_tensor_list(
        &parts,
        None,
        None,
        Some(Device::Cpu),
        None,
    )?;
    let sizes = nested.f_internal_nested_tensor_size()?;
    assert!(sizes.equal(&Tensor::from_slice(&[1i64, 2]).view([2, 1])));
    let values = Tensor::from_slice(&[1f32, 2., 3.]);
    let offsets = [Tensor::from_slice(&[0i64, 1, 3])];
    let padded = Tensor::f_internal_jagged_to_padded_dense_forward(&values, &offsets, [2], -1.)?;
    assert!(padded.equal(&Tensor::from_slice(&[1f32, -1., 2., 3.]).view([2, 2])));
    assert!(Tensor::f_internal_padded_dense_to_jagged_forward(&padded, &offsets, 3)?.equal(&values));
    Ok(())
}

#[test]
fn generated_storage_and_enum_returns() -> rth::Result<()> {
    let source = Tensor::from_slice(&[1f32, 2., 3.]);
    let storage = source.f_storage()?;
    drop(source);
    let mut view = Tensor::zeros([1], (Kind::Float, Device::Cpu));
    let _ = view.f_set_source_storage_storage_offset_(&storage, 1, [2], [1])?;
    drop(storage);
    assert!(view.equal(&Tensor::from_slice(&[2f32, 3.])));
    assert_eq!(Tensor::f_promote_types(Kind::Int64, Kind::Float)?, Kind::Float);
    assert_eq!(Tensor::f_result_type(&view, &Tensor::from(1i64))?, Kind::Float);
    let quantized = view.f_quantize_per_tensor(0.1, 0, Kind::QInt8)?;
    assert_eq!(quantized.f_qscheme()?, rth::QScheme::PerTensorAffine);
    Ok(())
}

#[test]
#[cfg(feature = "cuda-tests")]
fn generated_cufft_cache_queries() -> rth::Result<()> {
    if rth::Cuda::is_available() {
        let size = Tensor::f_internal_cufft_get_plan_cache_size(0)?;
        let max = Tensor::f_internal_cufft_get_plan_cache_max_size(0)?;
        assert!((0..=max).contains(&size));
    }
    Ok(())
}

#[test]
fn generated_scalar_return_has_independent_ownership() -> rth::Result<()> {
    let input = Tensor::from(42i64);
    let scalar = input.f_item()?;
    assert_eq!(input.f_internal_local_scalar_dense()?.to_int()?, 42);
    drop(input);
    assert_eq!(scalar.to_int()?, 42);
    assert_eq!(Tensor::from(1.25f64).f_item()?.to_float()?, 1.25);
    assert!(Tensor::from_slice(&[1i64, 2]).f_item().is_err());
    Ok(())
}

#[test]
fn generated_call_uses_the_expected_add_overload_and_tensor_options() -> rth::Result<()> {
    let left = Tensor::f_zeros([2], (Kind::Int64, Device::Cpu))?;
    let right = Tensor::from_slice(&[2i64, 3]);
    assert!(left.f_add(&right)?.equal(&right));
    let scaled = left.f_add_tensor_with_alpha(&right, 3i64)?;
    assert!(scaled.equal(&Tensor::from_slice(&[6i64, 9])));
    let mut out = Tensor::zeros_like(&left);
    let result = left.f_add_out(&mut out, &right)?;
    assert!(out.equal(&right));
    assert!(result.equal(&out));
    Ok(())
}
