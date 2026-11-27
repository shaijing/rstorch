use tch::{Device, Generator, Kind, MemoryFormat, Tensor};

#[test]
fn generator_state_replays_sampling() -> tch::Result<()> {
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

fn tensor_uniform(generator: &Generator) -> tch::Result<()> {
    let mut tensor = Tensor::zeros([8], (Kind::Float, Device::Cpu));
    let sampled = tensor.f_uniform_with_generator_(1., 2., Some(generator))?;
    assert!(sampled.min().double_value(&[]) >= 1.);
    assert!(sampled.max().double_value(&[]) < 2.);
    Ok(())
}

#[test]
fn configured_activation_and_foreach_clone() -> tch::Result<()> {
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
fn fused_sgd_and_batch_amp() -> tch::Result<()> {
    let params = [Tensor::from_slice(&[1f32, 2.])];
    let grads = [Tensor::from_slice(&[2f32, 4.])];
    Tensor::f_internal_fused_sgd_(
        &params,
        &grads,
        &[],
        0.,
        0.,
        0.125,
        0.,
        false,
        false,
        true,
        None,
        None,
    )?;
    assert!(params[0].equal(&Tensor::from_slice(&[0.75f32, 1.5])));
    let found_inf = Tensor::from(0f32);
    let inv_scale = Tensor::from(0.5f32);
    let (unscaled, found_inf_out) = Tensor::f_internal_amp_foreach_non_finite_check_and_unscale(
        &params, &found_inf, &inv_scale,
    )?;
    assert!(unscaled[0].equal(&Tensor::from_slice(&[0.375f32, 0.75])));
    assert_eq!(found_inf_out.double_value(&[]), 0.);
    assert!(params[0].equal(&Tensor::from_slice(&[0.75f32, 1.5])));
    Tensor::f_internal_amp_foreach_non_finite_check_and_unscale_(&params, &found_inf, &inv_scale)?;
    assert!(params[0].equal(&Tensor::from_slice(&[0.375f32, 0.75])));
    assert_eq!(found_inf.double_value(&[]), 0.);
    Ok(())
}

#[test]
#[cfg(feature = "cuda-tests")]
fn cuda_stream_record_and_event_timing() -> tch::Result<()> {
    use tch::{Cuda, CudaEvent, CudaStream};
    if !Cuda::is_available() {
        return Ok(());
    }
    let default = CudaStream::current(0)?;
    let stream = CudaStream::pooled(0, false)?;
    let mut start = CudaEvent::new(true)?;
    let mut end = CudaEvent::new(true)?;
    let tensor = Tensor::zeros([4], (Kind::Float, Device::Cuda(0)));
    start.record(&default)?;
    start.wait(&stream)?;
    stream.with_current(|| -> tch::Result<()> {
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
fn flash_attention_mixed_return() -> tch::Result<()> {
    if !tch::Cuda::is_available() {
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
