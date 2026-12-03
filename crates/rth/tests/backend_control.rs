use rth::backends::{
    self, CuBlasReductionPrecision, CuBlasReductionType, Determinism, DeterministicAlgorithms,
    Float32Backend, Float32MatmulPrecision, Float32Operation, Float32Precision,
};
use rth::{Accelerator, Device, Kind, Result, Tensor};

#[test]
fn meta_tensors_preserve_device_through_operations() -> Result<()> {
    let input = Tensor::f_ones([2, 3], (Kind::Float, Device::Meta))?;
    let output = input.f_matmul(&Tensor::f_ones([3, 5], (Kind::Float, Device::Meta))?)?;
    assert_eq!(output.size(), [2, 5]);
    assert_eq!(output.f_device()?, Device::Meta);
    let moved = Tensor::f_zeros([1, 2], (Kind::Double, Device::Cpu))?.f_to_device(Device::Meta)?;
    assert_eq!(moved.device(), Device::Meta);
    assert_eq!(moved.kind(), Kind::Double);
    assert!(Tensor::f_empty([1], (Kind::Float, Device::Cuda(256))).is_err());
    assert!(Tensor::f_empty([1], (Kind::Float, Device::Xpu(256))).is_err());
    assert!(Tensor::f_empty([1], (Kind::Float, Device::Mtia(256))).is_err());
    Ok(())
}

#[test]
fn backend_policies_round_trip_and_control_deterministic_filling() -> Result<()> {
    let old_determinism = backends::determinism()?;
    let old_matmul = backends::float32_matmul_precision()?;
    let old_cuda = backends::float32_precision(Float32Backend::Cuda, Float32Operation::Matmul)?;
    let old_reduction = backends::cublas_reduction_precision(CuBlasReductionType::Fp16)?;
    let old_sdpa = backends::allow_reduced_precision_math_sdpa()?;

    let result = (|| -> Result<_> {
        let config = Determinism {
            algorithms: DeterministicAlgorithms::Error,
            cudnn: true,
            onednn: true,
            fill_uninitialized_memory: true,
        };
        backends::set_determinism(config)?;
        let actual = backends::determinism()?;
        let initialized = Tensor::f_empty([1], (Kind::Float, Device::Cpu))?.f_double_value(&[0])?;
        backends::set_determinism(Determinism {
            algorithms: DeterministicAlgorithms::Warn,
            ..config
        })?;
        let warn = backends::determinism()?.algorithms;

        backends::set_float32_matmul_precision(Float32MatmulPrecision::High)?;
        let matmul = backends::float32_matmul_precision()?;
        backends::set_float32_precision(
            Float32Backend::Cuda,
            Float32Operation::Matmul,
            Float32Precision::Tf32,
        )?;
        let precision =
            backends::float32_precision(Float32Backend::Cuda, Float32Operation::Matmul)?;
        backends::set_cublas_reduction_precision(
            CuBlasReductionType::Fp16,
            CuBlasReductionPrecision::FullPrecisionWithoutSplitK,
        )?;
        let reduction = backends::cublas_reduction_precision(CuBlasReductionType::Fp16)?;
        backends::set_allow_reduced_precision_math_sdpa(!old_sdpa)?;
        let sdpa = backends::allow_reduced_precision_math_sdpa()?;
        Ok((config, actual, initialized, warn, matmul, precision, reduction, sdpa))
    })();

    backends::set_determinism(old_determinism)?;
    backends::set_float32_matmul_precision(old_matmul)?;
    backends::set_float32_precision(Float32Backend::Cuda, Float32Operation::Matmul, old_cuda)?;
    backends::set_cublas_reduction_precision(CuBlasReductionType::Fp16, old_reduction)?;
    backends::set_allow_reduced_precision_math_sdpa(old_sdpa)?;
    let (config, actual, initialized, warn, matmul, precision, reduction, sdpa) = result?;
    assert_eq!(actual, config);
    assert!(initialized.is_nan());
    assert_eq!(warn, DeterministicAlgorithms::Warn);
    assert_eq!(matmul, Float32MatmulPrecision::High);
    assert_eq!(precision, Float32Precision::Tf32);
    assert_eq!(reduction, CuBlasReductionPrecision::FullPrecisionWithoutSplitK);
    assert_ne!(sdpa, old_sdpa);
    Ok(())
}

#[test]
fn accelerator_checks_invalid_index() -> Result<()> {
    assert!(Accelerator::set_device_index(usize::MAX).is_err());
    assert!(Accelerator::synchronize(Some(Accelerator::device_count()?)).is_err());
    if !Accelerator::is_available()? {
        assert!(Accelerator::current()?.is_none());
        assert!(Accelerator::current_stream(None).is_err());
        Accelerator::empty_cache()?;
    }
    Ok(())
}

#[cfg(feature = "cuda-tests")]
#[test]
fn unified_accelerator_uses_cuda_streams_and_allocator() -> Result<()> {
    assert_eq!(Accelerator::current()?, Some(Device::Cuda(0)));
    let index = Accelerator::device_index()?;
    Accelerator::set_device_index(index)?;
    let previous = Accelerator::current_stream(None)?;
    let stream = Accelerator::pooled_stream(Some(index), false)?;
    assert_eq!(stream.device()?, Device::Cuda(index));
    Accelerator::set_current_stream(&stream)?;
    let current = Accelerator::current_stream(None)?;
    Accelerator::set_current_stream(&previous)?;

    let before = Accelerator::memory_stats(None)?.allocated_bytes.aggregate.current;
    let tensor =
        stream.with_current(|| Tensor::f_zeros([4096], (Kind::Float, Device::Cuda(index))))??;
    current.synchronize()?;
    assert!(current.query()?);
    let after = Accelerator::memory_stats(Some(index))?;
    assert!(after.allocated_bytes.aggregate.current >= before + 4096 * 4);
    let info = Accelerator::memory_info(None)?;
    assert!(info.total_bytes >= info.free_bytes && info.free_bytes > 0);
    match Accelerator::device_capabilities(None) {
        Ok(capabilities) => assert!(capabilities.supports(Kind::Float)),
        Err(error) => {
            assert!(error.to_string().contains("doesn't support getting device capabilities"))
        }
    }
    drop(tensor);
    Accelerator::synchronize(None)?;
    Accelerator::reset_peak_memory_stats(None)?;
    Accelerator::reset_accumulated_memory_stats(None)?;
    Accelerator::empty_cache()?;
    Accelerator::empty_host_cache()?;
    Ok(())
}

#[test]
fn invalid_thread_counts_return_contextual_errors() {
    use std::error::Error;

    for (result, operation) in [
        (rth::try_set_num_threads(0), "intra-op"),
        (rth::try_set_num_interop_threads(0), "inter-op"),
    ] {
        let err = result.unwrap_err();
        assert!(err.to_string().contains(operation));
        assert!(matches!(
            err.source().and_then(|err| err.downcast_ref()),
            Some(rth::RthError::Torch(_))
        ));
    }
}
