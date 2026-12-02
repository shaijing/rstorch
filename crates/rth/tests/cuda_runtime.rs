use rth::Cuda;

#[test]
fn runtime_errors_for_invalid_device() {
    assert!(Cuda::device_properties(Cuda::device_count().max(0) as usize).is_err());
    assert!(Cuda::memory_stats(usize::MAX).is_err());
    assert!(Cuda::set_per_process_memory_fraction(0, f64::NAN).is_err());
    if !Cuda::runtime_is_available() {
        assert!(Cuda::device_properties(0).is_err());
        assert!(Cuda::memory_stats(0).is_err());
    }
}

#[cfg(feature = "cuda-tests")]
mod gpu {
    use super::Cuda;
    use rth::cuda::{CudaCaptureMode, CudaGraph};
    use rth::{CudaStream, Device, Kind, Result, RthError, Tensor};
    use std::sync::Mutex;

    static CUDA_TEST: Mutex<()> = Mutex::new(());

    #[test]
    fn allocator_stats_and_device_properties() -> Result<()> {
        let _lock = CUDA_TEST.lock().unwrap();
        assert!(Cuda::runtime_is_available());
        let device = 0;
        let props = Cuda::device_properties(device)?;
        assert!(!props.name.is_empty());
        assert!(props.compute_capability.0 > 0 && props.multiprocessor_count > 0);
        assert!(props.total_memory > 0 && props.max_threads_per_block >= props.warp_size);

        Cuda::empty_cache()?;
        Cuda::reset_peak_memory_stats(device)?;
        Cuda::reset_accumulated_memory_stats(device)?;
        let before = Cuda::memory_stats(device)?;
        let data = Tensor::f_ones([1 << 20], (Kind::Float, Device::Cuda(device)))?;
        let live = Cuda::memory_stats(device)?;
        assert!(
            live.allocated_bytes.aggregate.current
                >= before.allocated_bytes.aggregate.current + (4 << 20)
        );
        assert!(live.allocated_bytes.aggregate.peak >= live.allocated_bytes.aggregate.current);
        assert!(live.reserved_bytes.aggregate.current >= live.allocated_bytes.aggregate.current);
        Cuda::empty_cache()?;
        assert_eq!(
            Cuda::memory_stats(device)?.allocated_bytes.aggregate.current,
            live.allocated_bytes.aggregate.current
        );
        drop(data);
        Cuda::synchronize(device as i64);
        Cuda::empty_cache()?;
        let after = Cuda::memory_stats(device)?;
        assert_eq!(
            after.allocated_bytes.aggregate.current,
            before.allocated_bytes.aggregate.current
        );
        assert!(after.reserved_bytes.aggregate.current <= live.reserved_bytes.aggregate.current);
        Cuda::reset_peak_memory_stats(device)?;
        Cuda::reset_accumulated_memory_stats(device)?;
        let reset = Cuda::memory_stats(device)?.allocated_bytes.aggregate;
        assert_eq!(reset.current, reset.peak);
        assert_eq!((reset.allocated, reset.freed), (0, 0));

        let old_fraction = Cuda::per_process_memory_fraction(device)?;
        Cuda::set_per_process_memory_fraction(device, 0.75)?;
        let fraction = Cuda::per_process_memory_fraction(device);
        Cuda::set_per_process_memory_fraction(device, old_fraction)?;
        assert!((fraction? - 0.75).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn graph_replays_with_new_inputs_and_ends_after_error() -> Result<()> {
        let _lock = CUDA_TEST.lock().unwrap();
        let stream = CudaStream::pooled(0, false)?;
        let (mut input, mut output) = stream.with_current(|| -> Result<_> {
            let options = (Kind::Float, Device::Cuda(0));
            Ok((Tensor::f_ones([32], options)?, Tensor::f_zeros([32], options)?))
        })??;
        stream.with_current(|| output.f_copy_(&input.f_add_scalar(2.)?))??;
        stream.synchronize()?;

        let failed = unsafe {
            CudaGraph::capture_with_mode(&stream, CudaCaptureMode::ThreadLocal, || -> Result<()> {
                output.f_copy_(&input.f_add_scalar(2.)?)?;
                Err(RthError::Torch("abort graph callback".into()))
            })
        };
        assert!(matches!(failed, Err(error) if error.to_string().contains("abort graph callback")));

        let (mut graph, ()) =
            unsafe { CudaGraph::capture(&stream, || output.f_copy_(&input.f_add_scalar(2.)?)) }?;
        for value in [3., 8.] {
            stream.with_current(|| -> Result<()> {
                let _ = input.f_fill_(value)?;
                unsafe { graph.replay()? };
                Ok(())
            })??;
            stream.synchronize()?;
            assert_eq!(output.f_double_value(&[0])?, value + 2.);
        }
        unsafe { graph.reset()? };
        assert!(unsafe { graph.replay() }.is_err());
        Ok(())
    }
}
