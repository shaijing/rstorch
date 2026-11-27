use crate::{Device, Result, TchError, Tensor};
use std::ffi::c_void;
use torch_sys::*;

fn cuda_index(device: usize) -> Result<i32> {
    i8::try_from(device)
        .map(i32::from)
        .map_err(|_| TchError::Torch(format!("invalid CUDA device: {device}")))
}

/// A LibTorch random-number generator that can be supplied to sampling operators.
pub struct Generator {
    pub(super) handle: *mut C_generator,
}

impl Generator {
    /// Creates an independent generator seeded with `seed`.
    pub fn new(device: Device, seed: u64) -> Result<Self> {
        Self::create(device, seed, false)
    }

    /// Returns a handle to the shared default generator for `device`.
    pub fn default_for(device: Device) -> Result<Self> {
        Self::create(device, 0, true)
    }

    fn create(device: Device, seed: u64, default: bool) -> Result<Self> {
        let device = match device {
            Device::Cuda(index) => cuda_index(index)?,
            device => device.c_int(),
        };
        let handle = unsafe_torch_err!(at_generator_new(device, seed, i32::from(default)));
        Ok(Self { handle })
    }

    pub fn manual_seed(&mut self, seed: u64) -> Result<()> {
        unsafe_torch_err!(at_generator_seed(self.handle, seed));
        Ok(())
    }

    pub fn state(&self) -> Result<Tensor> {
        let c_tensor = unsafe_torch_err!(at_generator_get_state(self.handle));
        Ok(Tensor { c_tensor })
    }

    pub fn set_state(&mut self, state: &Tensor) -> Result<()> {
        unsafe_torch_err!(at_generator_set_state(self.handle, state.c_tensor));
        Ok(())
    }
}

impl Drop for Generator {
    fn drop(&mut self) {
        unsafe { at_generator_free(self.handle) };
    }
}

/// A handle to a CUDA stream owned by LibTorch.
pub struct CudaStream {
    pub(super) handle: *mut C_stream,
}

impl CudaStream {
    pub fn current(device: usize) -> Result<Self> {
        Self::new(device, 0, false)
    }

    pub fn default_for(device: usize) -> Result<Self> {
        Self::new(device, 1, false)
    }

    pub fn pooled(device: usize, high_priority: bool) -> Result<Self> {
        Self::new(device, 2, high_priority)
    }

    fn new(device: usize, source: i32, high_priority: bool) -> Result<Self> {
        let handle = unsafe_torch_err!(at_cuda_stream_new(
            cuda_index(device)?,
            source,
            i32::from(high_priority)
        ));
        Ok(Self { handle })
    }

    pub fn query(&self) -> Result<bool> {
        Ok(unsafe_torch_err!(at_cuda_stream_query(self.handle)) != 0)
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe_torch_err!(at_cuda_stream_synchronize(self.handle));
        Ok(())
    }

    pub fn raw_handle(&self) -> Result<*mut c_void> {
        Ok(unsafe_torch_err!(at_cuda_stream_raw(self.handle)))
    }

    /// Makes this stream current for the duration of the closure on this thread.
    pub fn with_current<T>(&self, f: impl FnOnce() -> T) -> Result<T> {
        struct RestoreStream(*mut c_void);
        impl Drop for RestoreStream {
            fn drop(&mut self) {
                unsafe { at_cuda_stream_unguard(self.0) };
            }
        }
        let _guard = RestoreStream(unsafe_torch_err!(at_cuda_stream_guard(self.handle)));
        Ok(f())
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        unsafe { at_cuda_stream_free(self.handle) };
    }
}

/// A CUDA event for stream synchronization and optional timing.
pub struct CudaEvent {
    handle: *mut C_event,
}

impl CudaEvent {
    pub fn new(timing: bool) -> Result<Self> {
        let handle = unsafe_torch_err!(at_cuda_event_new(i32::from(timing)));
        Ok(Self { handle })
    }

    pub fn record(&mut self, stream: &CudaStream) -> Result<()> {
        unsafe_torch_err!(at_cuda_event_record(self.handle, stream.handle));
        Ok(())
    }

    /// Makes the stream wait for this event without blocking the calling thread.
    pub fn wait(&self, stream: &CudaStream) -> Result<()> {
        unsafe_torch_err!(at_cuda_event_wait(self.handle, stream.handle));
        Ok(())
    }

    pub fn query(&self) -> Result<bool> {
        Ok(unsafe_torch_err!(at_cuda_event_query(self.handle)) != 0)
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe_torch_err!(at_cuda_event_synchronize(self.handle));
        Ok(())
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f64> {
        Ok(unsafe_torch_err!(at_cuda_event_elapsed(self.handle, end.handle)))
    }
}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        unsafe { at_cuda_event_free(self.handle) };
    }
}
