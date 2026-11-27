use super::cuda_index;
use crate::Result;
use std::ffi::c_void;
use torch_sys::*;

/// A handle to a CUDA stream owned by LibTorch.
pub struct CudaStream {
    pub(crate) handle: *mut C_stream,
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
