use super::cuda_index;
use crate::{Result, TchError};
use std::ffi::c_void;
use torch_sys::{EventHandle, StreamHandle};

/// A handle to a CUDA stream owned by LibTorch.
pub struct CudaStream {
    pub(crate) handle: StreamHandle,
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
        let handle = StreamHandle::new(cuda_index(device)?, source, high_priority)
            .map_err(TchError::Torch)?;
        Ok(Self { handle })
    }

    pub fn query(&self) -> Result<bool> {
        self.handle.query().map_err(TchError::Torch)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.handle.synchronize().map_err(TchError::Torch)
    }

    pub fn raw_handle(&self) -> Result<*mut c_void> {
        self.handle.raw_handle().map_err(TchError::Torch)
    }

    /// Makes this stream current for the duration of the closure on this thread.
    pub fn with_current<T>(&self, f: impl FnOnce() -> T) -> Result<T> {
        self.handle.with_current(f).map_err(TchError::Torch)
    }
}

/// A CUDA event for stream synchronization and optional timing.
pub struct CudaEvent {
    handle: EventHandle,
}

impl CudaEvent {
    pub fn new(timing: bool) -> Result<Self> {
        let handle = EventHandle::new(timing).map_err(TchError::Torch)?;
        Ok(Self { handle })
    }

    pub fn record(&mut self, stream: &CudaStream) -> Result<()> {
        self.handle.record(&stream.handle).map_err(TchError::Torch)
    }

    /// Makes the stream wait for this event without blocking the calling thread.
    pub fn wait(&self, stream: &CudaStream) -> Result<()> {
        self.handle.wait(&stream.handle).map_err(TchError::Torch)
    }

    pub fn query(&self) -> Result<bool> {
        self.handle.query().map_err(TchError::Torch)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.handle.synchronize().map_err(TchError::Torch)
    }

    pub fn elapsed_ms(&self, end: &CudaEvent) -> Result<f64> {
        self.handle.elapsed_ms(&end.handle).map_err(TchError::Torch)
    }
}
