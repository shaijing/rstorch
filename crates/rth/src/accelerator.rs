//! Generic accelerator selection, streams, memory and device capabilities.

use crate::{Device, Kind, Result, RthError};
use rth_sys::{StreamHandle, accelerator as ffi};
use std::mem::MaybeUninit;

pub use crate::cuda::CudaMemoryStats as AcceleratorMemoryStats;

/// Operations on LibTorch's selected accelerator backend.
pub enum Accelerator {}

/// A stream belonging to the selected accelerator.
pub struct AcceleratorStream(StreamHandle);

impl AcceleratorStream {
    pub fn device(&self) -> Result<Device> {
        Ok(Device::from_c_int(unsafe_torch_err!(ffi::at_accelerator_stream_device(
            self.0.as_ptr()
        ))))
    }

    pub fn query(&self) -> Result<bool> {
        self.0.query().map_err(RthError::Torch)
    }

    pub fn synchronize(&self) -> Result<()> {
        self.0.synchronize().map_err(RthError::Torch)
    }

    /// Sets the current stream and device within the closure and restores both on return.
    pub fn with_current<T>(&self, f: impl FnOnce() -> T) -> Result<T> {
        self.0.with_current(f).map_err(RthError::Torch)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct DeviceCapabilities(u64);

impl DeviceCapabilities {
    pub fn supports(self, kind: Kind) -> bool {
        self.0 & (1u64 << kind.c_int()) != 0
    }
}

impl Accelerator {
    /// Returns the selected accelerator if an available device exists.
    /// Indexed results identify device zero. Use [Self::device_index] for the current index.
    pub fn current() -> Result<Option<Device>> {
        Self::selected(true)
    }

    /// Returns the configured backend, including when it has no available devices.
    pub fn configured() -> Result<Option<Device>> {
        Self::selected(false)
    }

    fn selected(require_available: bool) -> Result<Option<Device>> {
        let device = unsafe_torch_err!(ffi::at_accelerator_current(require_available));
        Ok((device != -6).then(|| Device::from_c_int(device)))
    }

    pub fn is_available() -> Result<bool> {
        Ok(Self::device_count()? != 0)
    }

    pub fn device_count() -> Result<usize> {
        Ok(unsafe_torch_err!(ffi::at_accelerator_device_count()) as usize)
    }

    pub fn device_index() -> Result<usize> {
        Ok(unsafe_torch_err!(ffi::at_accelerator_device_index()) as usize)
    }

    pub fn set_device_index(index: usize) -> Result<()> {
        unsafe_torch_err!(ffi::at_accelerator_set_device(device_index(Some(index))?));
        Ok(())
    }

    /// Synchronizes the requested device or the current one.
    pub fn synchronize(index: Option<usize>) -> Result<()> {
        unsafe_torch_err!(ffi::at_accelerator_synchronize(device_index(index)?));
        Ok(())
    }

    pub fn current_stream(index: Option<usize>) -> Result<AcceleratorStream> {
        Self::stream(index, 0, false)
    }

    pub fn default_stream(index: Option<usize>) -> Result<AcceleratorStream> {
        Self::stream(index, 1, false)
    }

    pub fn pooled_stream(index: Option<usize>, high_priority: bool) -> Result<AcceleratorStream> {
        Self::stream(index, 2, high_priority)
    }

    fn stream(index: Option<usize>, source: i32, high_priority: bool) -> Result<AcceleratorStream> {
        let raw = unsafe_torch_err!(ffi::at_accelerator_stream(
            device_index(index)?,
            source,
            high_priority
        ));
        if raw.is_null() {
            return Err(RthError::Torch("LibTorch returned a null accelerator stream".into()));
        }
        Ok(AcceleratorStream(unsafe { StreamHandle::from_raw(raw) }))
    }

    /// Sets the stream on its device. The current device index stays the same.
    pub fn set_current_stream(stream: &AcceleratorStream) -> Result<()> {
        unsafe_torch_err!(ffi::at_accelerator_set_stream(stream.0.as_ptr()));
        Ok(())
    }

    pub fn empty_cache() -> Result<()> {
        Self::empty(false)
    }

    pub fn empty_host_cache() -> Result<()> {
        Self::empty(true)
    }

    fn empty(host: bool) -> Result<()> {
        unsafe_torch_err!(ffi::at_accelerator_empty_cache(host));
        Ok(())
    }

    pub fn memory_stats(index: Option<usize>) -> Result<AcceleratorMemoryStats> {
        let mut stats = MaybeUninit::uninit();
        unsafe_torch_err!(ffi::at_accelerator_memory_stats(
            device_index(index)?,
            stats.as_mut_ptr()
        ));
        Ok(unsafe { stats.assume_init() })
    }

    pub fn memory_info(index: Option<usize>) -> Result<MemoryInfo> {
        let mut free_bytes = 0;
        let mut total_bytes = 0;
        unsafe_torch_err!(ffi::at_accelerator_memory_info(
            device_index(index)?,
            &mut free_bytes,
            &mut total_bytes
        ));
        Ok(MemoryInfo { free_bytes, total_bytes })
    }

    pub fn reset_peak_memory_stats(index: Option<usize>) -> Result<()> {
        Self::reset(index, true)
    }

    pub fn reset_accumulated_memory_stats(index: Option<usize>) -> Result<()> {
        Self::reset(index, false)
    }

    fn reset(index: Option<usize>, peak: bool) -> Result<()> {
        unsafe_torch_err!(ffi::at_accelerator_reset_memory_stats(device_index(index)?, peak));
        Ok(())
    }

    /// Queries dtype support reported by the backend. Backends without this
    /// query return a LibTorch error.
    pub fn device_capabilities(index: Option<usize>) -> Result<DeviceCapabilities> {
        Ok(DeviceCapabilities(unsafe_torch_err!(ffi::at_accelerator_dtype_mask(device_index(
            index
        )?))))
    }
}

fn device_index(index: Option<usize>) -> Result<i32> {
    index
        .map(|index| {
            i8::try_from(index)
                .map(i32::from)
                .map_err(|_| RthError::Torch(format!("invalid accelerator device index: {index}")))
        })
        .transpose()
        .map(|index| index.unwrap_or(-1))
}
