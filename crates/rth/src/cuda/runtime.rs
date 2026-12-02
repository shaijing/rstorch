use super::{cuda_index, Cuda};
use crate::{Result, RthError};
use rth_sys::cuda::runtime as ffi;
use std::mem::MaybeUninit;

pub use ffi::{CudaMemoryStats, CudaStat, CudaStatPools};

/// Properties reported by the CUDA driver for one device.
/// Memory sizes are in bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaDeviceProperties {
    pub name: String,
    pub total_memory: u64,
    pub compute_capability: (i32, i32),
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_threads_per_multiprocessor: i32,
    pub max_threads_dim: [i32; 3],
    pub max_grid_size: [i32; 3],
    pub shared_memory_per_block: u64,
    pub shared_memory_per_multiprocessor: u64,
    pub registers_per_block: i32,
    pub l2_cache_size: i32,
    pub integrated: bool,
    pub concurrent_kernels: bool,
    pub unified_addressing: bool,
}

impl Cuda {
    /// Whether CUDA graphs, allocator controls and device properties are
    /// enabled in this build and at least one CUDA device is available.
    pub fn runtime_is_available() -> bool {
        unsafe { ffi::at_cuda_runtime_available() }
    }

    pub fn device_properties(device: usize) -> Result<CudaDeviceProperties> {
        let mut raw = MaybeUninit::uninit();
        unsafe_torch_err!(ffi::at_cuda_device_properties(cuda_index(device)?, raw.as_mut_ptr()));
        let raw = unsafe { raw.assume_init() };
        let name: Vec<_> = raw.name.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
        Ok(CudaDeviceProperties {
            name: String::from_utf8_lossy(&name).into_owned(),
            total_memory: raw.total_memory,
            compute_capability: (raw.major, raw.minor),
            multiprocessor_count: raw.multiprocessor_count,
            warp_size: raw.warp_size,
            max_threads_per_block: raw.max_threads_per_block,
            max_threads_per_multiprocessor: raw.max_threads_per_multiprocessor,
            max_threads_dim: raw.max_threads_dim,
            max_grid_size: raw.max_grid_size,
            shared_memory_per_block: raw.shared_memory_per_block,
            shared_memory_per_multiprocessor: raw.shared_memory_per_multiprocessor,
            registers_per_block: raw.registers_per_block,
            l2_cache_size: raw.l2_cache_size,
            integrated: raw.integrated != 0,
            concurrent_kernels: raw.concurrent_kernels != 0,
            unified_addressing: raw.unified_addressing != 0,
        })
    }

    /// Returns native allocator counters, including current and peak bytes.
    /// Some counters are zero when a different allocator backend is selected.
    pub fn memory_stats(device: usize) -> Result<CudaMemoryStats> {
        let mut raw = MaybeUninit::uninit();
        unsafe_torch_err!(ffi::at_cuda_memory_stats(cuda_index(device)?, raw.as_mut_ptr()));
        Ok(unsafe { raw.assume_init() })
    }

    pub fn memory_allocated(device: usize) -> Result<i64> {
        Ok(Self::memory_stats(device)?.allocated_bytes.aggregate.current)
    }

    pub fn memory_reserved(device: usize) -> Result<i64> {
        Ok(Self::memory_stats(device)?.reserved_bytes.aggregate.current)
    }

    pub fn max_memory_allocated(device: usize) -> Result<i64> {
        Ok(Self::memory_stats(device)?.allocated_bytes.aggregate.peak)
    }

    pub fn max_memory_reserved(device: usize) -> Result<i64> {
        Ok(Self::memory_stats(device)?.reserved_bytes.aggregate.peak)
    }

    /// Releases unused cached blocks. Live tensors remain allocated.
    pub fn empty_cache() -> Result<()> {
        unsafe_torch_err!(ffi::at_cuda_empty_cache());
        Ok(())
    }

    pub fn reset_peak_memory_stats(device: usize) -> Result<()> {
        unsafe_torch_err!(ffi::at_cuda_reset_memory_stats(cuda_index(device)?, true));
        Ok(())
    }

    pub fn reset_accumulated_memory_stats(device: usize) -> Result<()> {
        unsafe_torch_err!(ffi::at_cuda_reset_memory_stats(cuda_index(device)?, false));
        Ok(())
    }

    pub fn per_process_memory_fraction(device: usize) -> Result<f64> {
        Ok(unsafe_torch_err!(ffi::at_cuda_memory_fraction(cuda_index(device)?)))
    }

    pub fn set_per_process_memory_fraction(device: usize, fraction: f64) -> Result<()> {
        if !(0.0..=1.0).contains(&fraction) {
            return Err(RthError::Torch("CUDA memory fraction must be in [0, 1]".into()));
        }
        unsafe_torch_err!(ffi::at_cuda_set_memory_fraction(cuda_index(device)?, fraction));
        Ok(())
    }
}
