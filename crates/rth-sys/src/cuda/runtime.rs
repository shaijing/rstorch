//! Native CUDA graph, allocator and device property bindings.

use libc::{c_char, c_void};

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaStat {
    pub current: i64,
    pub peak: i64,
    pub allocated: i64,
    pub freed: i64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaStatPools {
    pub aggregate: CudaStat,
    pub small: CudaStat,
    pub large: CudaStat,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CudaMemoryStats {
    pub allocation: CudaStatPools,
    pub segment: CudaStatPools,
    pub active: CudaStatPools,
    pub inactive_split: CudaStatPools,
    pub allocated_bytes: CudaStatPools,
    pub reserved_bytes: CudaStatPools,
    pub active_bytes: CudaStatPools,
    pub inactive_split_bytes: CudaStatPools,
    pub requested_bytes: CudaStatPools,
    pub oversize_allocations: CudaStat,
    pub oversize_segments: CudaStat,
    pub allocation_retries: i64,
    pub oom_count: i64,
    pub stream_sync_count: i64,
    pub device_allocations: i64,
    pub device_frees: i64,
    pub max_split_size: i64,
}

#[repr(C)]
pub struct DeviceProperties {
    pub name: [c_char; 256],
    pub total_memory: u64,
    pub shared_memory_per_block: u64,
    pub shared_memory_per_multiprocessor: u64,
    pub major: i32,
    pub minor: i32,
    pub multiprocessor_count: i32,
    pub warp_size: i32,
    pub max_threads_per_block: i32,
    pub max_threads_per_multiprocessor: i32,
    pub registers_per_block: i32,
    pub l2_cache_size: i32,
    pub max_threads_dim: [i32; 3],
    pub max_grid_size: [i32; 3],
    pub integrated: i32,
    pub concurrent_kernels: i32,
    pub unified_addressing: i32,
}

unsafe extern "C" {
    pub fn at_cuda_runtime_available() -> bool;
    pub fn at_cuda_device_properties(device: i32, out: *mut DeviceProperties);
    pub fn at_cuda_memory_stats(device: i32, out: *mut CudaMemoryStats);
    pub fn at_cuda_empty_cache();
    pub fn at_cuda_reset_memory_stats(device: i32, peaks: bool);
    pub fn at_cuda_memory_fraction(device: i32) -> f64;
    pub fn at_cuda_set_memory_fraction(device: i32, fraction: f64);
    pub fn at_cuda_graph_new() -> *mut c_void;
    pub fn at_cuda_graph_free(handle: *mut c_void);
    pub fn at_cuda_graph_capture_begin(handle: *mut c_void, mode: i32);
    pub fn at_cuda_graph_capture_end(handle: *mut c_void);
    pub fn at_cuda_graph_replay(handle: *mut c_void);
    pub fn at_cuda_graph_reset(handle: *mut c_void);
}
