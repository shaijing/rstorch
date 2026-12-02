use crate::cuda::{runtime::CudaMemoryStats, streams::C_stream};
unsafe extern "C" {
    pub fn at_accelerator_current(require_available: bool) -> i32;
    pub fn at_accelerator_device_count() -> i32;
    pub fn at_accelerator_device_index() -> i32;
    pub fn at_accelerator_set_device(index: i32);
    pub fn at_accelerator_synchronize(index: i32);
    pub fn at_accelerator_stream(index: i32, source: i32, high_priority: bool) -> *mut C_stream;
    pub fn at_accelerator_stream_device(stream: *mut C_stream) -> i32;
    pub fn at_accelerator_set_stream(stream: *mut C_stream);
    pub fn at_accelerator_empty_cache(host: bool);
    pub fn at_accelerator_memory_stats(index: i32, out: *mut CudaMemoryStats);
    pub fn at_accelerator_memory_info(index: i32, free: *mut u64, total: *mut u64);
    pub fn at_accelerator_reset_memory_stats(index: i32, peak: bool);
    pub fn at_accelerator_dtype_mask(index: i32) -> u64;
}
