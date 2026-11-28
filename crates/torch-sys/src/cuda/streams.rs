//! CUDA stream handles and operations.

use libc::{c_int, c_void};

#[repr(C)]
pub struct C_stream {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn at_cuda_stream_new(device: c_int, source: c_int, high_priority: c_int) -> *mut C_stream;
    pub fn at_cuda_stream_free(stream: *mut C_stream);
    pub fn at_cuda_stream_guard(stream: *mut C_stream) -> *mut c_void;
    pub fn at_cuda_stream_unguard(guard: *mut c_void);
    pub fn at_cuda_stream_query(stream: *mut C_stream) -> c_int;
    pub fn at_cuda_stream_synchronize(stream: *mut C_stream);
    pub fn at_cuda_stream_raw(stream: *mut C_stream) -> *mut c_void;
}
