//! CUDA event handles and operations.

use crate::C_stream;
use libc::c_int;

#[repr(C)]
pub struct C_event {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn at_cuda_event_new(timing: c_int) -> *mut C_event;
    pub fn at_cuda_event_free(event: *mut C_event);
    pub fn at_cuda_event_record(event: *mut C_event, stream: *mut C_stream);
    pub fn at_cuda_event_wait(event: *mut C_event, stream: *mut C_stream);
    pub fn at_cuda_event_query(event: *mut C_event) -> c_int;
    pub fn at_cuda_event_synchronize(event: *mut C_event);
    pub fn at_cuda_event_elapsed(start: *mut C_event, end: *mut C_event) -> f64;
}
