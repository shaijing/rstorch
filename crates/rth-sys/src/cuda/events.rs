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

use super::streams::{StreamHandle, checked};

/// An owned CUDA event.
pub struct EventHandle(*mut C_event);

impl EventHandle {
    pub fn new(timing: bool) -> Result<Self, String> {
        let handle = checked(unsafe { at_cuda_event_new(i32::from(timing)) })?;
        if handle.is_null() {
            return Err("LibTorch returned a null event handle".into());
        }
        Ok(Self(handle))
    }

    pub fn record(&mut self, stream: &StreamHandle) -> Result<(), String> {
        unsafe { at_cuda_event_record(self.0, stream.as_ptr()) };
        checked(())
    }

    pub fn wait(&self, stream: &StreamHandle) -> Result<(), String> {
        unsafe { at_cuda_event_wait(self.0, stream.as_ptr()) };
        checked(())
    }

    pub fn query(&self) -> Result<bool, String> {
        checked(unsafe { at_cuda_event_query(self.0) } != 0)
    }

    pub fn synchronize(&self) -> Result<(), String> {
        unsafe { at_cuda_event_synchronize(self.0) };
        checked(())
    }

    pub fn elapsed_ms(&self, end: &Self) -> Result<f64, String> {
        checked(unsafe { at_cuda_event_elapsed(self.0, end.0) })
    }
}

impl Drop for EventHandle {
    fn drop(&mut self) {
        unsafe { at_cuda_event_free(self.0) };
    }
}
