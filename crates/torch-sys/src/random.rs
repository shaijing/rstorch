//! Random generators and global seeding.

use crate::CTensor;
use libc::c_int;

#[repr(C)]
pub struct C_generator {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn at_generator_new(device: c_int, seed: u64, use_default: c_int) -> *mut C_generator;
    pub fn at_generator_free(generator: *mut C_generator);
    pub fn at_generator_seed(generator: *mut C_generator, seed: u64);
    pub fn at_generator_get_state(generator: *mut C_generator) -> *mut CTensor;
    pub fn at_generator_set_state(generator: *mut C_generator, state: *mut CTensor);
    pub fn at_manual_seed(seed: i64);
}

/// Owns a native generator and releases it when dropped.
pub struct GeneratorHandle(*mut C_generator);

impl GeneratorHandle {
    pub fn new(device: c_int, seed: u64, use_default: bool) -> Result<Self, String> {
        let handle = unsafe { at_generator_new(device, seed, i32::from(use_default)) };
        match crate::take_last_error() {
            Some(error) => Err(error),
            None if handle.is_null() => Err("LibTorch returned a null generator".into()),
            None => Ok(Self(handle)),
        }
    }

    pub fn as_ptr(&self) -> *mut C_generator {
        self.0
    }

    pub fn manual_seed(&mut self, seed: u64) -> Result<(), String> {
        unsafe { at_generator_seed(self.0, seed) };
        crate::take_last_error().map_or(Ok(()), Err)
    }
    pub fn state(&self) -> Result<crate::TensorHandle, String> {
        let ptr = unsafe { at_generator_get_state(self.0) };
        crate::TensorHandle::checked_result(ptr)
    }

    pub fn set_state(&mut self, state: &crate::TensorHandle) -> Result<(), String> {
        unsafe { at_generator_set_state(self.0, state.as_ptr()) };
        crate::take_last_error().map_or(Ok(()), Err)
    }
}

impl Drop for GeneratorHandle {
    fn drop(&mut self) {
        unsafe { at_generator_free(self.0) };
    }
}

pub fn manual_seed(seed: i64) -> Result<(), String> {
    unsafe { at_manual_seed(seed) };
    crate::take_last_error().map_or(Ok(()), Err)
}
