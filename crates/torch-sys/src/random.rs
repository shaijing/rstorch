//! Random generators and global seeding.

use crate::C_tensor;
use libc::c_int;

#[repr(C)]
pub struct C_generator {
    _private: [u8; 0],
}

unsafe extern "C" {
    pub fn at_generator_new(device: c_int, seed: u64, use_default: c_int) -> *mut C_generator;
    pub fn at_generator_free(generator: *mut C_generator);
    pub fn at_generator_seed(generator: *mut C_generator, seed: u64);
    pub fn at_generator_get_state(generator: *mut C_generator) -> *mut C_tensor;
    pub fn at_generator_set_state(generator: *mut C_generator, state: *mut C_tensor);
    pub fn at_manual_seed(seed: i64);
}
