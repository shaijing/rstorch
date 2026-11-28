//! Tensor device queries.

use crate::C_tensor;
use libc::c_int;

unsafe extern "C" {
    pub fn at_device(arg: *mut C_tensor) -> c_int;
}
