//! Tensor device queries.

use crate::CTensor;
use libc::c_int;

unsafe extern "C" {
    pub fn at_device(arg: *mut CTensor) -> c_int;
}
