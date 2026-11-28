//! TorchScript tracing.

use super::module::CModule_;
use crate::CTensor;
use libc::{c_char, c_int};

unsafe extern "C" {
    pub fn atm_create_for_tracing(
        modl_name: *const c_char,
        inputs: *const *mut CTensor,
        ninputs: c_int,
    ) -> *mut CModule_;
    pub fn atm_end_tracing(
        m: *mut CModule_,
        fn_name: *const c_char,
        outputs: *const *mut CTensor,
        noutputs: c_int,
    );
}
