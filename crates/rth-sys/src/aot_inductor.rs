//! Native AOTInductor model package bindings.

use crate::CTensor;
use libc::{c_char, c_void};

unsafe extern "C" {
    pub fn at_aoti_package_load(path: *const c_char, name: *const c_char) -> *mut c_void;
    pub fn at_aoti_package_free(package: *mut c_void);
    pub fn at_aoti_package_run(
        package: *mut c_void,
        inputs: *const *const CTensor,
        count: usize,
        output_count: *mut usize,
    ) -> *mut c_void;
    pub fn at_aoti_outputs_take(outputs: *mut c_void, index: usize) -> *mut CTensor;
    pub fn at_aoti_outputs_free(outputs: *mut c_void);
}
