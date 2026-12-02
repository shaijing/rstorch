//! Image I/O and resizing from the native vision bridge.

use crate::CTensor;
use libc::{c_char, c_int, c_uchar, size_t};

unsafe extern "C" {
    pub fn at_save_image(arg: *mut CTensor, filename: *const c_char) -> c_int;
    pub fn at_load_image(filename: *const c_char) -> *mut CTensor;
    pub fn at_load_image_from_memory(
        img_data: *const c_uchar,
        img_data_len: size_t,
    ) -> *mut CTensor;
    pub fn at_resize_image(arg: *mut CTensor, out_w: c_int, out_h: c_int) -> *mut CTensor;
}
