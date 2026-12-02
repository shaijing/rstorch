//! Tensor and archive serialization.

use crate::CTensor;
use libc::{c_char, c_int, c_void};

unsafe extern "C" {
    pub fn at_save(arg: *mut CTensor, filename: *const c_char);
    pub fn at_save_to_stream(arg: *mut CTensor, stream_ptr: *mut c_void);
    pub fn at_load(filename: *const c_char) -> *mut CTensor;
    pub fn at_load_from_stream(stream_ptr: *mut c_void) -> *mut CTensor;
    pub fn at_save_multi(
        args: *const *mut CTensor,
        names: *const *const c_char,
        n: c_int,
        filename: *const c_char,
    );
    pub fn at_save_multi_to_stream(
        args: *const *mut CTensor,
        names: *const *const c_char,
        n: c_int,
        stream_ptr: *mut c_void,
    );
    pub fn at_loadz_callback(
        filename: *const c_char,
        data: *mut c_void,
        f: extern "C" fn(*mut c_void, name: *const c_char, t: *mut CTensor),
    );
    pub fn at_loadz_callback_with_device(
        filename: *const c_char,
        data: *mut c_void,
        f: extern "C" fn(*mut c_void, name: *const c_char, t: *mut CTensor),
        device_id: c_int,
    );
    pub fn at_load_callback(
        filename: *const c_char,
        data: *mut c_void,
        f: extern "C" fn(*mut c_void, name: *const c_char, t: *mut CTensor),
    );
    pub fn at_load_callback_with_device(
        filename: *const c_char,
        data: *mut c_void,
        f: extern "C" fn(*mut c_void, name: *const c_char, t: *mut CTensor),
        device_id: c_int,
    );
    pub fn at_load_from_stream_callback(
        stream_ptr: *mut c_void,
        data: *mut c_void,
        f: extern "C" fn(*mut c_void, name: *const c_char, t: *mut CTensor),
        enable_device_id: bool,
        device_id: c_int,
    );
}
