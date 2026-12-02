use std::ffi::{c_int, CString};
use std::io;
use std::path::Path;

use rth::{RthError, Tensor};
use rth_sys::CTensor;

fn path_to_cstring(path: &Path) -> Result<CString, RthError> {
    let path = path
        .to_str()
        .ok_or_else(|| io::Error::other(format!("path {path:?} cannot be converted to UTF-8")))?;
    Ok(CString::new(path)?)
}

fn check_error() -> Result<(), RthError> {
    match rth_sys::take_last_error() {
        Some(error) => Err(RthError::Torch(error)),
        None => Ok(()),
    }
}

fn image_tensor(ptr: *mut CTensor) -> Result<Tensor, RthError> {
    check_error()?;
    // The native image bridge returns an owned tensor on success.
    Ok(unsafe { Tensor::from_ptr(ptr) })
}

pub(super) fn load_hwc(path: impl AsRef<Path>) -> Result<Tensor, RthError> {
    let path = path_to_cstring(path.as_ref())?;
    image_tensor(unsafe { rth_sys::at_load_image(path.as_ptr()) })
}

pub(super) fn load_hwc_from_mem(data: &[u8]) -> Result<Tensor, RthError> {
    image_tensor(unsafe { rth_sys::at_load_image_from_memory(data.as_ptr(), data.len()) })
}

pub(super) fn save_hwc(t: &Tensor, path: impl AsRef<Path>) -> Result<(), RthError> {
    let path = path_to_cstring(path.as_ref())?;
    // The bridge reads the input tensor through its mutable FFI pointer.
    unsafe { rth_sys::at_save_image(t.as_ptr().cast_mut(), path.as_ptr()) };
    check_error()
}

pub(super) fn resize_hwc(t: &Tensor, out_w: i64, out_h: i64) -> Result<Tensor, RthError> {
    // The bridge reads the input tensor and allocates the resized output separately.
    image_tensor(unsafe {
        rth_sys::at_resize_image(t.as_ptr().cast_mut(), out_w as c_int, out_h as c_int)
    })
}
