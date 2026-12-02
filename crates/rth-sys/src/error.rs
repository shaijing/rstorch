//! Access to the bridge’s thread-local error.

use libc::c_char;

unsafe extern "C" {
    pub fn get_and_reset_last_err() -> *mut c_char;
}

/// Takes ownership of the native error message, if one is pending.
pub fn take_last_error() -> Option<String> {
    // The bridge returns either null or a malloc-allocated C string.
    unsafe { take_string(get_and_reset_last_err()) }
}

/// Copies and releases a string allocated by the native bridge.
///
/// # Safety
/// A non-null pointer must be a valid, uniquely owned, malloc-allocated C string.
pub unsafe fn take_string(ptr: *mut c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let value = unsafe { std::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned();
    unsafe { libc::free(ptr.cast()) };
    Some(value)
}
