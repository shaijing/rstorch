//! Access to the bridge’s thread-local error.

use libc::c_char;

unsafe extern "C" {
    pub fn get_and_reset_last_err() -> *mut c_char;
}
