//! Autocast configuration and state.

use libc::c_int;

#[repr(C)]
#[derive(Default)]
pub struct AutocastState {
    dtype: c_int,
    enabled: c_int,
    cache_enabled: c_int,
}

unsafe extern "C" {
    pub fn at_autocast_clear_cache();
    pub fn at_autocast_decrement_nesting() -> c_int;
    pub fn at_autocast_increment_nesting() -> c_int;
    pub fn at_autocast_is_enabled() -> c_int;
    pub fn at_autocast_set_enabled(b: c_int) -> c_int;
    pub fn at_autocast_enter(
        device: c_int,
        dtype: c_int,
        enabled: c_int,
        cache_enabled: c_int,
        previous: *mut AutocastState,
    );
    pub fn at_autocast_exit(device: c_int, previous: *const AutocastState);
}
