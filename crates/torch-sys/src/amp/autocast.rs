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

/// Runs a closure with a temporary thread-local autocast state.
pub fn with_autocast<T>(
    device: c_int,
    dtype: Option<c_int>,
    enabled: bool,
    cache_enabled: Option<bool>,
    f: impl FnOnce() -> T,
) -> Result<T, String> {
    struct Restore {
        device: c_int,
        previous: AutocastState,
    }

    impl Drop for Restore {
        fn drop(&mut self) {
            unsafe { at_autocast_exit(self.device, &self.previous) };
        }
    }

    let mut previous = AutocastState::default();
    unsafe {
        at_autocast_enter(
            device,
            dtype.unwrap_or(-1),
            c_int::from(enabled),
            cache_enabled.map_or(-1, c_int::from),
            &mut previous,
        )
    };
    if let Some(error) = crate::take_last_error() {
        return Err(error);
    }
    let _guard = Restore { device, previous };
    Ok(f())
}
