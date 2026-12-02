use torch_sys::GradModeGuard;

/// Runs a closure without keeping track of gradients.
pub fn no_grad<T, F>(f: F) -> T
where
    F: FnOnce() -> T,
{
    let _guard = no_grad_guard();
    f()
}

/// Runs a closure explicitly keeping track of gradients, this could be
/// run within a no_grad closure for example.
pub fn with_grad<T, F>(f: F) -> T
where
    F: FnOnce() -> T,
{
    let _guard = GradModeGuard::new(true).unwrap();
    f()
}

/// A RAII guard that prevents gradient tracking until deallocated.
pub struct NoGradGuard {
    _guard: GradModeGuard,
}

/// Disables gradient tracking, this will be enabled back when the
/// returned value gets deallocated.
/// Note that it is important to bind this to a name like `_guard`
/// and not to `_` as the latter would immediately drop the guard.
/// See <https://internals.rust-lang.org/t/pre-rfc-must-bind/12658/46>
/// for more details.
pub fn no_grad_guard() -> NoGradGuard {
    NoGradGuard { _guard: GradModeGuard::new(false).unwrap() }
}

struct ModeGuard {
    handle: *mut libc::c_void,
    restore: unsafe extern "C" fn(*mut libc::c_void),
}

impl Drop for ModeGuard {
    fn drop(&mut self) {
        unsafe { (self.restore)(self.handle) }
    }
}

/// Runs a closure with the requested thread-local inference mode, restoring
/// the previous mode even if the closure panics.
pub fn inference_mode<T>(enabled: bool, f: impl FnOnce() -> T) -> crate::Result<T> {
    let handle = unsafe_torch_err!(torch_sys::at_inference_mode_guard(enabled));
    let _guard = ModeGuard { handle, restore: torch_sys::at_inference_mode_unguard };
    Ok(f())
}

pub fn is_inference_mode_enabled() -> bool {
    unsafe { torch_sys::at_inference_mode_is_enabled() }
}

/// Runs a closure with LibTorch anomaly detection enabled. Cover both the
/// forward and backward passes to record the forward trace. This setting
/// affects all threads in the process during the scope.
pub fn detect_anomaly<T>(check_nan: bool, f: impl FnOnce() -> T) -> crate::Result<T> {
    let handle = unsafe_torch_err!(torch_sys::at_detect_anomaly_guard(check_nan));
    let _guard = ModeGuard { handle, restore: torch_sys::at_detect_anomaly_unguard };
    Ok(f())
}
