use crate::{Cuda, Device, Kind, Result};
use libc::c_int;
use torch_sys::{at_autocast_enter, at_autocast_exit, AutocastState};

/// Options for an autocast scope on a specific device type.
#[derive(Debug, Clone, Copy)]
pub struct AutocastOptions {
    /// Target precision, either `Half` or `BFloat16`. `None` uses LibTorch's
    /// current autocast dtype for the given device type.
    pub dtype: Option<Kind>,
    /// Whether autocast is enabled within the scope.
    pub enabled: bool,
    /// Whether to cache cast weights. `None` inherits the thread's cache setting.
    pub cache_enabled: Option<bool>,
}

impl Default for AutocastOptions {
    fn default() -> Self {
        Self { dtype: None, enabled: true, cache_enabled: None }
    }
}

struct AutocastGuard {
    device: c_int,
    previous: AutocastState,
}

impl Drop for AutocastGuard {
    fn drop(&mut self) {
        // The private guard is dropped on the same thread that saved this state.
        unsafe { at_autocast_exit(self.device, &self.previous) };
    }
}

/// Runs a closure with thread-local autocast for the selected device type.
///
/// CUDA indices share one autocast state. Nesting can change the dtype or
/// temporarily disable autocast. The previous dtype, enabled state, and cache
/// setting are restored when the closure returns or unwinds.
///
/// Returns an error if LibTorch does not support autocast for the device type
/// or if an explicitly selected dtype is unsupported.
pub fn autocast_with<T>(
    device: Device,
    options: AutocastOptions,
    f: impl FnOnce() -> T,
) -> Result<T> {
    let device = match device {
        Device::Cuda(_) => Device::Cuda(0),
        device => device,
    }
    .c_int();
    let dtype = options.dtype.map_or(-1, Kind::c_int);
    let cache_enabled = options.cache_enabled.map_or(-1, c_int::from);
    let mut previous = AutocastState::default();
    unsafe_torch_err!(at_autocast_enter(
        device,
        dtype,
        c_int::from(options.enabled),
        cache_enabled,
        &mut previous,
    ));
    let _guard = AutocastGuard { device, previous };
    Ok(f())
}

/// Runs a closure with CUDA autocast, using the current CUDA autocast dtype.
///
/// When CUDA is unavailable the closure runs directly. Use [`autocast_with`]
/// to select a device type or precision.
pub fn autocast<T>(enabled: bool, f: impl FnOnce() -> T) -> T {
    if !Cuda::is_available() {
        return f();
    }
    autocast_with(Device::Cuda(0), AutocastOptions { enabled, ..Default::default() }, f).unwrap()
}
