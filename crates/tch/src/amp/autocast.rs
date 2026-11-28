use crate::{Cuda, Device, Kind, Result, TchError};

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
    torch_sys::with_autocast(
        device,
        options.dtype.map(Kind::c_int),
        options.enabled,
        options.cache_enabled,
        f,
    )
    .map_err(TchError::Torch)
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
