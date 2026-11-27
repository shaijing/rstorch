use torch_sys::at_grad_set_enabled;

fn grad_set_enabled(b: bool) -> bool {
    unsafe_torch!(at_grad_set_enabled(i32::from(b)) != 0)
}

/// Runs a closure without keeping track of gradients.
pub fn no_grad<T, F>(f: F) -> T
where
    F: FnOnce() -> T,
{
    let prev = grad_set_enabled(false);
    let result = f();
    let _false = grad_set_enabled(prev);
    result
}

/// Runs a closure explicitly keeping track of gradients, this could be
/// run within a no_grad closure for example.
pub fn with_grad<T, F>(f: F) -> T
where
    F: FnOnce() -> T,
{
    let prev = grad_set_enabled(true);
    let result = f();
    let _false = grad_set_enabled(prev);
    result
}

/// A RAII guard that prevents gradient tracking until deallocated.
pub struct NoGradGuard {
    enabled: bool,
}

/// Disables gradient tracking, this will be enabled back when the
/// returned value gets deallocated.
/// Note that it is important to bind this to a name like `_guard`
/// and not to `_` as the latter would immediately drop the guard.
/// See <https://internals.rust-lang.org/t/pre-rfc-must-bind/12658/46>
/// for more details.
pub fn no_grad_guard() -> NoGradGuard {
    NoGradGuard { enabled: grad_set_enabled(false) }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        let _enabled = grad_set_enabled(self.enabled);
    }
}
