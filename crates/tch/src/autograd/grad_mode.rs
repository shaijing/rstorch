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
