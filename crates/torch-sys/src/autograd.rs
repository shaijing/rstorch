//! Gradient-mode, backward, and tensor gradient hooks.

use crate::CTensor;
use libc::c_int;

unsafe extern "C" {
    pub fn at_backward(arg: *mut CTensor, keep_graph: c_int, create_graph: c_int);
    pub fn at_requires_grad(arg: *mut CTensor) -> c_int;
    pub fn at_attach_borrowed_gradient_hook(
        value: *mut CTensor,
        context: *mut libc::c_void,
        callback: unsafe extern "C" fn(
            *mut libc::c_void,
            *const libc::c_void,
            *mut *mut CTensor,
        ) -> bool,
        release: unsafe extern "C" fn(*mut libc::c_void),
    );
    pub fn at_attach_gradient_hook(
        value: *mut CTensor,
        context: *mut libc::c_void,
        callback: unsafe extern "C" fn(*mut libc::c_void, *const libc::c_void) -> *mut CTensor,
        release: unsafe extern "C" fn(*mut libc::c_void),
    );
    pub fn at_clear_grad(arg: *mut CTensor);
    pub fn at_run_backward(
        arg: *const *mut CTensor,
        ntensors: c_int,
        inputs: *const *mut CTensor,
        ninputs: c_int,
        outputs: *mut *mut CTensor,
        keep_graph: c_int,
        create_graph: c_int,
    );
    pub fn at_grad_set_enabled(b: c_int) -> c_int;
}

/// Restores the calling thread's gradient mode when dropped.
pub struct GradModeGuard {
    previous: bool,
    _thread_bound: std::marker::PhantomData<std::rc::Rc<()>>,
}

impl GradModeGuard {
    pub fn new(enabled: bool) -> Result<Self, String> {
        let previous = unsafe { at_grad_set_enabled(i32::from(enabled)) } != 0;
        match crate::take_last_error() {
            Some(error) => Err(error),
            None => Ok(Self { previous, _thread_bound: std::marker::PhantomData }),
        }
    }
}

impl Drop for GradModeGuard {
    fn drop(&mut self) {
        unsafe { at_grad_set_enabled(i32::from(self.previous)) };
    }
}
