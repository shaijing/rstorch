//! Gradient-mode, backward, and tensor gradient hooks.

use crate::CTensor;
use libc::c_int;

unsafe extern "C" {
    pub fn at_autograd_grad(
        outputs: *const *mut CTensor,
        output_count: usize,
        inputs: *const *mut CTensor,
        input_count: usize,
        upstream: *const *mut CTensor,
        has_upstream: bool,
        results: *mut *mut CTensor,
        retain_graph: c_int,
        create_graph: bool,
        allow_unused: bool,
    );
    pub fn at_inference_mode_guard(enabled: bool) -> *mut libc::c_void;
    pub fn at_inference_mode_unguard(guard: *mut libc::c_void);
    pub fn at_inference_mode_is_enabled() -> bool;
    pub fn at_detect_anomaly_guard(check_nan: bool) -> *mut libc::c_void;
    pub fn at_detect_anomaly_unguard(guard: *mut libc::c_void);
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

type Context = *mut libc::c_void;
type Release = unsafe extern "C" fn(Context);
type TensorSink = unsafe extern "C" fn(Context, *mut CTensor) -> bool;
type FunctionCallback =
    unsafe extern "C" fn(Context, Context, *const *mut CTensor, usize, Context, Context) -> bool;
type PackCallback = unsafe extern "C" fn(Context, *mut CTensor, Context) -> Context;
type UnpackCallback = unsafe extern "C" fn(Context, *const libc::c_void, Context) -> *mut CTensor;

unsafe extern "C" {
    pub fn at_autograd_callback_error(error: Context, message: *const u8, length: usize);
    pub fn at_autograd_append_tensor(output: Context, value: *mut CTensor, error: Context) -> bool;
    pub fn at_custom_autograd_apply(
        inputs: *const *mut CTensor,
        count: usize,
        context: Context,
        forward: FunctionCallback,
        backward: FunctionCallback,
        release: Release,
        output: Context,
        append: TensorSink,
    );
    pub fn at_custom_autograd_configure(
        ctx: Context,
        saved: *const *mut CTensor,
        saved_count: usize,
        dirty: *const *mut CTensor,
        dirty_count: usize,
        non_differentiable: *const *mut CTensor,
        non_diff_count: usize,
        materialize_grads: bool,
    );
    pub fn at_custom_autograd_saved(ctx: Context, output: Context, append: TensorSink);
    pub fn at_custom_autograd_needs_grad(ctx: Context, index: usize) -> bool;
    pub fn at_saved_tensor_hooks_guard(
        context: Context,
        pack: PackCallback,
        unpack: UnpackCallback,
        release: Release,
        release_packed: Release,
    ) -> Context;
    pub fn at_saved_tensor_hooks_unguard(guard: Context);
}
