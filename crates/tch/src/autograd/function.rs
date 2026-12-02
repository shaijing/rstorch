use super::callback::{clone_tensor, error, receive_tensor, release, run_callback};
use crate::{Result, Tensor};
use libc::c_void;
use std::ptr;
use std::sync::Mutex;
use torch_sys::CTensor;

/// A Rust-defined differentiable operation executed by LibTorch.
///
/// Forward runs with gradient recording disabled. Backward can use ordinary
/// tensor operations so higher-order derivatives can be recorded. Store
/// tensors through [ForwardContext::save_for_backward] so LibTorch can check
/// their versions and release them when the backward graph is freed.
pub trait AutogradFunction: Send + Sync + 'static {
    /// Per-invocation metadata retained for backward.
    type State: Send + 'static;

    fn forward(
        &self,
        ctx: &mut ForwardContext,
        inputs: &[Tensor],
    ) -> Result<(Vec<Tensor>, Self::State)>;

    /// Return one gradient per input. Use `None` for an undefined gradient.
    /// Undefined output gradients are passed as undefined tensors when
    /// materialization has been disabled.
    fn backward(
        &self,
        ctx: &BackwardContext<'_>,
        state: &Self::State,
        output_grads: &[Tensor],
    ) -> Result<Vec<Option<Tensor>>>;
}

/// Tensor metadata collected during the forward callback.
pub struct ForwardContext {
    saved: Vec<Tensor>,
    dirty: Vec<Tensor>,
    non_differentiable: Vec<Tensor>,
    materialize_grads: bool,
}

impl ForwardContext {
    pub fn save_for_backward(&mut self, tensors: &[&Tensor]) -> Result<()> {
        self.saved = clone_tensors(tensors.iter().map(|tensor| tensor.c_tensor))?;
        Ok(())
    }

    /// Records input tensors that were modified in place.
    pub fn mark_dirty(&mut self, inputs: &[&Tensor]) -> Result<()> {
        self.dirty = clone_tensors(inputs.iter().map(|tensor| tensor.c_tensor))?;
        Ok(())
    }

    /// Marks outputs that should not receive gradients.
    pub fn mark_non_differentiable(&mut self, outputs: &[&Tensor]) -> Result<()> {
        self.non_differentiable = clone_tensors(outputs.iter().map(|tensor| tensor.c_tensor))?;
        Ok(())
    }

    /// Controls whether undefined output gradients are expanded to zero
    /// tensors before backward. Enabled by default.
    pub fn set_materialize_grads(&mut self, enabled: bool) {
        self.materialize_grads = enabled;
    }

    fn configure(&self, ctx: *mut c_void) -> Result<()> {
        let saved = pointers(&self.saved);
        let dirty = pointers(&self.dirty);
        let non_diff = pointers(&self.non_differentiable);
        unsafe_torch_err!(torch_sys::at_custom_autograd_configure(
            ctx,
            saved.as_ptr(),
            saved.len(),
            dirty.as_ptr(),
            dirty.len(),
            non_diff.as_ptr(),
            non_diff.len(),
            self.materialize_grads,
        ));
        Ok(())
    }
}

/// Access to tensors saved by the current invocation.
pub struct BackwardContext<'a> {
    raw: *mut c_void,
    _scope: std::marker::PhantomData<&'a mut ()>,
}

impl BackwardContext<'_> {
    pub fn saved_tensors(&self) -> Result<Vec<Tensor>> {
        let mut tensors: Vec<Tensor> = Vec::new();
        unsafe_torch_err!(torch_sys::at_custom_autograd_saved(
            self.raw,
            ptr::from_mut(&mut tensors).cast(),
            receive_tensor,
        ));
        Ok(tensors)
    }

    pub fn needs_input_grad(&self, index: usize) -> Result<bool> {
        Ok(unsafe_torch_err!(torch_sys::at_custom_autograd_needs_grad(self.raw, index)))
    }
}

struct Invocation<F: AutogradFunction> {
    function: F,
    input_count: usize,
    state: Mutex<Option<F::State>>,
}

/// Runs the custom operation and attaches its backward node to the outputs.
pub fn apply<F: AutogradFunction>(function: F, inputs: &[&Tensor]) -> Result<Vec<Tensor>> {
    let inputs: Vec<_> = inputs.iter().map(|tensor| tensor.c_tensor).collect();
    let invocation =
        Box::new(Invocation { function, input_count: inputs.len(), state: Mutex::new(None) });
    let mut outputs: Vec<Tensor> = Vec::new();
    unsafe_torch_err!(torch_sys::at_custom_autograd_apply(
        inputs.as_ptr(),
        inputs.len(),
        Box::into_raw(invocation).cast(),
        forward::<F>,
        backward::<F>,
        release::<Invocation<F>>,
        ptr::from_mut(&mut outputs).cast(),
        receive_tensor,
    ));
    Ok(outputs)
}

unsafe extern "C" fn forward<F: AutogradFunction>(
    invocation: *mut c_void,
    ctx: *mut c_void,
    inputs: *const *mut CTensor,
    count: usize,
    output: *mut c_void,
    callback_error: *mut c_void,
) -> bool {
    run_callback(callback_error, || {
        let invocation = unsafe { &*invocation.cast::<Invocation<F>>() };
        let inputs = clone_tensors(unsafe { callback_inputs(inputs, count) }.iter().copied())?;
        let mut context = ForwardContext {
            saved: Vec::new(),
            dirty: Vec::new(),
            non_differentiable: Vec::new(),
            materialize_grads: true,
        };
        let (tensors, state) = invocation.function.forward(&mut context, &inputs)?;
        context.configure(ctx)?;
        *invocation.state.lock().map_err(|_| error("custom autograd state lock poisoned"))? =
            Some(state);
        append_outputs(output, callback_error, tensors.iter().map(|tensor| tensor.c_tensor))
    })
    .is_some()
}

unsafe extern "C" fn backward<F: AutogradFunction>(
    invocation: *mut c_void,
    ctx: *mut c_void,
    inputs: *const *mut CTensor,
    count: usize,
    output: *mut c_void,
    callback_error: *mut c_void,
) -> bool {
    run_callback(callback_error, || {
        let invocation = unsafe { &*invocation.cast::<Invocation<F>>() };
        let gradients = clone_tensors(unsafe { callback_inputs(inputs, count) }.iter().copied())?;
        let context = BackwardContext { raw: ctx, _scope: std::marker::PhantomData };
        let state =
            invocation.state.lock().map_err(|_| error("custom autograd state lock poisoned"))?;
        let state =
            state.as_ref().ok_or_else(|| error("custom autograd forward state is missing"))?;
        let results = invocation.function.backward(&context, state, &gradients)?;
        if results.len() != invocation.input_count {
            return Err(error(format!(
                "custom autograd backward returned {} gradients for {} inputs",
                results.len(),
                invocation.input_count,
            )));
        }
        append_outputs(
            output,
            callback_error,
            results
                .iter()
                .map(|tensor| tensor.as_ref().map_or(ptr::null_mut(), |tensor| tensor.c_tensor)),
        )
    })
    .is_some()
}

unsafe fn callback_inputs<'a>(inputs: *const *mut CTensor, count: usize) -> &'a [*mut CTensor] {
    if count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(inputs, count) }
    }
}

fn pointers(tensors: &[Tensor]) -> Vec<*mut CTensor> {
    tensors.iter().map(|tensor| tensor.c_tensor).collect()
}

fn clone_tensors(tensors: impl IntoIterator<Item = *mut CTensor>) -> Result<Vec<Tensor>> {
    tensors.into_iter().map(clone_tensor).collect()
}

fn append_outputs(
    output: *mut c_void,
    callback_error: *mut c_void,
    tensors: impl IntoIterator<Item = *mut CTensor>,
) -> Result<()> {
    for tensor in tensors {
        if !unsafe { torch_sys::at_autograd_append_tensor(output, tensor, callback_error) } {
            return Err(error("could not store custom autograd output"));
        }
    }
    Ok(())
}
