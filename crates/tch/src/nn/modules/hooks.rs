//! Explicit, typed hooks for a module invocation.

use super::ModuleT;
use crate::{Result, Tensor};
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use torch_sys::C_tensor;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HookId(u64);

type PreHook<M> = Box<dyn Fn(&M, &Tensor, bool) -> Option<Tensor> + Send>;
type PostHook<M> = Box<dyn Fn(&M, &Tensor, &Tensor, bool) -> Option<Tensor> + Send>;
pub(super) type GradientHook = Arc<dyn Fn(&Tensor) -> Result<Option<Tensor>> + Send + Sync>;

enum Hook<M> {
    Pre(PreHook<M>),
    Post(PostHook<M>),
    Gradient(GradientHook),
}

/// A module with per-instance forward and output-gradient hooks.
/// A hook returning `None` observes its argument without replacing it.
pub struct Hooked<M> {
    pub inner: M,
    hooks: Vec<(HookId, Hook<M>)>,
    next_id: u64,
}

impl<M: std::fmt::Debug> std::fmt::Debug for Hooked<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Hooked")
            .field("inner", &self.inner)
            .field("hooks", &self.hooks.len())
            .finish()
    }
}

impl<M> Hooked<M> {
    pub fn new(inner: M) -> Self {
        Self { inner, hooks: Vec::new(), next_id: 0 }
    }

    fn push(&mut self, hook: Hook<M>) -> HookId {
        let id = HookId(self.next_id);
        self.next_id = self.next_id.checked_add(1).expect("hook ID overflow");
        self.hooks.push((id, hook));
        id
    }

    /// Runs before forward, with access to the typed module and training flag.
    pub fn add_pre_hook(
        &mut self,
        hook: impl Fn(&M, &Tensor, bool) -> Option<Tensor> + Send + 'static,
    ) -> HookId {
        self.push(Hook::Pre(Box::new(hook)))
    }

    /// Runs after forward and may return a replacement output.
    pub fn add_post_hook(
        &mut self,
        hook: impl Fn(&M, &Tensor, &Tensor, bool) -> Option<Tensor> + Send + 'static,
    ) -> HookId {
        self.push(Hook::Post(Box::new(hook)))
    }

    /// Observes or transforms the final output gradient during autograd.
    /// Gradient hooks can run on an autograd worker thread.
    pub fn add_gradient_hook(
        &mut self,
        hook: impl Fn(&Tensor) -> Option<Tensor> + Send + Sync + 'static,
    ) -> HookId {
        self.push(Hook::Gradient(Arc::new(move |grad| Ok(hook(grad)))))
    }

    /// Removes a hook for subsequent forward calls. Existing graphs keep their hooks.
    pub fn remove_hook(&mut self, id: HookId) -> bool {
        if let Some(index) = self.hooks.iter().position(|(key, _)| *key == id) {
            self.hooks.remove(index);
            true
        } else {
            false
        }
    }
}

impl<M: ModuleT> Hooked<M> {
    pub fn try_forward_t(&self, input: &Tensor, train: bool) -> Result<Tensor> {
        let mut input = input.shallow_clone();
        for (_, hook) in &self.hooks {
            if let Hook::Pre(hook) = hook {
                if let Some(replacement) = hook(&self.inner, &input, train) {
                    input = replacement;
                }
            }
        }
        let mut output = self.inner.forward_t(&input, train);
        for (_, hook) in &self.hooks {
            if let Hook::Post(hook) = hook {
                if let Some(replacement) = hook(&self.inner, &input, &output, train) {
                    output = replacement;
                }
            }
        }
        if output.requires_grad()
            && self.hooks.iter().any(|(_, hook)| matches!(hook, Hook::Gradient(_)))
        {
            // Give this invocation its own autograd edge, even when it returned the input.
            output = output.f_alias()?;
            for (_, hook) in &self.hooks {
                if let Hook::Gradient(hook) = hook {
                    attach_gradient_hook(&output, Arc::clone(hook))?;
                }
            }
        }
        Ok(output)
    }
}

impl<M: ModuleT> ModuleT for Hooked<M> {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.try_forward_t(xs, train).unwrap()
    }
}

pub trait ModuleHooksExt: ModuleT + Sized {
    fn with_hooks(self) -> Hooked<Self> {
        Hooked::new(self)
    }
}

impl<M: ModuleT> ModuleHooksExt for M {}

pub(super) fn attach_gradient_hook(output: &Tensor, hook: GradientHook) -> Result<()> {
    let context = Box::into_raw(Box::new(hook)).cast();
    // The native hook consumes context even if registration raises.
    unsafe_torch_err!(torch_sys::at_attach_gradient_hook(
        output.c_tensor,
        context,
        run_hook,
        drop_hook
    ));
    Ok(())
}

unsafe extern "C" fn run_hook(context: *mut c_void, grad: *const c_void) -> *mut C_tensor {
    let result = catch_unwind(AssertUnwindSafe(|| {
        let hook = unsafe { &*context.cast::<GradientHook>() };
        let grad = unsafe { Tensor::clone_from_ptr(grad.cast_mut().cast()) };
        let result = hook(&grad)?.unwrap_or(grad);
        let raw = result.c_tensor;
        std::mem::forget(result);
        Ok::<_, crate::TchError>(raw)
    }));
    result.ok().and_then(Result::ok).unwrap_or(std::ptr::null_mut())
}

unsafe extern "C" fn drop_hook(context: *mut c_void) {
    let _ = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(context.cast::<GradientHook>()));
    }));
}
