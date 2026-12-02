//! Gradient and gradient-tracking controls.

mod backward;
pub(crate) mod callback;
mod function;
mod grad_mode;
mod saved_hooks;

pub use backward::{grad, GradOptions};
pub use function::{apply, AutogradFunction, BackwardContext, ForwardContext};
pub use grad_mode::{
    detect_anomaly, inference_mode, is_inference_mode_enabled, no_grad, no_grad_guard, with_grad,
    NoGradGuard,
};
pub use saved_hooks::saved_tensors_hooks;
