//! Gradient and gradient-tracking controls.

mod backward;
pub(crate) mod callback;
mod function;
mod grad_mode;
mod saved_hooks;

pub use backward::{GradOptions, grad};
pub use function::{AutogradFunction, BackwardContext, ForwardContext, apply};
pub use grad_mode::{
    NoGradGuard, detect_anomaly, inference_mode, is_inference_mode_enabled, no_grad, no_grad_guard,
    with_grad,
};
pub use saved_hooks::saved_tensors_hooks;
