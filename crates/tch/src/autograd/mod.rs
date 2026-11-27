//! Gradient and gradient-tracking controls.

mod backward;
mod grad_mode;

pub use grad_mode::{no_grad, no_grad_guard, with_grad, NoGradGuard};
