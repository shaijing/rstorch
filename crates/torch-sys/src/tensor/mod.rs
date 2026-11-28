//! Core Tensor and generated ATen bindings.

pub mod core;
mod element;
pub mod generated;

pub use core::*;
pub use element::TensorElement;
