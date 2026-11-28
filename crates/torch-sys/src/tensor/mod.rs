//! Core tensor handles and generated ATen bindings.

mod borrow;
pub mod core;
mod element;
pub mod generated;
mod handle;

pub(crate) use borrow::TensorPointers;
pub use borrow::TensorRef;
pub use core::*;
pub use element::TensorElement;
pub use handle::TensorHandle;
