//! Torchvision-style transforms for image tensors.
//!
//! Transform sizes are specified as height, then width. Tensor images use
//! `[..., C, H, W]`. Decoded images from the `image` crate can use
//! [functional::pil] before conversion to tensors.

pub mod functional;
mod transforms;
pub mod v2;

pub use functional::{InterpolationMode, PaddingMode, Size};
pub use transforms::*;
