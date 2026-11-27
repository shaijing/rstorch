//! Automatic mixed precision.

mod autocast;
mod grad_scaling;

pub use autocast::{autocast, autocast_with, AutocastOptions};
