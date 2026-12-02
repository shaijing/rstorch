//! Automatic mixed precision.

mod autocast;
mod grad_scaling;
mod scaler;

pub use autocast::{autocast, autocast_with, AutocastOptions};

pub use scaler::{GradScaler, GradScalerConfig, GradScalerState, ScaledOptimizer};
