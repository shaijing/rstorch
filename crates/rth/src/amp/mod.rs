//! Automatic mixed precision.

mod autocast;
mod grad_scaling;
mod scaler;

pub use autocast::{AutocastOptions, autocast, autocast_with};

pub use scaler::{GradScaler, GradScalerConfig, GradScalerState, ScaledOptimizer};
