//! Training optimizers.

mod ffi;
mod optimizer;

pub use ffi::COptimizer;
pub use optimizer::{
    adam, adamw, rms_prop, sgd, Adam, AdamW, Optimizer, OptimizerConfig, RmsProp, Sgd,
};
