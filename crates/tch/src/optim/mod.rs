//! Rust optimizers backed by ATen tensor operations.
//!
//! Build from a model's `VarStore` with [OptimizerConfig::build] or pass
//! tensors directly to [Optimizer::new]. To add a per-parameter algorithm,
//! implement [OptimizerConfig] with its own state and ATen update rule.
//! Implement [OptimizerStep] directly for optimizers that coordinate updates
//! across parameters or use their own batching strategy.

//! Select [OptimizerExecution::Foreach] or [OptimizerExecution::Fused] with
//! [Optimizer::with_execution]. The default selects foreach on CUDA and eager
//! operations elsewhere. SGD, Adam, AdamW and RMSprop support foreach. SGD,
//! Adam and AdamW also support fused updates for contiguous floating-point
//! tensors on CPU and CUDA.

mod adam;
mod adam_update;
mod adamw;
mod batch;
mod optimizer;
mod rmsprop;
mod sgd;
mod tensor_ops;

pub use adam::{adam, Adam};
pub use adam_update::AdamState;
pub use adamw::{adamw, AdamW};
pub use optimizer::{
    Optimizer, OptimizerCheckpoint, OptimizerClosureStep, OptimizerConfig, OptimizerExecution,
    OptimizerParameter, OptimizerParameterState, OptimizerState, OptimizerStep, ParameterGroups,
};
pub use rmsprop::{rms_prop, RmsProp, RmsPropState};
pub use sgd::{sgd, Sgd, SgdState};
