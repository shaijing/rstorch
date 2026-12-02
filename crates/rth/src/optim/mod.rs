//! Rust optimizers backed by ATen tensor operations.
//!
//! Build from a model's `VarStore` with [OptimizerConfig::build] or pass
//! tensors directly to [Optimizer::new]. To add a per-parameter algorithm,
//! implement [OptimizerConfig] with its own state and ATen update rule.
//! Implement [OptimizerStep] directly for optimizers that coordinate updates
//! across parameters or use their own batching strategy.
//!
//! Select [OptimizerExecution::Foreach] or [OptimizerExecution::Fused] with
//! [Optimizer::with_execution]. The default selects foreach on CUDA and eager
//! operations elsewhere for algorithms with batch implementations. SGD, Adam,
//! AdamW, Adagrad and RMSprop support foreach. SGD, Adam, AdamW and Adagrad
//! also support fused updates for contiguous floating-point tensors on CPU and CUDA.

mod adadelta;
mod adafactor;
mod adagrad;
mod adam;
mod adam_update;
mod adamax;
mod adamw;
mod adaptive;
mod asgd;
mod batch;
mod lbfgs;
pub mod lr_scheduler;
mod muon;
mod nadam;
mod optimizer;
mod radam;
mod rmsprop;
mod rprop;
mod sgd;
mod sparse_adam;
pub mod swa_utils;
mod tensor_ops;

pub use adadelta::Adadelta;
pub use adafactor::Adafactor;
pub use adagrad::Adagrad;
pub use adam::{adam, Adam};
pub use adam_update::AdamState;
pub use adamax::Adamax;
pub use adamw::{adamw, AdamW};
pub use adaptive::AdaptiveState;
pub use asgd::Asgd;
pub use lbfgs::{Lbfgs, LbfgsConfig, LbfgsState, LineSearch};
pub use muon::{Muon, MuonLrAdjustment};
pub use nadam::NAdam;
pub use optimizer::{
    Optimizer, OptimizerCheckpoint, OptimizerClosureStep, OptimizerConfig, OptimizerExecution,
    OptimizerParameter, OptimizerParameterState, OptimizerState, OptimizerStep, ParameterGroups,
};
pub use radam::RAdam;
pub use rmsprop::{rms_prop, RmsProp, RmsPropState};
pub use rprop::Rprop;
pub use sgd::{sgd, Sgd, SgdState};
pub use sparse_adam::SparseAdam;
