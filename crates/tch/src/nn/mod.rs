//! A small neural-network library based on Torch.
//!
//! This library tries to stay as close as possible to the original
//! Python and C++ implementations.
pub mod init;
pub use init::{f_init, init, Init};

mod var_store;
pub use var_store::{Path, VarStore, Variables};

pub mod modules;
pub use modules::*;

pub use crate::optim::{
    adam, adamw, rms_prop, sgd, Adadelta, Adafactor, Adagrad, Adam, AdamW, Adamax, Asgd, Lbfgs,
    LbfgsConfig, Muon, NAdam, Optimizer, OptimizerConfig, RAdam, RmsProp, Rprop, Sgd, SparseAdam,
};

pub mod functional;
pub mod utils;
