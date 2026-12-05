//! A small neural-network library based on Torch.
//!
//! This library tries to stay as close as possible to the original
//! Python and C++ implementations.
pub mod init;
pub use init::{Init, f_init, init};

mod var_store;
pub use var_store::{Path, VarStore, Variables};

pub mod modules;
pub use modules::*;

pub use crate::optim::{
    Adadelta, Adafactor, Adagrad, Adam, AdamW, Adamax, Asgd, Lbfgs, LbfgsConfig, Muon, NAdam,
    Optimizer, OptimizerConfig, RAdam, RmsProp, Rprop, Sgd, SparseAdam, adam, adamw, rms_prop, sgd,
};

pub mod functional;
pub mod utils;
