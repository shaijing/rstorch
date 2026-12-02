//! PyTorch declaration snapshot and LibTorch release metadata.

mod libtorch;

pub use libtorch::{
    LibTorch, LibTorchBuild, LibTorchInstallation, LibTorchOs, LibTorchTarget, LibTorchVersion,
    LIBTORCH_RELEASES,
};

/// The LibTorch release targeted by this workspace.
pub const LIBTORCH: &LibTorch = LibTorchVersion::V2_13_0.release();

pub const DECLARATIONS: &str = LIBTORCH.declarations;
