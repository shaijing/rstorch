//! PyTorch declaration snapshot and LibTorch release metadata.

mod libtorch;

pub use libtorch::{
    LibTorch, LibTorchBuild, LibTorchInstallation, LibTorchOs, LibTorchTarget, LibTorchVersion,
    LIBTORCH_RELEASES,
};

/// The LibTorch release targeted by this workspace.
pub const LIBTORCH: &LibTorch = LibTorchVersion::V2_13_0.release();

pub const DECLARATIONS: &str = LIBTORCH.declarations;

/// Select the same declarations and native release in both binding build scripts.
pub fn build_release() -> Result<&'static LibTorch, String> {
    println!("cargo:rerun-if-env-changed=RTH_LIBTORCH_VERSION");
    match std::env::var("RTH_LIBTORCH_VERSION") {
        Ok(version) => LIBTORCH_RELEASES
            .iter()
            .find(|release| release.number == version)
            .ok_or_else(|| format!("unsupported RTH_LIBTORCH_VERSION={version:?}")),
        Err(std::env::VarError::NotPresent) => Ok(LIBTORCH),
        Err(error) => Err(format!("invalid RTH_LIBTORCH_VERSION: {error}")),
    }
}
