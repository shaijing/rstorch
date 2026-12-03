//! LibTorch release metadata and the optional ATen binding generator.

mod libtorch;

#[cfg(feature = "codegen")]
mod codegen;

#[cfg(feature = "codegen")]
pub use codegen::{
    Binding, Candidate, DefaultArgument, DefaultArgumentPolicy, OperatorSelection, Rule,
    RulePipeline, cpp_sources, generate, generate_rth, generate_sys, generate_with_report,
};

pub use libtorch::{
    LIBTORCH_RELEASES, LibTorch, LibTorchBuild, LibTorchInstallation, LibTorchOs, LibTorchTarget,
    LibTorchVersion,
};

/// The LibTorch release targeted by this workspace.
pub const LIBTORCH: &LibTorch = LibTorchVersion::V2_13_0.release();

#[cfg(feature = "codegen")]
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
