//! Build-time support for the `rth-sys` Cargo build script.

mod discovery;
mod download;
mod native;
mod python;

pub use discovery::Builder;
pub use native::{cpp_build, has_library, link};

use anyhow::Result;
use std::env;

fn env_var_rerun(name: &str) -> Result<String, env::VarError> {
    println!("cargo:rerun-if-env-changed={name}");
    env::var(name)
}

fn version_check(version: &str, expected_version: &str) -> Result<()> {
    if env_var_rerun("LIBTORCH_BYPASS_VERSION_CHECK").is_ok() {
        return Ok(());
    }
    let version = version.trim().split('+').next().unwrap_or_default();
    if version != expected_version {
        anyhow::bail!(
            "expected PyTorch {expected_version}, got {version}, this check can be bypassed by setting the LIBTORCH_BYPASS_VERSION_CHECK environment variable"
        )
    }
    Ok(())
}
