// The LIBTORCH environment variable can be used to specify the directory
// where libtorch has been installed.
// When not specified this script downloads the cpu version for libtorch
// and extracts it in OUT_DIR.
//
// Use TORCH_CUDA_VERSION to select a published CUDA build, such as cu130.

//! Build-time support for the `torch-sys` Cargo build script.

mod download;

use anyhow::{Context, Result};
use download::{download, extract};
use std::path::{Path, PathBuf};
use std::{env, fs};
use tch_gen_declarations::{LibTorch as LibTorchRelease, LibTorchBuild, LibTorchTarget};

const PYTHON_PRINT_PYTORCH_DETAILS: &str = r"
import torch
from torch.utils import cpp_extension
print('LIBTORCH_VERSION:', torch.__version__.split('+')[0])
print('LIBTORCH_CXX11:', torch._C._GLIBCXX_USE_CXX11_ABI)
for include_path in cpp_extension.include_paths():
  print('LIBTORCH_INCLUDE:', include_path)
for library_path in cpp_extension.library_paths():
  print('LIBTORCH_LIB:', library_path)
";

const PYTHON_PRINT_INCLUDE_PATH: &str = r"
import sysconfig
print('PYTHON_INCLUDE:', sysconfig.get_path('include'))
";

const NO_DOWNLOAD_ERROR_MESSAGE: &str = r"
Cannot find a libtorch install, you can either:
- Install libtorch manually and set the LIBTORCH environment variable to appropriate path.
- Use a system wide install in /usr/lib/libtorch.so.
- Use a Python environment with PyTorch installed by setting LIBTORCH_USE_PYTORCH=1

See the readme for more details:
https://github.com/LaurentMazare/tch-rs/blob/main/README.md
";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkType {
    Dynamic,
    Static,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Os {
    Linux,
    Macos,
    Windows,
}

/// A LibTorch installation and its native build settings.
#[derive(Debug, Clone)]
pub struct LibTorch {
    os: Os,
    cxx11_abi: String,
    libtorch_include_dirs: Vec<PathBuf>,
    libtorch_lib_dir: PathBuf,
    link_type: LinkType,
}

fn env_var_rerun(name: &str) -> Result<String, env::VarError> {
    println!("cargo:rerun-if-env-changed={name}");
    env::var(name)
}

fn version_check(version: &str, expected_version: &str) -> Result<()> {
    if env_var_rerun("LIBTORCH_BYPASS_VERSION_CHECK").is_ok() {
        return Ok(());
    }
    let version = version.trim();
    // Typical version number is 2.13.0+cpu or 2.13.0+cu129
    let version = match version.split_once('+') {
        None => version,
        Some((version, _)) => version,
    };
    if version != expected_version {
        anyhow::bail!("expected PyTorch {expected_version}, got {version}, this check can be bypassed by setting the LIBTORCH_BYPASS_VERSION_CHECK environment variable")
    }
    Ok(())
}

impl LibTorch {
    /// Locate LibTorch and optionally add the Python headers to its include paths.
    pub fn discover(release: &LibTorchRelease, python_extension: bool) -> Result<Self> {
        let expected_version = release.number;
        let os = match env::var("CARGO_CFG_TARGET_OS").expect("Unable to get TARGET_OS").as_str() {
            "linux" => Os::Linux,
            "windows" => Os::Windows,
            "macos" => Os::Macos,
            os => anyhow::bail!("unsupported TARGET_OS '{os}'"),
        };
        // Locate the currently active Python binary, similar to:
        // https://github.com/PyO3/maturin/blob/243b8ec91d07113f97a6fe74d9b2dcb88086e0eb/src/target.rs#L547
        let python_interpreter = match os {
            Os::Windows => PathBuf::from("python.exe"),
            Os::Linux | Os::Macos => {
                if env::var_os("VIRTUAL_ENV").is_some() {
                    PathBuf::from("python")
                } else {
                    PathBuf::from("python3")
                }
            }
        };
        let mut libtorch_include_dirs = vec![];
        if python_extension {
            let output = std::process::Command::new(&python_interpreter)
                .arg("-c")
                .arg(PYTHON_PRINT_INCLUDE_PATH)
                .output()
                .with_context(|| format!("error running {python_interpreter:?}"))?;
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                if let Some(path) = line.strip_prefix("PYTHON_INCLUDE: ") {
                    libtorch_include_dirs.push(PathBuf::from(path))
                }
            }
        }
        let mut libtorch_lib_dir = None;
        let cxx11_abi = if env_var_rerun("LIBTORCH_USE_PYTORCH").is_ok() {
            let output = std::process::Command::new(&python_interpreter)
                .arg("-c")
                .arg(PYTHON_PRINT_PYTORCH_DETAILS)
                .output()
                .with_context(|| format!("error running {python_interpreter:?}"))?;
            let mut cxx11_abi = None;
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                if let Some(version) = line.strip_prefix("LIBTORCH_VERSION: ") {
                    version_check(version, expected_version)?
                }
                match line.strip_prefix("LIBTORCH_CXX11: ") {
                    Some("True") => cxx11_abi = Some("1".to_owned()),
                    Some("False") => cxx11_abi = Some("0".to_owned()),
                    _ => {}
                }
                if let Some(path) = line.strip_prefix("LIBTORCH_INCLUDE: ") {
                    libtorch_include_dirs.push(PathBuf::from(path))
                }
                if let Some(path) = line.strip_prefix("LIBTORCH_LIB: ") {
                    libtorch_lib_dir = Some(PathBuf::from(path))
                }
            }
            match cxx11_abi {
                Some(cxx11_abi) => cxx11_abi,
                None => anyhow::bail!("no cxx11 abi returned by python {output:?}"),
            }
        } else {
            let libtorch = Self::prepare_libtorch_dir(os, release)?;
            let includes = env_var_rerun("LIBTORCH_INCLUDE")
                .map(PathBuf::from)
                .unwrap_or_else(|_| libtorch.clone());
            let lib = env_var_rerun("LIBTORCH_LIB")
                .map(PathBuf::from)
                .unwrap_or_else(|_| libtorch.clone());
            let mut version_file = libtorch;
            version_file.push("build-version");
            if version_file.exists() {
                if let Ok(version) = std::fs::read_to_string(&version_file) {
                    version_check(&version, expected_version)?
                }
            }
            libtorch_include_dirs.push(includes.join("include"));
            libtorch_include_dirs.push(includes.join("include/torch/csrc/api/include"));
            libtorch_lib_dir = Some(lib.join("lib"));
            env_var_rerun("LIBTORCH_CXX11_ABI").unwrap_or_else(|_| "1".to_owned())
        };
        let libtorch_lib_dir = libtorch_lib_dir.expect("no libtorch lib dir found");
        let link_type = match env_var_rerun("LIBTORCH_STATIC").as_deref() {
            Err(_) | Ok("0") | Ok("false") | Ok("FALSE") => LinkType::Dynamic,
            Ok(_) => LinkType::Static,
        };
        Ok(Self { os, cxx11_abi, libtorch_include_dirs, libtorch_lib_dir, link_type })
    }

    fn check_system_location(os: Os) -> Option<PathBuf> {
        match os {
            Os::Linux => Path::new("/usr/lib/libtorch.so").exists().then(|| PathBuf::from("/usr")),
            _ => None,
        }
    }

    fn prepare_libtorch_dir(os: Os, release: &LibTorchRelease) -> Result<PathBuf> {
        if let Ok(libtorch) = env_var_rerun("LIBTORCH") {
            return Ok(PathBuf::from(libtorch));
        }
        if let Some(path) = Self::check_system_location(os) {
            return Ok(path);
        }
        if !cfg!(feature = "download-libtorch") {
            anyhow::bail!(NO_DOWNLOAD_ERROR_MESSAGE)
        }

        let target_os = env::var("CARGO_CFG_TARGET_OS")?;
        let arch = env::var("CARGO_CFG_TARGET_ARCH")?;
        let version = release.number;
        let target = LibTorchTarget::from_os_arch(&target_os, &arch).with_context(|| {
            format!("no prebuilt LibTorch {version} archive for {arch}-{target_os}; set LIBTORCH to a local installation")
        })?;
        let requested = env_var_rerun("TORCH_CUDA_VERSION").ok();
        let build =
            select_libtorch_build(release, target, requested.as_deref()).with_context(|| {
                format!("cannot select a LibTorch {version} archive for {arch}-{target_os}")
            })?;
        let url = release.archive_url(target, build).context("missing LibTorch archive URL")?;

        let cache = PathBuf::from(env::var_os("OUT_DIR").context("OUT_DIR variable not set")?)
            .join("libtorch")
            .join(format!("{version}-{}", build.tag()));
        let libtorch_dir = cache.join("libtorch");
        let complete = cache.join(".complete");
        if !complete.is_file() || !libtorch_dir.is_dir() {
            if cache.exists() {
                fs::remove_dir_all(&cache)?;
            }
            fs::create_dir_all(&cache)?;
            let archive = cache.join("libtorch.zip");
            download(&url, &archive).with_context(|| format!("download {url}"))?;
            extract(&archive, &cache).with_context(|| format!("extract {url}"))?;
            anyhow::ensure!(libtorch_dir.is_dir(), "missing libtorch directory in {url}");
            fs::write(complete, [])?;
        }
        Ok(libtorch_dir)
    }

    /// Emit Cargo metadata and configure a C++ compiler for this LibTorch installation.
    pub fn cpp_build(&self) -> cc::Build {
        println!("cargo:rustc-link-search=native={}", self.libtorch_lib_dir.display());
        let mut build = cc::Build::new();
        build.cpp(true).pic(true).warnings(false).includes(&self.libtorch_include_dirs);
        match self.os {
            Os::Linux | Os::Macos => {
                // Expose the LibTorch path to dependent Cargo build scripts.
                println!("cargo:libtorch_lib={}", self.libtorch_lib_dir.display());
                build
                    .flag(format!("-Wl,-rpath={}", self.libtorch_lib_dir.display()))
                    .flag("-std=c++17")
                    .flag(format!("-D_GLIBCXX_USE_CXX11_ABI={}", self.cxx11_abi))
                    .flag("-DGLOG_USE_GLOG_EXPORT");
            }
            Os::Windows => {
                build.flag("/std:c++17").flag("/p:DefineConstants=GLOG_USE_GLOG_EXPORT");
            }
        }
        build
    }

    /// Check for an optional shared library in the LibTorch installation.
    pub fn has_library(&self, name: &str) -> bool {
        self.libtorch_lib_dir.join(format!("lib{name}.so")).exists()
            || self.libtorch_lib_dir.join(format!("{name}.dll")).exists()
    }

    /// Indicate whether the caller needs the static LibTorch dependencies.
    pub fn is_static(&self) -> bool {
        self.link_type == LinkType::Static
    }

    /// Link a library using the selected LibTorch link mode.
    pub fn link(&self, lib_name: &str) {
        match self.link_type {
            LinkType::Dynamic => println!("cargo:rustc-link-lib={lib_name}"),
            LinkType::Static => {
                println!("cargo:rustc-link-lib=static:+whole-archive,-bundle={lib_name}")
            }
        }
    }
}

fn select_libtorch_build(
    release: &LibTorchRelease,
    target: LibTorchTarget,
    requested: Option<&str>,
) -> Result<LibTorchBuild> {
    let supported = release.supported_builds(target);
    if supported.is_empty() {
        anyhow::bail!("no release archive is available; set LIBTORCH to a local installation");
    }
    let tag = match requested {
        None => "cpu".to_owned(),
        Some(requested) => {
            let requested = requested.trim().to_ascii_lowercase();
            let cuda = requested.strip_prefix("cu").unwrap_or(&requested);
            let mut parts = cuda.split('.');
            let major = parts.next().unwrap_or_default();
            match parts.next() {
                Some(minor) if minor.len() == 1 => format!("cu{major}{minor}"),
                _ => format!("cu{cuda}"),
            }
        }
    };
    supported.iter().copied().find(|build| build.tag() == tag).with_context(|| {
        let supported = supported.iter().map(|build| build.tag()).collect::<Vec<_>>().join(", ");
        let requested = requested.unwrap_or_default();
        format!("unsupported TORCH_CUDA_VERSION={requested:?}; available builds: {supported} (unset TORCH_CUDA_VERSION to use CPU)")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch_gen_declarations::LibTorchVersion;

    #[test]
    fn selects_cuda_aliases_and_defaults_to_cpu() -> Result<()> {
        let version = LibTorchVersion::V2_13_0.release();
        let target = LibTorchTarget::LinuxX86_64;
        for request in ["13.0", "130", " cu130 ", "CU13.0.1"] {
            assert_eq!(
                select_libtorch_build(version, target, Some(request))?,
                LibTorchBuild::Cuda130
            );
        }
        assert_eq!(select_libtorch_build(version, target, None)?, LibTorchBuild::Cpu);
        assert!(select_libtorch_build(version, target, Some("1.30")).is_err());
        Ok(())
    }

    #[test]
    fn rejects_cuda_builds_unavailable_for_release_or_target() {
        let linux = LibTorchTarget::LinuxX86_64;
        assert!(
            select_libtorch_build(LibTorchVersion::V2_11_0.release(), linux, Some("cu128")).is_ok()
        );
        let version = LibTorchVersion::V2_13_0.release();
        let error = select_libtorch_build(version, linux, Some("cu128")).unwrap_err().to_string();
        assert!(error.contains("cu132"));
        assert!(select_libtorch_build(version, LibTorchTarget::MacosArm64, Some("cu130")).is_err());
    }
}
