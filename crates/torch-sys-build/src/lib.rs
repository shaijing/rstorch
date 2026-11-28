//! Build-time support for the `torch-sys` Cargo build script.

mod download;

use anyhow::{Context, Result};
use download::{download, extract};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};
use tch_gen_declarations::{LibTorch as LibTorchRelease, LibTorchBuild, LibTorchTarget};

const PYTHON_PROBE: &str = r"
import sys

if 'headers' in sys.argv:
    import sysconfig
    print('INCLUDE:', sysconfig.get_path('include'))

if 'torch' in sys.argv:
    import re
    import torch
    from torch.utils import cpp_extension
    print('VERSION:', torch.__version__)
    print('ABI:', int(torch._C._GLIBCXX_USE_CXX11_ABI))
    standard = re.search(r'(?m)^\s*- C\+\+ Version:\s*(\d+)', torch.__config__.show())
    if standard is not None:
        print('CXX_VERSION:', standard.group(1))
    for path in cpp_extension.include_paths():
        print('INCLUDE:', path)
    for path in cpp_extension.library_paths():
        print('LIB:', path)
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
    cxx_standard: u16,
    libtorch_include_dirs: Vec<PathBuf>,
    libtorch_lib_dir: PathBuf,
    static_link: bool,
}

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
        anyhow::bail!("expected PyTorch {expected_version}, got {version}, this check can be bypassed by setting the LIBTORCH_BYPASS_VERSION_CHECK environment variable")
    }
    Ok(())
}

fn cxx_standard_from_version(version: &str) -> Option<u16> {
    match version {
        "201703" => Some(17),
        "202002" => Some(20),
        "202302" => Some(23),
        _ => None,
    }
}

fn installed_cxx_standard(lib_dir: &Path) -> Option<u16> {
    // Standalone archives and Python wheels can install the config in different directories.
    ["cmake", "../share/cmake"].into_iter().find_map(|dir| {
        let path = lib_dir.join(dir).join("Torch/TorchConfig.cmake");
        let config = fs::read_to_string(&path).ok()?;
        println!("cargo:rerun-if-changed={}", path.display());
        config.lines().find_map(|line| {
            let mut words = line.split_whitespace();
            if words.next()? != "CXX_STANDARD" {
                return None;
            }
            words.next()?.trim_end_matches(')').parse().ok()
        })
    })
}

impl LibTorch {
    /// Locate LibTorch and optionally add the Python headers to its include paths.
    pub fn discover(release: &LibTorchRelease, python_extension: bool) -> Result<Self> {
        let target_os = env::var("CARGO_CFG_TARGET_OS").context("missing Cargo target OS")?;
        let os = match target_os.as_str() {
            "linux" => Os::Linux,
            "windows" => Os::Windows,
            "macos" => Os::Macos,
            os => anyhow::bail!("unsupported TARGET_OS '{os}'"),
        };

        let use_pytorch = env_var_rerun("LIBTORCH_USE_PYTORCH").is_ok();
        let mut libtorch_include_dirs = Vec::new();
        let mut python_lib_dir = None;
        let mut python_abi = None;
        let mut python_cxx_standard = None;
        if python_extension || use_pytorch {
            let python = match os {
                Os::Windows => "python.exe",
                _ if env::var_os("VIRTUAL_ENV").is_some() => "python",
                _ => "python3",
            };
            let mut command = Command::new(python);
            command.args(["-c", PYTHON_PROBE]);
            if python_extension {
                command.arg("headers");
            }
            if use_pytorch {
                command.arg("torch");
            }
            let output = command.output().with_context(|| format!("error running {python:?}"))?;
            anyhow::ensure!(
                output.status.success(),
                "{python} failed to probe LibTorch or Python headers: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            );
            for line in String::from_utf8_lossy(&output.stdout).lines() {
                match line.split_once(": ") {
                    Some(("VERSION", version)) => version_check(version, release.number)?,
                    Some(("ABI", abi @ ("0" | "1"))) => python_abi = Some(abi.to_owned()),
                    Some(("CXX_VERSION", version)) => {
                        python_cxx_standard = cxx_standard_from_version(version);
                    }
                    Some(("INCLUDE", path)) => libtorch_include_dirs.push(PathBuf::from(path)),
                    Some(("LIB", path)) => python_lib_dir = Some(PathBuf::from(path)),
                    _ => {}
                }
            }
        }

        let (libtorch_lib_dir, cxx11_abi) = if use_pytorch {
            (
                python_lib_dir.context("PyTorch did not report a library directory")?,
                python_abi.context("PyTorch did not report a C++11 ABI setting")?,
            )
        } else {
            let root = Self::prepare_libtorch_dir(&target_os, release)?;
            if let Ok(version) = fs::read_to_string(root.join("build-version")) {
                version_check(&version, release.number)?;
            }
            let includes = env_var_rerun("LIBTORCH_INCLUDE")
                .map(PathBuf::from)
                .unwrap_or_else(|_| root.clone());
            libtorch_include_dirs.extend([
                includes.join("include"),
                includes.join("include/torch/csrc/api/include"),
            ]);
            let lib = env_var_rerun("LIBTORCH_LIB").map(PathBuf::from).unwrap_or(root);
            let abi = env_var_rerun("LIBTORCH_CXX11_ABI").unwrap_or_else(|_| "1".to_owned());
            (lib.join("lib"), abi)
        };
        let static_link = !matches!(
            env_var_rerun("LIBTORCH_STATIC").as_deref(),
            Err(_) | Ok("0" | "false" | "FALSE")
        );
        let cxx_standard = python_cxx_standard
            .or_else(|| installed_cxx_standard(&libtorch_lib_dir))
            .unwrap_or(release.cxx_standard);
        Ok(Self {
            os,
            cxx11_abi,
            cxx_standard,
            libtorch_include_dirs,
            libtorch_lib_dir,
            static_link,
        })
    }

    fn prepare_libtorch_dir(target_os: &str, release: &LibTorchRelease) -> Result<PathBuf> {
        if let Ok(libtorch) = env_var_rerun("LIBTORCH") {
            return Ok(PathBuf::from(libtorch));
        }
        if target_os == "linux" && Path::new("/usr/lib/libtorch.so").exists() {
            return Ok(PathBuf::from("/usr"));
        }
        if !cfg!(feature = "download-libtorch") {
            anyhow::bail!(NO_DOWNLOAD_ERROR_MESSAGE)
        }

        let arch = env::var("CARGO_CFG_TARGET_ARCH")?;
        let version = release.number;
        let target = LibTorchTarget::from_os_arch(target_os, &arch).with_context(|| {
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
        build
            .cpp(true)
            .std(&format!("c++{}", self.cxx_standard))
            .pic(true)
            .warnings(false)
            .includes(&self.libtorch_include_dirs);
        match self.os {
            Os::Linux | Os::Macos => {
                // Expose the LibTorch path to dependent Cargo build scripts.
                println!("cargo:libtorch_lib={}", self.libtorch_lib_dir.display());
                build
                    .flag(format!("-Wl,-rpath={}", self.libtorch_lib_dir.display()))
                    .flag(format!("-D_GLIBCXX_USE_CXX11_ABI={}", self.cxx11_abi))
                    .flag("-DGLOG_USE_GLOG_EXPORT");
            }
            Os::Windows => {
                build.flag("/p:DefineConstants=GLOG_USE_GLOG_EXPORT");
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
        self.static_link
    }

    /// Link a library using the selected LibTorch link mode.
    pub fn link(&self, lib_name: &str) {
        let prefix = if self.static_link { "static:+whole-archive,-bundle=" } else { "" };
        println!("cargo:rustc-link-lib={prefix}{lib_name}");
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
