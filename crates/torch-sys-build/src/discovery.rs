use crate::{download::install_archive, env_var_rerun, python, version_check};
use anyhow::{Context, Result};
use std::{
    env, fs,
    path::{Path, PathBuf},
};
use tch_gen_declarations::{LibTorch, LibTorchInstallation, LibTorchOs};

const NO_DOWNLOAD_ERROR_MESSAGE: &str = r"
Cannot find a libtorch install, you can either:
- Install libtorch manually and set the LIBTORCH environment variable to appropriate path.
- Use a system wide install in /usr/lib/libtorch.so.
- Use a Python environment with PyTorch installed by setting LIBTORCH_USE_PYTORCH=1

See the readme for more details:
https://github.com/LaurentMazare/tch-rs/blob/main/README.md
";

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

/// Locate LibTorch and optionally add the Python headers to its include paths.
pub fn discover(release: &LibTorch, python_extension: bool) -> Result<LibTorch> {
    let target_os = env::var("CARGO_CFG_TARGET_OS").context("missing Cargo target OS")?;
    let os = match target_os.as_str() {
        "linux" => LibTorchOs::Linux,
        "windows" => LibTorchOs::Windows,
        "macos" => LibTorchOs::Macos,
        os => anyhow::bail!("unsupported TARGET_OS '{os}'"),
    };

    let use_pytorch = env_var_rerun("LIBTORCH_USE_PYTORCH").is_ok();
    let python = if python_extension || use_pytorch {
        python::probe(os, python_extension, use_pytorch, release.number)?
    } else {
        python::PythonProbe::default()
    };
    let mut libtorch_include_dirs = python.include_dirs;

    let (libtorch_lib_dir, cxx11_abi) = if use_pytorch {
        (
            python.lib_dir.context("PyTorch did not report a library directory")?,
            python.cxx11_abi.context("PyTorch did not report a C++11 ABI setting")?,
        )
    } else {
        let root = prepare_libtorch_dir(&target_os, release)?;
        if let Ok(version) = fs::read_to_string(root.join("build-version")) {
            version_check(&version, release.number)?;
        }
        let includes =
            env_var_rerun("LIBTORCH_INCLUDE").map(PathBuf::from).unwrap_or_else(|_| root.clone());
        libtorch_include_dirs
            .extend([includes.join("include"), includes.join("include/torch/csrc/api/include")]);
        let lib = env_var_rerun("LIBTORCH_LIB").map(PathBuf::from).unwrap_or(root);
        let abi = env_var_rerun("LIBTORCH_CXX11_ABI").unwrap_or_else(|_| "1".to_owned());
        (lib.join("lib"), abi)
    };
    let static_link = !matches!(
        env_var_rerun("LIBTORCH_STATIC").as_deref(),
        Err(_) | Ok("0" | "false" | "FALSE")
    );
    let cxx_standard = python
        .cxx_standard
        .or_else(|| installed_cxx_standard(&libtorch_lib_dir))
        .unwrap_or(release.default_cxx_standard);
    let mut libtorch = release.clone();
    libtorch.installation = Some(LibTorchInstallation {
        os,
        cxx11_abi,
        cxx_standard,
        libtorch_include_dirs,
        libtorch_lib_dir,
        static_link,
    });
    Ok(libtorch)
}

fn prepare_libtorch_dir(target_os: &str, release: &LibTorch) -> Result<PathBuf> {
    if let Ok(libtorch) = env_var_rerun("LIBTORCH") {
        return Ok(PathBuf::from(libtorch));
    }
    if target_os == "linux" && Path::new("/usr/lib/libtorch.so").exists() {
        return Ok(PathBuf::from("/usr"));
    }
    if !cfg!(feature = "download-libtorch") {
        anyhow::bail!(NO_DOWNLOAD_ERROR_MESSAGE)
    }

    install_archive(target_os, release)
}
