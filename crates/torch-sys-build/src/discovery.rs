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
- Install PyTorch in the project's .venv or an active virtual environment.
- Use PyTorch from the Python interpreter on PATH by setting LIBTORCH_USE_PYTORCH=1.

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

/// Resolve a LibTorch installation for a Cargo build script.
///
/// By default this searches for LibTorch automatically. Call [`Builder::auto`]
/// to select that mode explicitly. Setting a LibTorch root or directory
/// selects a manual installation. Explicit include directories and the
/// library directory override the corresponding paths derived from the root.
///
/// ```no_run
/// use tch_gen_declarations::LIBTORCH;
/// use torch_sys_build::{Builder, cpp_build};
///
/// # fn main() -> anyhow::Result<()> {
/// let libtorch = Builder::new(LIBTORCH)
///     .libtorch_root("/opt/libtorch")
///     .cxx11_abi(true)
///     .build()?;
/// let mut cpp = cpp_build(libtorch.installation.as_ref().unwrap());
/// cpp.file("wrapper.cpp").compile("wrapper");
/// # Ok(())
/// # }
/// ```
pub struct Builder<'a> {
    release: &'a LibTorch,
    python_extension: bool,
    root: Option<PathBuf>,
    include_dirs: Option<Vec<PathBuf>>,
    lib_dir: Option<PathBuf>,
    cxx11_abi: Option<bool>,
    cxx_standard: Option<u16>,
    static_link: Option<bool>,
}

impl<'a> Builder<'a> {
    /// Start with automatic discovery for the given LibTorch release.
    pub fn new(release: &'a LibTorch) -> Self {
        Self {
            release,
            python_extension: false,
            root: None,
            include_dirs: None,
            lib_dir: None,
            cxx11_abi: None,
            cxx_standard: None,
            static_link: None,
        }
    }

    /// Select discovery through the environment, system installation, or
    /// optional download. Clears any manual paths and keeps compiler settings.
    pub fn auto(mut self) -> Self {
        self.root = None;
        self.include_dirs = None;
        self.lib_dir = None;
        self
    }

    /// Add the active Python interpreter's headers.
    pub fn python_extension(mut self, enabled: bool) -> Self {
        self.python_extension = enabled;
        self
    }

    /// Set the installation root containing `include` and `lib`.
    pub fn libtorch_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.root = Some(root.into());
        self
    }

    /// Set the exact LibTorch header search paths.
    pub fn include_dirs(mut self, dirs: impl IntoIterator<Item = impl Into<PathBuf>>) -> Self {
        self.include_dirs = Some(dirs.into_iter().map(Into::into).collect());
        self
    }

    /// Set the exact directory containing the LibTorch libraries.
    pub fn lib_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.lib_dir = Some(dir.into());
        self
    }

    /// Override `_GLIBCXX_USE_CXX11_ABI`. Manual installations default to `1`.
    pub fn cxx11_abi(mut self, enabled: bool) -> Self {
        self.cxx11_abi = Some(enabled);
        self
    }

    /// Override the detected C++ standard, for example with `20` for C++20.
    pub fn cxx_standard(mut self, standard: u16) -> Self {
        self.cxx_standard = Some(standard);
        self
    }

    /// Override the link mode. Manual installations default to dynamic linking.
    pub fn static_link(mut self, enabled: bool) -> Self {
        self.static_link = Some(enabled);
        self
    }

    /// Resolve the installation. For manual layouts, provide a root or both
    /// the exact header search paths and the library directory.
    pub fn build(self) -> Result<LibTorch> {
        let target_os = env::var("CARGO_CFG_TARGET_OS").context("missing Cargo target OS")?;
        self.build_for_target(&target_os)
    }

    fn build_for_target(mut self, target_os: &str) -> Result<LibTorch> {
        let os = match target_os {
            "linux" => LibTorchOs::Linux,
            "windows" => LibTorchOs::Windows,
            "macos" => LibTorchOs::Macos,
            os => anyhow::bail!("unsupported TARGET_OS '{os}'"),
        };
        let release = self.release;
        let mut installation =
            if self.root.is_some() || self.include_dirs.is_some() || self.lib_dir.is_some() {
                self.manual_installation(os)?
            } else {
                discover_installation(release, self.python_extension, target_os, os)?
            };
        if let Some(enabled) = self.cxx11_abi {
            installation.cxx11_abi = u8::from(enabled).to_string();
        }
        if let Some(standard) = self.cxx_standard {
            installation.cxx_standard = standard;
        }
        if let Some(enabled) = self.static_link {
            installation.static_link = enabled;
        }
        let mut libtorch = release.clone();
        libtorch.installation = Some(installation);
        Ok(libtorch)
    }

    fn manual_installation(&mut self, os: LibTorchOs) -> Result<LibTorchInstallation> {
        let root = self.root.as_deref();
        let libtorch_lib_dir = self
            .lib_dir
            .take()
            .or_else(|| root.map(|dir| dir.join("lib")))
            .context("manual LibTorch configuration requires libtorch_root or lib_dir")?;
        let includes = self
            .include_dirs
            .take()
            .or_else(|| root.map(libtorch_includes))
            .context("manual LibTorch configuration requires libtorch_root or include_dirs")?;
        if let Some(root) = root {
            check_root_version(root, self.release.number)?;
        }
        let mut libtorch_include_dirs = if self.python_extension {
            let interpreter = python::virtualenv_python();
            python::probe(interpreter.as_deref(), true, false, self.release.number)?.include_dirs
        } else {
            Vec::new()
        };
        libtorch_include_dirs.extend(includes);
        Ok(LibTorchInstallation {
            os,
            cxx11_abi: "1".to_owned(),
            cxx_standard: self
                .cxx_standard
                .take()
                .or_else(|| installed_cxx_standard(&libtorch_lib_dir))
                .unwrap_or(self.release.default_cxx_standard),
            libtorch_include_dirs,
            libtorch_lib_dir,
            static_link: false,
        })
    }
}

fn libtorch_includes(root: &Path) -> Vec<PathBuf> {
    vec![root.join("include"), root.join("include/torch/csrc/api/include")]
}

fn check_root_version(root: &Path, expected_version: &str) -> Result<()> {
    if let Ok(version) = fs::read_to_string(root.join("build-version")) {
        version_check(&version, expected_version)?;
    }
    Ok(())
}

fn discover_installation(
    release: &LibTorch,
    python_extension: bool,
    target_os: &str,
    os: LibTorchOs,
) -> Result<LibTorchInstallation> {
    let explicit_pytorch = env_var_rerun("LIBTORCH_USE_PYTORCH").is_ok();
    let standalone_root = env_var_rerun("LIBTORCH").ok().map(PathBuf::from);
    let interpreter = python::virtualenv_python();
    let use_pytorch = explicit_pytorch || (standalone_root.is_none() && interpreter.is_some());
    let python = if python_extension || use_pytorch {
        python::probe(interpreter.as_deref(), python_extension, use_pytorch, release.number)?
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
        let root = match standalone_root {
            Some(root) => root,
            None => prepare_libtorch_dir(target_os, release)?,
        };
        check_root_version(&root, release.number)?;
        let includes =
            env_var_rerun("LIBTORCH_INCLUDE").map(PathBuf::from).unwrap_or_else(|_| root.clone());
        libtorch_include_dirs.extend(libtorch_includes(&includes));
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
    Ok(LibTorchInstallation {
        os,
        cxx11_abi,
        cxx_standard,
        libtorch_include_dirs,
        libtorch_lib_dir,
        static_link,
    })
}

fn prepare_libtorch_dir(target_os: &str, release: &LibTorch) -> Result<PathBuf> {
    if target_os == "linux" && Path::new("/usr/lib/libtorch.so").exists() {
        return Ok(PathBuf::from("/usr"));
    }
    if !cfg!(feature = "download-libtorch") {
        anyhow::bail!(NO_DOWNLOAD_ERROR_MESSAGE)
    }

    install_archive(target_os, release)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tch_gen_declarations::LIBTORCH;

    #[test]
    fn manual_root_uses_standard_layout() -> Result<()> {
        let root = Path::new("libtorch-test-root");
        let libtorch = Builder::new(LIBTORCH).libtorch_root(root).build_for_target("linux")?;
        let installation = libtorch.installation.unwrap();
        assert_eq!(installation.libtorch_lib_dir, root.join("lib"));
        assert_eq!(
            installation.libtorch_include_dirs,
            [root.join("include"), root.join("include/torch/csrc/api/include")]
        );
        assert_eq!(installation.cxx11_abi, "1");
        assert_eq!(installation.cxx_standard, LIBTORCH.default_cxx_standard);
        assert!(!installation.static_link);
        Ok(())
    }

    #[test]
    fn manual_paths_and_build_settings_override_defaults() -> Result<()> {
        let libtorch = Builder::new(LIBTORCH)
            .libtorch_root("libtorch-test-root")
            .include_dirs(["headers", "api"])
            .lib_dir("libraries")
            .cxx11_abi(false)
            .cxx_standard(23)
            .static_link(true)
            .build_for_target("linux")?;
        let installation = libtorch.installation.unwrap();
        assert_eq!(installation.libtorch_include_dirs, [PathBuf::from("headers"), "api".into()]);
        assert_eq!(installation.libtorch_lib_dir, Path::new("libraries"));
        assert_eq!(installation.cxx11_abi, "0");
        assert_eq!(installation.cxx_standard, 23);
        assert!(installation.static_link);
        Ok(())
    }

    #[test]
    fn split_installation_requires_both_paths_without_a_root() {
        let result = Builder::new(LIBTORCH).lib_dir("libraries").build_for_target("linux");
        assert!(matches!(result, Err(error) if error.to_string().contains("include_dirs")));
    }

    #[test]
    fn auto_clears_manual_paths_and_keeps_build_settings() {
        let builder = Builder::new(LIBTORCH)
            .libtorch_root("libtorch")
            .include_dirs(["headers"])
            .lib_dir("libraries")
            .python_extension(true)
            .static_link(true)
            .auto();
        assert!(builder.root.is_none());
        assert!(builder.include_dirs.is_none());
        assert!(builder.lib_dir.is_none());
        assert!(builder.python_extension);
        assert_eq!(builder.static_link, Some(true));
    }
}
