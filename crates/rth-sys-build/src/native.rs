use rth_gen::{LibTorchInstallation, LibTorchOs};

/// Emit Cargo metadata and configure a C++ compiler for this LibTorch installation.
pub fn cpp_build(installation: &LibTorchInstallation) -> cc::Build {
    println!("cargo:rustc-link-search=native={}", installation.libtorch_lib_dir.display());
    #[cfg(unix)]
    if !installation.static_link
        && let Some(out) = std::env::var_os("OUT_DIR")
        && let Err(err) =
            cargo_runtime_dir(std::path::Path::new(&out), &installation.libtorch_lib_dir)
    {
        println!("cargo:warning=Could not expose LibTorch to cargo run: {err}");
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std(&format!("c++{}", installation.cxx_standard))
        .pic(true)
        .warnings(false)
        .includes(&installation.libtorch_include_dirs);
    match installation.os {
        LibTorchOs::Linux | LibTorchOs::Macos => {
            // Expose the LibTorch path to dependent Cargo build scripts.
            println!("cargo:libtorch_lib={}", installation.libtorch_lib_dir.display());
            build
                .flag(format!("-Wl,-rpath={}", installation.libtorch_lib_dir.display()))
                .flag(format!("-D_GLIBCXX_USE_CXX11_ABI={}", installation.cxx11_abi))
                .flag("-DGLOG_USE_GLOG_EXPORT");
        }
        LibTorchOs::Windows => {
            build.flag("/p:DefineConstants=GLOG_USE_GLOG_EXPORT");
        }
    }
    build
}

/// Check for an optional shared library in the LibTorch installation.
pub fn has_library(installation: &LibTorchInstallation, name: &str) -> bool {
    installation.libtorch_lib_dir.join(format!("lib{name}.so")).exists()
        || installation.libtorch_lib_dir.join(format!("{name}.dll")).exists()
}

/// Link a library using the selected LibTorch link mode.
pub fn link(installation: &LibTorchInstallation, lib_name: &str) {
    let prefix = if installation.static_link { "static:+whole-archive,-bundle=" } else { "" };
    println!("cargo:rustc-link-lib={prefix}{lib_name}");
}

// Cargo adds native search paths under its build tree to the loader path
// for run/test. A downstream executable does not inherit our linker flags.
#[cfg(unix)]
fn cargo_runtime_dir(out: &std::path::Path, lib: &std::path::Path) -> std::io::Result<()> {
    let dir = out.join("rth-libtorch");
    let target = std::path::absolute(lib)?;
    if std::fs::read_link(&dir).ok().as_ref() != Some(&target) {
        if dir.is_symlink() {
            std::fs::remove_file(&dir)?;
        }
        std::os::unix::fs::symlink(target, &dir)?;
    }
    println!("cargo:rustc-link-search=native={}", dir.display());
    Ok(())
}

#[cfg(all(test, unix))]
#[test]
fn runtime_path_follows_environment_changes_without_overwriting_files() {
    let tmp = tempfile::tempdir().unwrap();
    let out = tmp.path();
    let link = out.join("rth-libtorch");
    for name in ["first", "first", "second"] {
        let lib = out.join(name);
        cargo_runtime_dir(out, &lib).unwrap();
        assert_eq!(std::fs::read_link(&link).unwrap(), lib);
    }
    std::fs::remove_file(&link).unwrap();
    std::fs::write(&link, "keep").unwrap();
    assert!(cargo_runtime_dir(out, out).is_err());
    assert_eq!(std::fs::read_to_string(link).unwrap(), "keep");
}
