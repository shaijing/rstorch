use rth_gen_declarations::{LibTorchInstallation, LibTorchOs};

/// Emit Cargo metadata and configure a C++ compiler for this LibTorch installation.
pub fn cpp_build(installation: &LibTorchInstallation) -> cc::Build {
    println!("cargo:rustc-link-search=native={}", installation.libtorch_lib_dir.display());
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
