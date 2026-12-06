fn main() {
    let out_dir = std::env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR");
    let release = rth_gen::build_release().expect("select LibTorch release");
    release
        .rule_pipeline()
        .generate_rth(release.declarations, std::path::Path::new(&out_dir))
        .expect("generate rth tensor methods");

    let os = std::env::var("CARGO_CFG_TARGET_OS").expect("Unable to get TARGET_OS");
    match os.as_str() {
        "linux" | "windows" => {
            if let Some(lib_path) = std::env::var_os("DEP_RTH_LIBTORCH_LIB") {
                println!("cargo:rustc-link-arg=-Wl,-rpath={}", lib_path.to_string_lossy());
            }
            println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
            println!("cargo:rustc-link-arg=-ltorch");
        }
        _ => {}
    }
}
