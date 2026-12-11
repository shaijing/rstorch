use anyhow::{Context, Result};

fn main() -> Result<()> {
    let os = std::env::var("CARGO_CFG_TARGET_OS").context("read Cargo target OS")?;
    if matches!(os.as_str(), "linux" | "windows")
        && let Some(lib_path) = std::env::var_os("DEP_RTH_LIBTORCH_LIB")
    {
        println!("cargo:rustc-link-arg=-Wl,-rpath={}", lib_path.to_string_lossy());
        println!("cargo:rustc-link-arg=-Wl,--no-as-needed");
        println!("cargo:rustc-link-arg=-ltorch");
    }
    Ok(())
}
