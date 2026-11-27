fn main() -> Result<(), Box<dyn std::error::Error>> {
    torch_sys_build::build(torch_sys_build::BuildOptions {
        doc_only: cfg!(feature = "doc-only"),
        python_extension: cfg!(feature = "python-extension"),
    })?;
    Ok(())
}
