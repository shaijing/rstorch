#![cfg(all(unix, feature = "codegen"))]

use std::path::PathBuf;
use std::process::Command;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn generated_shims_release_partial_returns_on_exception() {
    let out = Scratch(
        std::env::temp_dir().join(format!("rth-gen-failing-returns-{}", std::process::id())),
    );
    std::fs::create_dir(&out.0).unwrap();
    rth_gen::generate(
        r#"
- name: atomic
  operator_name: atomic
  overload_name: ""
  deprecated: false
  method_of: [namespace]
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  returns:
  - {dynamic_type: "at::Tensor"}
  - {dynamic_type: "at::TensorList"}
  - {dynamic_type: "c10::SymInt"}
- name: lists
  operator_name: lists
  overload_name: ""
  deprecated: false
  method_of: [namespace]
  arguments:
  - {name: self, dynamic_type: "at::Tensor"}
  returns:
  - {dynamic_type: "at::TensorList"}
"#,
        &out.0,
    )
    .unwrap();

    let sources = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    std::fs::write(out.0.join("torch_api.h"), include_str!("fixtures/failing_returns.h")).unwrap();
    let exe = out.0.join("failing_returns");
    let result = Command::new(std::env::var_os("CXX").unwrap_or_else(|| "c++".into()))
        .args(["-std=c++17", "-I"])
        .arg(&out.0)
        .arg("-I")
        .arg(sources.join("../rth-sys/cpp/torch"))
        .arg(out.0.join("torch_api_generated/a_b.cpp"))
        .arg(out.0.join("torch_api_generated/l.cpp"))
        .arg(sources.join("tests/fixtures/failing_returns.cpp"))
        .arg("-o")
        .arg(&exe)
        .output()
        .unwrap();
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    assert!(Command::new(exe).status().unwrap().success());
}
