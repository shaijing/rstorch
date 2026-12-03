use rth::aot_inductor::AotiModel;
use rth::{Device, Kind, Tensor};

#[test]
fn aoti_load_reports_model_and_package_path() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("missing.pt2");
    // SAFETY: the package does not exist, so no native model code can be executed.
    let error = unsafe { AotiModel::load_named(&path, "encoder") }.unwrap_err();
    let message = error.to_string();
    assert!(message.contains("missing.pt2"), "{message}");
    assert!(message.contains("encoder"), "{message}");
    Ok(())
}

#[test]
#[ignore = "requires Python with matching PyTorch and an AOTInductor C++ compiler"]
fn aoti_loads_and_runs_a_pytorch_package() -> anyhow::Result<()> {
    use std::process::Command;

    let directory = tempfile::tempdir()?;
    let path = directory.path().join("model.pt2");
    let named = directory.path().join("named.pt2");
    let python = std::env::var_os("RTH_AOTI_PYTHON").unwrap_or_else(|| "python3".into());
    let output = Command::new(python)
        .args([
            "-c",
            r#"
import sys
import torch
from torch._inductor.package import package_aoti

class Model(torch.nn.Module):
    def forward(self, x, y):
        return x * 2 + y, x - y

args = (torch.ones(2, 3), torch.ones(2, 3))
exported = torch.export.export(Model(), args)
torch._inductor.aoti_compile_and_package(exported, package_path=sys.argv[1])
files = torch._inductor.aot_compile(
    exported.module(), args, options={"aot_inductor.package": True}
)
package_aoti(sys.argv[2], {"encoder": files})
"#,
        ])
        .arg(&path)
        .arg(&named)
        .output()?;
    anyhow::ensure!(
        output.status.success(),
        "AOT export failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    // SAFETY: both packages were compiled above by the matching PyTorch installation.
    let mut models =
        unsafe { [AotiModel::load(&path)?, AotiModel::load_named(&named, "encoder")?] };
    for model in &mut models {
        for scale in [1.0, 4.0] {
            let x = Tensor::full([2, 3], scale, (Kind::Float, Device::Cpu));
            let y = Tensor::ones([2, 3], (Kind::Float, Device::Cpu));
            // SAFETY: both inputs match the exported order, shape, strides, dtype, and device.
            let result = unsafe { model.run(&[&x, &y])? };
            assert_eq!(result.len(), 2);
            assert!(result[0].equal(&(&x * 2.0 + &y)));
            assert!(result[1].equal(&(&x - &y)));
        }
    }
    Ok(())
}
