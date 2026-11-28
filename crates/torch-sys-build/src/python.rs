use crate::version_check;
use anyhow::{Context, Result};
use std::{env, path::PathBuf, process::Command};
use tch_gen_declarations::LibTorchOs;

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

fn cxx_standard_from_version(version: &str) -> Option<u16> {
    match version {
        "201703" => Some(17),
        "202002" => Some(20),
        "202302" => Some(23),
        _ => None,
    }
}

#[derive(Default)]
pub(super) struct PythonProbe {
    pub include_dirs: Vec<PathBuf>,
    pub lib_dir: Option<PathBuf>,
    pub cxx11_abi: Option<String>,
    pub cxx_standard: Option<u16>,
}

pub(super) fn probe(
    os: LibTorchOs,
    python_extension: bool,
    use_pytorch: bool,
    expected_version: &str,
) -> Result<PythonProbe> {
    let python = match os {
        LibTorchOs::Windows => "python.exe",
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
    let mut probe = PythonProbe::default();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        match line.split_once(": ") {
            Some(("VERSION", version)) => version_check(version, expected_version)?,
            Some(("ABI", abi @ ("0" | "1"))) => probe.cxx11_abi = Some(abi.to_owned()),
            Some(("CXX_VERSION", version)) => {
                probe.cxx_standard = cxx_standard_from_version(version);
            }
            Some(("INCLUDE", path)) => probe.include_dirs.push(PathBuf::from(path)),
            Some(("LIB", path)) => probe.lib_dir = Some(PathBuf::from(path)),
            _ => {}
        }
    }
    Ok(probe)
}
