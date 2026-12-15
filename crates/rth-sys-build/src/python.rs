use crate::version_check;
use anyhow::{Context, Result};
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

const PYTHON_PROBE: &str = r"
import re
import torch
from torch.utils import cpp_extension
print('VERSION_FILE:', torch.version.__file__)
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

// A dependency's CARGO_MANIFEST_DIR points into its checkout or Cargo cache.
// OUT_DIR identifies the consuming workspace for the default target layout.
// PWD can narrow it to a member or locate a project using a shared target.
fn project_dirs<'a>(out: Option<&'a Path>, pwd: Option<&'a Path>) -> Vec<&'a Path> {
    let workspace = out
        .into_iter()
        .flat_map(Path::ancestors)
        .filter(|p| p.file_name().is_some_and(|name| name == "target"))
        .filter_map(Path::parent)
        .find(|p| p.join("Cargo.toml").is_file());
    let mut dirs = Vec::new();
    if let Some(pwd) = pwd.filter(|p| workspace.is_none_or(|root| p.starts_with(root))) {
        for dir in pwd.ancestors() {
            if Some(dir) == workspace {
                break;
            }
            if dir.join("Cargo.toml").is_file() {
                dirs.push(dir);
                if dir.join("Cargo.lock").is_file() {
                    break;
                }
            }
        }
    }
    dirs.extend(workspace);
    dirs
}

fn tracked_path(key: &str) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed={key}");
    env::var_os(key).filter(|s| !s.is_empty()).map(PathBuf::from)
}

fn find_python(projects: &[&Path], active: Option<PathBuf>) -> Option<PathBuf> {
    let executable = if cfg!(windows) { "Scripts/python.exe" } else { "bin/python" };
    projects
        .iter()
        .map(|dir| dir.join(".venv"))
        .chain(active)
        .map(|dir| dir.join(executable))
        .find(|path| path.is_file())
}

pub(super) fn virtualenv_python() -> Option<PathBuf> {
    let python = tracked_path("RTH_PYTHON").or_else(|| {
        let out = env::var_os("OUT_DIR").map(PathBuf::from);
        let pwd = tracked_path("PWD");
        let dirs = project_dirs(out.as_deref(), pwd.as_deref());
        find_python(&dirs, tracked_path("VIRTUAL_ENV"))
    })?;
    println!("cargo:rerun-if-changed={}", python.display());
    Some(python)
}

pub(super) fn probe(python: Option<&Path>, expected_version: &str) -> Result<PythonProbe> {
    let python =
        python.unwrap_or_else(|| Path::new(if cfg!(windows) { "python.exe" } else { "python3" }));
    let output = Command::new(python)
        .args(["-c", PYTHON_PROBE])
        .output()
        .with_context(|| format!("error running {python:?}"))?;
    anyhow::ensure!(
        output.status.success(),
        "{:?} failed to probe LibTorch: {}",
        python,
        String::from_utf8_lossy(&output.stderr).trim()
    );
    let mut probe = PythonProbe::default();
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        match line.split_once(": ") {
            Some(("VERSION_FILE", path)) => println!("cargo:rerun-if-changed={path}"),
            Some(("VERSION", version)) => version_check(version, expected_version)
                .with_context(|| format!("checking PyTorch from {}", python.display()))?,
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn project(dir: &Path) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("Cargo.toml"), "").unwrap();
    }

    fn interpreter(dir: &Path) -> PathBuf {
        let path = dir.join(if cfg!(windows) { "Scripts/python.exe" } else { "bin/python" });
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, "").unwrap();
        path
    }

    #[test]
    fn member_then_workspace_then_active() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let member = root.join("crates/app");
        project(root);
        project(&member);
        let out = root.join("target/triple/release/build/rth-sys/hash/out");
        let cwd = member.join("src");
        let dirs = project_dirs(Some(&out), Some(&cwd));
        assert_eq!(dirs, [member.as_path(), root]);
        let active = root.join("active");
        let fallback = interpreter(&active);
        let resolve = || find_python(&dirs, Some(active.clone())).unwrap();
        assert_eq!(resolve(), fallback);
        let workspace = interpreter(&root.join(".venv"));
        assert_eq!(resolve(), workspace);
        let local = interpreter(&member.join(".venv"));
        assert_eq!(resolve(), local);
    }

    #[test]
    fn external_manifest_ignores_unrelated_launch_directory() {
        let tmp = tempfile::tempdir().unwrap();
        let app = tmp.path().join("app");
        let unrelated = tmp.path().join("other");
        project(&app);
        project(&unrelated);
        interpreter(&unrelated.join(".venv"));
        let out = app.join("target/debug/build/hash/out");
        for pwd in [None, Some(unrelated.as_path())] {
            let dirs = project_dirs(Some(&out), pwd);
            assert_eq!(dirs, [app.as_path()]);
            assert!(find_python(&dirs, None).is_none());
        }
    }

    #[test]
    fn shared_target_uses_invocation_project_and_stops_at_lockfile() {
        let tmp = tempfile::tempdir().unwrap();
        let app = tmp.path().join("app");
        project(tmp.path());
        project(&app);
        fs::write(app.join("Cargo.lock"), "").unwrap();
        let out = tmp.path().join("shared/debug/build/hash/out");
        assert_eq!(project_dirs(Some(&out), Some(&app)), [app.as_path()]);
        assert!(project_dirs(Some(&out), None).is_empty());
    }
}
