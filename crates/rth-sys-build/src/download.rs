use crate::env_var_rerun;
use anyhow::{Context, Result};
#[cfg(feature = "ureq")]
use std::io::Write;
use std::path::Path;
use std::{env, path::PathBuf};
use std::{fs, io};
use rth_gen_declarations::{LibTorch, LibTorchBuild, LibTorchTarget};

#[cfg(feature = "ureq")]
fn download<P: AsRef<Path>>(source_url: &str, target_file: P) -> anyhow::Result<()> {
    let f = fs::File::create(&target_file)?;
    let mut writer = io::BufWriter::new(f);
    let response = ureq::get(source_url).call()?;
    let response_code = response.status();
    if response_code != 200 {
        anyhow::bail!("Unexpected response code {} for {}", response_code, source_url)
    }
    let mut reader = response.into_reader();
    std::io::copy(&mut reader, &mut writer)?;
    writer.flush()?;
    Ok(())
}

#[cfg(not(feature = "ureq"))]
fn download<P: AsRef<Path>>(_source_url: &str, _target_file: P) -> anyhow::Result<()> {
    anyhow::bail!("cannot use download without the ureq feature")
}

fn extract<P: AsRef<Path>>(filename: P, outpath: P) -> anyhow::Result<()> {
    let file = fs::File::open(&filename)?;
    let buf = io::BufReader::new(file);
    let mut archive = zip::ZipArchive::new(buf)?;
    for i in 0..archive.len() {
        let mut file = archive.by_index(i)?;
        let outpath = outpath.as_ref().join(file.mangled_name());
        if !file.name().ends_with('/') {
            println!(
                "File {} extracted to \"{}\" ({} bytes)",
                i,
                outpath.as_path().display(),
                file.size()
            );
            if let Some(p) = outpath.parent() {
                if !p.exists() {
                    fs::create_dir_all(p)?;
                }
            }
            let mut outfile = fs::File::create(&outpath)?;
            io::copy(&mut file, &mut outfile)?;
        }
    }

    Ok(())
}

pub(super) fn install_archive(target_os: &str, release: &LibTorch) -> Result<PathBuf> {
    let arch = env::var("CARGO_CFG_TARGET_ARCH")?;
    let version = release.number;
    let target = LibTorchTarget::from_os_arch(target_os, &arch).with_context(|| {
        format!("no prebuilt LibTorch {version} archive for {arch}-{target_os}; set LIBTORCH to a local installation")
    })?;
    let requested = env_var_rerun("TORCH_CUDA_VERSION").ok();
    let build =
        select_libtorch_build(release, target, requested.as_deref()).with_context(|| {
            format!("cannot select a LibTorch {version} archive for {arch}-{target_os}")
        })?;
    let url = release.archive_url(target, build).context("missing LibTorch archive URL")?;

    let cache = PathBuf::from(env::var_os("OUT_DIR").context("OUT_DIR variable not set")?)
        .join("libtorch")
        .join(format!("{version}-{}", build.tag()));
    let libtorch_dir = cache.join("libtorch");
    let complete = cache.join(".complete");
    if !complete.is_file() || !libtorch_dir.is_dir() {
        if cache.exists() {
            fs::remove_dir_all(&cache)?;
        }
        fs::create_dir_all(&cache)?;
        let archive = cache.join("libtorch.zip");
        download(&url, &archive).with_context(|| format!("download {url}"))?;
        extract(&archive, &cache).with_context(|| format!("extract {url}"))?;
        anyhow::ensure!(libtorch_dir.is_dir(), "missing libtorch directory in {url}");
        fs::write(complete, [])?;
    }
    Ok(libtorch_dir)
}

fn select_libtorch_build(
    release: &LibTorch,
    target: LibTorchTarget,
    requested: Option<&str>,
) -> Result<LibTorchBuild> {
    let supported = release.supported_builds(target);
    if supported.is_empty() {
        anyhow::bail!("no release archive is available; set LIBTORCH to a local installation");
    }
    let tag = match requested {
        None => "cpu".to_owned(),
        Some(requested) => {
            let requested = requested.trim().to_ascii_lowercase();
            let cuda = requested.strip_prefix("cu").unwrap_or(&requested);
            let mut parts = cuda.split('.');
            let major = parts.next().unwrap_or_default();
            match parts.next() {
                Some(minor) if minor.len() == 1 => format!("cu{major}{minor}"),
                _ => format!("cu{cuda}"),
            }
        }
    };
    supported.iter().copied().find(|build| build.tag() == tag).with_context(|| {
        let supported = supported.iter().map(|build| build.tag()).collect::<Vec<_>>().join(", ");
        let requested = requested.unwrap_or_default();
        format!("unsupported TORCH_CUDA_VERSION={requested:?}; available builds: {supported} (unset TORCH_CUDA_VERSION to use CPU)")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rth_gen_declarations::LibTorchVersion;

    #[test]
    fn selects_cuda_aliases_and_defaults_to_cpu() -> Result<()> {
        let version = LibTorchVersion::V2_13_0.release();
        let target = LibTorchTarget::LinuxX86_64;
        for request in ["13.0", "130", " cu130 ", "CU13.0.1"] {
            assert_eq!(
                select_libtorch_build(version, target, Some(request))?,
                LibTorchBuild::Cuda130
            );
        }
        assert_eq!(select_libtorch_build(version, target, None)?, LibTorchBuild::Cpu);
        assert!(select_libtorch_build(version, target, Some("1.30")).is_err());
        Ok(())
    }

    #[test]
    fn rejects_cuda_builds_unavailable_for_release_or_target() {
        let linux = LibTorchTarget::LinuxX86_64;
        assert!(
            select_libtorch_build(LibTorchVersion::V2_11_0.release(), linux, Some("cu128")).is_ok()
        );
        let version = LibTorchVersion::V2_13_0.release();
        let error = select_libtorch_build(version, linux, Some("cu128")).unwrap_err().to_string();
        assert!(error.contains("cu132"));
        assert!(select_libtorch_build(version, LibTorchTarget::MacosArm64, Some("cu130")).is_err());
    }
}
