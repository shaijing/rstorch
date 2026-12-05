//! Download, checksum, and extraction helpers for dataset archives.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{self, BufReader, Read};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use bzip2::read::BzDecoder;
use flate2::read::MultiGzDecoder;
use rth::Result;
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;
use xz2::read::XzDecoder;

#[derive(Clone, Copy, Debug)]
pub enum Checksum<'a> {
    Md5(&'a str),
    Sha256(&'a str),
}

/// Computes and compares a file's digest against the expected hexadecimal value.
pub fn check_integrity(path: impl AsRef<Path>, checksum: Checksum<'_>) -> Result<bool> {
    let path = path.as_ref();
    let mut reader = match File::open(path) {
        Ok(file) => BufReader::new(file),
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err.into()),
    };
    let mut buffer = [0u8; 32 * 1024];
    let (actual, expected) = match checksum {
        Checksum::Md5(expected) => {
            let mut context = md5::Context::new();
            loop {
                let count = reader.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                context.consume(&buffer[..count]);
            }
            (format!("{:x}", context.finalize()), expected)
        }
        Checksum::Sha256(expected) => {
            let mut context = Sha256::new();
            loop {
                let count = reader.read(&mut buffer)?;
                if count == 0 {
                    break;
                }
                context.update(&buffer[..count]);
            }
            (digest_hex(&context.finalize()), expected)
        }
    };
    Ok(actual.eq_ignore_ascii_case(expected))
}

pub(crate) fn digest_hex(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        write!(hex, "{byte:02x}").expect("writing to a string cannot fail");
    }
    hex
}

/// Downloads a resource to an explicit file path, checking it before publication.
///
/// A preexisting file with a matching checksum is reused.
pub fn download_url(
    url: &str,
    path: impl AsRef<Path>,
    checksum: Option<Checksum<'_>>,
) -> Result<()> {
    let path = path.as_ref();
    if !url.starts_with("https://") && !url.starts_with("http://") {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected an HTTP(S) URL").into());
    }
    if let Some(checksum) = checksum {
        if check_integrity(path, checksum)? {
            return Ok(());
        }
    }
    let dir = parent_dir(path);
    fs::create_dir_all(dir)?;
    let mut temp = NamedTempFile::new_in(dir)?;
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(60)))
        .build();
    let response = ureq::Agent::new_with_config(config)
        .get(url)
        .header("Accept-Encoding", "identity")
        .call()
        .map_err(io::Error::other)?;
    io::copy(&mut response.into_body().into_reader(), temp.as_file_mut())?;
    if let Some(checksum) = checksum {
        if !check_integrity(temp.path(), checksum)? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("checksum mismatch for {}", path.display()),
            )
            .into());
        }
    }
    publish(temp, path)
}

/// Opens a plain file or a gzip, bzip2, or xz compressed stream.
pub(crate) fn open_data(path: &Path) -> Result<Box<dyn Read>> {
    let reader = BufReader::new(File::open(path)?);
    Ok(match path.extension().and_then(|ext| ext.to_str()) {
        Some("gz" | "tgz") => Box::new(MultiGzDecoder::new(reader)),
        Some("bz2" | "tbz" | "tbz2") => Box::new(BzDecoder::new(reader)),
        Some("xz" | "txz") => Box::new(XzDecoder::new(reader)),
        _ => Box::new(reader),
    })
}

/// Extracts ZIP or TAR archives, or decompresses single gzip, bzip2, and xz files.
/// Archive outputs are regular files and directories only.
pub fn extract_archive(path: impl AsRef<Path>, directory: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let directory = directory.as_ref();
    let name = path.file_name().and_then(|name| name.to_str()).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, "archive filename is missing or invalid")
    })?;
    fs::create_dir_all(directory)?;
    if name.ends_with(".zip") {
        let mut archive = zip::ZipArchive::new(File::open(path)?)?;
        for index in 0..archive.len() {
            let mut file = archive.by_index(index)?;
            if file.unix_mode().is_some_and(|mode| {
                let kind = mode & 0o170000;
                kind != 0 && kind != 0o040000 && kind != 0o100000
            }) {
                return Err(invalid_archive("ZIP entry is not a file or directory"));
            }
            let entry = file
                .enclosed_name()
                .ok_or_else(|| invalid_archive("invalid ZIP entry path"))?
                .to_owned();
            let target = output_path(directory, &entry)?;
            if file.is_dir() {
                fs::create_dir_all(target)?;
            } else {
                write_output(&mut file, &target)?;
            }
        }
    } else if [".tar", ".tar.gz", ".tar.bz2", ".tar.xz", ".tgz", ".tbz", ".tbz2", ".txz"]
        .iter()
        .any(|suffix| name.ends_with(suffix))
    {
        extract_tar(open_data(path)?, directory)?;
    } else if let Some(name) =
        [".gz", ".bz2", ".xz"].iter().find_map(|suffix| name.strip_suffix(suffix))
    {
        write_output(&mut open_data(path)?, &output_path(directory, Path::new(name))?)?;
    } else {
        return Err(invalid_archive("unsupported archive extension"));
    }
    Ok(())
}

pub(super) fn extract_tar(reader: impl Read, directory: &Path) -> Result<()> {
    let mut archive = tar::Archive::new(reader);
    for entry in archive.entries()? {
        let mut entry = entry?;
        let target = output_path(directory, &entry.path()?)?;
        let kind = entry.header().entry_type();
        if kind.is_dir() {
            fs::create_dir_all(target)?;
        } else if kind.is_file() {
            write_output(&mut entry, &target)?;
        } else {
            return Err(invalid_archive("TAR entry is not a file or directory"));
        }
    }
    Ok(())
}

/// Downloads, verifies and extracts an archive.
pub fn download_and_extract_archive(
    url: &str,
    archive: impl AsRef<Path>,
    directory: impl AsRef<Path>,
    checksum: Option<Checksum<'_>>,
) -> Result<()> {
    download_url(url, &archive, checksum)?;
    extract_archive(archive, directory)
}

fn parent_dir(path: &Path) -> &Path {
    path.parent().filter(|parent| !parent.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

fn output_path(root: &Path, relative: &Path) -> Result<PathBuf> {
    let mut target = root.to_path_buf();
    for component in relative.components() {
        let Component::Normal(name) = component else {
            if component == Component::CurDir {
                continue;
            }
            return Err(invalid_archive("archive output path is not relative to its directory"));
        };
        target.push(name);
        match target.symlink_metadata() {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                return Err(invalid_archive("archive output path contains a symbolic link"));
            }
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::NotFound => {}
            Err(err) => return Err(err.into()),
        }
    }
    Ok(target)
}

fn invalid_archive(message: &str) -> rth::RthError {
    io::Error::new(io::ErrorKind::InvalidData, message).into()
}

pub(super) fn write_output(source: &mut impl Read, path: &Path) -> Result<()> {
    let dir = parent_dir(path);
    fs::create_dir_all(dir)?;
    let mut temp = NamedTempFile::new_in(dir)?;
    io::copy(source, temp.as_file_mut())?;
    publish(temp, path)
}

fn publish(temp: NamedTempFile, path: &Path) -> Result<()> {
    temp.as_file().sync_all()?;
    temp.persist(path).map_err(|err| err.error)?;
    Ok(())
}
