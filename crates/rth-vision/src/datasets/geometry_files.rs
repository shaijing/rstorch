use std::ffi::OsStr;
use std::fs;
use std::io::{self, BufRead, Cursor};
use std::path::{Path, PathBuf};

use rth::{Result, RthError, Tensor};

pub(super) fn format_error(message: impl Into<String>) -> RthError {
    RthError::FileFormat(message.into())
}

pub(super) fn file_name(path: &Path) -> Result<&OsStr> {
    path.file_name()
        .ok_or_else(|| format_error(format!("path has no filename: {}", path.display())))
}

pub(super) fn files(dir: &Path, extension: &str) -> Result<Vec<PathBuf>> {
    entries(dir, |p| p.is_file() && p.extension() == Some(OsStr::new(extension)))
}

pub(super) fn directories(dir: &Path) -> Result<Vec<PathBuf>> {
    entries(dir, |p| p.is_dir())
}

fn entries(dir: &Path, filter: impl Fn(&Path) -> bool) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if filter(&path) {
            paths.push(path);
        }
    }
    paths.sort_unstable();
    Ok(paths)
}

pub(super) fn required_file(path: PathBuf) -> Result<PathBuf> {
    if !path.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("missing dataset file {}", path.display()),
        )
        .into());
    }
    Ok(path)
}

pub(super) fn require_samples<T>(samples: Vec<T>, name: &str) -> Result<Vec<T>> {
    if samples.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no samples found for {name}"),
        )
        .into());
    }
    Ok(samples)
}

pub(super) fn check_spatial(tensor: &Tensor, img: &Tensor) -> Result<()> {
    let tensor = tensor.size();
    let img = img.size();
    if tensor.len() < 2 || img.len() < 2 || tensor[tensor.len() - 2..] != img[img.len() - 2..] {
        return Err(format_error("image and annotation dimensions differ"));
    }
    Ok(())
}

pub(super) fn decode_rgb(path: &Path) -> Result<Tensor> {
    crate::io::image::load(path)
}

/// Reads the float channels used by flow and disparity PFM files. File rows
/// are bottom-up and the sign of the scale selects the byte order.
pub(super) fn pfm(path: &Path, channels: usize) -> Result<Tensor> {
    let bytes = fs::read(path)?;
    let mut data = Cursor::new(bytes.as_slice());
    let mut line = String::new();
    let mut line = || -> Result<String> {
        loop {
            line.clear();
            if data.read_line(&mut line)? == 0 {
                return Err(format_error("truncated PFM header"));
            }
            let text = line.trim();
            if !text.is_empty() && !text.starts_with('#') {
                return Ok(text.to_owned());
            }
        }
    };
    let source_channels = match line()?.as_str() {
        "PF" => 3,
        "Pf" => 1,
        _ => return Err(format_error("invalid PFM signature")),
    };
    if channels > source_channels {
        return Err(format_error("PFM contains too few channels"));
    }
    let dimensions = line()?;
    let [w, h]: [usize; 2] = dimensions
        .split_whitespace()
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| format_error("expected PFM width and height"))?;
    let scale: f32 = line()?.parse().map_err(|_| format_error("invalid PFM scale"))?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(format_error("invalid PFM scale"));
    }
    let payload = &bytes[data.position() as usize..];
    let row_bytes =
        w.checked_mul(source_channels * 4).ok_or_else(|| format_error("PFM row overflow"))?;
    if w == 0 || h == 0 || row_bytes.checked_mul(h) != Some(payload.len()) {
        return Err(format_error("PFM dimensions do not match its payload"));
    }
    let decode = if scale < 0.0 { f32::from_le_bytes } else { f32::from_be_bytes };
    let values: Vec<_> = payload
        .chunks_exact(row_bytes)
        .rev()
        .flat_map(|row| {
            row.chunks_exact(source_channels * 4).flat_map(move |pixel| {
                pixel
                    .chunks_exact(4)
                    .take(channels)
                    .map(move |value| decode(value.try_into().unwrap()))
            })
        })
        .collect();
    Tensor::f_from_slice(&values)?
        .f_view([h as i64, w as i64, channels as i64])?
        .f_permute([2, 0, 1])
}
