//! Indexed datasets for images with structured targets.
//!
//! Constructors use local, extracted datasets. Images and file-backed targets
//! are read when a sample is requested.

mod captions;
mod detection;
mod faces;
mod phototour;
mod sbd;
mod segmentation;

pub use captions::*;
pub use detection::*;
pub use faces::*;
pub use phototour::*;
pub use sbd::*;
pub use segmentation::*;

use std::fs;
use std::path::{Component, Path, PathBuf};

use rth::{Result, RthError, Tensor};

use super::data::Dataset;
use crate::io::image;

/// A dataset whose inputs are image paths and whose targets may also be
/// decoded on demand.
pub struct ImageTargets<S, T = S> {
    samples: Vec<(PathBuf, S)>,
    decode_target: fn(&S) -> Result<T>,
}

impl<S, T> ImageTargets<S, T> {
    fn new(samples: Vec<(PathBuf, S)>, decode_target: fn(&S) -> Result<T>) -> Self {
        Self { samples, decode_target }
    }

    pub fn samples(&self) -> &[(PathBuf, S)] {
        &self.samples
    }
}

impl<T: Clone> ImageTargets<T> {
    fn labels(samples: Vec<(PathBuf, T)>) -> Self {
        Self::new(samples, |target| Ok(target.clone()))
    }
}

impl<S, T> Dataset for ImageTargets<S, T> {
    type Sample = (Tensor, T);

    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let (path, source) =
            self.samples.as_slice().get(index).ok_or_else(|| invalid_index(index))?;
        Ok((image::load(path)?, (self.decode_target)(source)?))
    }
}

fn invalid_index(index: usize) -> RthError {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("dataset index {index} is out of bounds"),
    )
    .into()
}

fn invalid(message: impl Into<String>) -> RthError {
    RthError::FileFormat(message.into())
}

fn checked_path(root: &Path, member: impl AsRef<Path>) -> Result<PathBuf> {
    let member = member.as_ref();
    if member.as_os_str().is_empty()
        || !member.components().all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(invalid(format!("invalid annotation path {}", member.display())));
    }
    Ok(root.join(member))
}

fn entries(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = fs::read_dir(dir)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<std::io::Result<Vec<_>>>()?;
    paths.sort_unstable();
    Ok(paths)
}

fn has_extension(path: &Path, expected: &str) -> bool {
    path.extension()
        .and_then(|value| value.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case(expected))
}

fn number<T: std::str::FromStr>(value: &str, description: &str) -> Result<T> {
    value.parse().map_err(|_| invalid(format!("invalid {description}: {value}")))
}

fn fields<'a, const N: usize>(line: &'a str, description: &str) -> Result<[&'a str; N]> {
    line.split_ascii_whitespace()
        .collect::<Vec<_>>()
        .try_into()
        .map_err(|_| invalid(format!("{description} should have {N} fields: {line}")))
}

fn numbers<T: std::str::FromStr, const N: usize>(
    fields: [&str; N],
    description: &str,
) -> Result<[T; N]> {
    let parsed =
        fields.into_iter().map(|value| number(value, description)).collect::<Result<Vec<_>>>()?;
    parsed.try_into().map_err(|_| invalid(format!("expected {N} values for {description}")))
}
