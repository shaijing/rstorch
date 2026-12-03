//! Lazily indexed class folders and user-provided sample loaders.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rth::{Result, Tensor};

use super::data::Dataset;
use crate::io::image;

type Loader<T> = Box<dyn Fn(&Path) -> Result<T> + Send + Sync>;
type Transform<T> = Box<dyn Fn(T) -> Result<T> + Send + Sync>;

/// An image file and the zero-based class index assigned to its directory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FolderSample {
    pub path: PathBuf,
    pub target: i64,
}

/// Dataset built from class subdirectories or an explicit sample index.
///
/// The loader runs on every access. Transforms run after loading and receive
/// owned values so they work with the parallel data loader.
pub struct DatasetFolder<T> {
    classes: Vec<String>,
    class_to_idx: BTreeMap<String, i64>,
    samples: Vec<FolderSample>,
    loader: Loader<T>,
    transform: Option<Transform<T>>,
    target_transform: Option<Transform<i64>>,
}

impl<T> DatasetFolder<T> {
    /// Indexes files whose extension matches one of the provided extensions.
    /// Extensions are case-insensitive and may start with a dot.
    pub fn new(
        root: impl AsRef<Path>,
        extensions: &[&str],
        loader: impl Fn(&Path) -> Result<T> + Send + Sync + 'static,
    ) -> Result<Self> {
        if extensions.is_empty() {
            return Err(
                io::Error::new(io::ErrorKind::InvalidInput, "no file extensions supplied").into()
            );
        }
        Self::with_filter(root, loader, |path| has_extension(path, extensions), false)
    }

    /// Indexes files accepted by a predicate. If `allow_empty` is set, class
    /// directories with no accepted files still retain their class index.
    pub fn with_filter(
        root: impl AsRef<Path>,
        loader: impl Fn(&Path) -> Result<T> + Send + Sync + 'static,
        is_valid_file: impl Fn(&Path) -> bool,
        allow_empty: bool,
    ) -> Result<Self> {
        let roots = class_directories(root.as_ref())?;
        let mut classes = Vec::with_capacity(roots.len());
        let mut samples = Vec::new();
        for (name, path) in roots {
            let target = classes.len() as i64;
            let paths = collect_files(&path, &is_valid_file)?;
            if !allow_empty && paths.is_empty() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("class {name:?} contains no matching files in {}", path.display()),
                )
                .into());
            }
            classes.push(name);
            samples.extend(paths.into_iter().map(|path| FolderSample { path, target }));
        }
        Self::from_samples(classes, samples, loader)
    }

    /// Creates a lazy dataset from parsed metadata.
    ///
    /// Class order and sample order are retained. A target of -1 represents
    /// an unlabeled sample, as used by datasets with an unlabeled split.
    pub fn from_samples(
        classes: Vec<String>,
        samples: Vec<FolderSample>,
        loader: impl Fn(&Path) -> Result<T> + Send + Sync + 'static,
    ) -> Result<Self> {
        if classes.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, "no dataset classes found").into());
        }
        let class_to_idx: BTreeMap<_, _> =
            classes.iter().enumerate().map(|(index, name)| (name.clone(), index as i64)).collect();
        if class_to_idx.len() != classes.len() {
            return Err(
                io::Error::new(io::ErrorKind::InvalidData, "duplicate dataset class name").into()
            );
        }
        if samples.iter().any(|sample| sample.target < -1 || sample.target >= classes.len() as i64)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "sample class index is out of range",
            )
            .into());
        }
        Ok(Self {
            classes,
            class_to_idx,
            samples,
            loader: Box::new(loader),
            transform: None,
            target_transform: None,
        })
    }

    pub fn classes(&self) -> &[String] {
        &self.classes
    }

    pub fn class_to_idx(&self) -> &BTreeMap<String, i64> {
        &self.class_to_idx
    }

    pub fn samples(&self) -> &[FolderSample] {
        &self.samples
    }

    pub fn with_transform(
        mut self,
        transform: impl Fn(T) -> Result<T> + Send + Sync + 'static,
    ) -> Self {
        self.transform = Some(Box::new(transform));
        self
    }

    pub fn with_target_transform(
        mut self,
        transform: impl Fn(i64) -> Result<i64> + Send + Sync + 'static,
    ) -> Self {
        self.target_transform = Some(Box::new(transform));
        self
    }
}

impl<T> Dataset for DatasetFolder<T> {
    type Sample = (T, i64);

    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let sample = self.samples.as_slice().get(index).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("dataset index {index} is out of bounds"),
            )
        })?;
        let mut value = (self.loader)(&sample.path)?;
        let mut target = sample.target;
        if let Some(transform) = &self.transform {
            value = transform(value)?;
        }
        if let Some(transform) = &self.target_transform {
            target = transform(target)?;
        }
        Ok((value, target))
    }
}

/// Common extensions supported by the Rust image decoder.
pub const IMAGE_EXTENSIONS: &[&str] =
    &["bmp", "gif", "hdr", "jpeg", "jpg", "png", "ppm", "pgm", "pbm", "pam", "pnm", "tga"];

/// A class-folder dataset whose default decoder returns CHW RGB byte tensors.
pub struct ImageFolder(DatasetFolder<Tensor>);

impl ImageFolder {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        Ok(Self(DatasetFolder::new(root, IMAGE_EXTENSIONS, decode)?))
    }

    pub fn with_filter(
        root: impl AsRef<Path>,
        is_valid_file: impl Fn(&Path) -> bool,
        allow_empty: bool,
    ) -> Result<Self> {
        Ok(Self(DatasetFolder::with_filter(root, decode, is_valid_file, allow_empty)?))
    }

    pub fn from_samples(classes: Vec<String>, samples: Vec<FolderSample>) -> Result<Self> {
        Ok(Self(DatasetFolder::from_samples(classes, samples, decode)?))
    }

    pub fn classes(&self) -> &[String] {
        self.0.classes()
    }

    pub fn class_to_idx(&self) -> &BTreeMap<String, i64> {
        self.0.class_to_idx()
    }

    pub fn samples(&self) -> &[FolderSample] {
        self.0.samples()
    }

    pub fn with_transform(
        self,
        transform: impl Fn(Tensor) -> Result<Tensor> + Send + Sync + 'static,
    ) -> Self {
        Self(self.0.with_transform(transform))
    }

    pub fn with_target_transform(
        self,
        transform: impl Fn(i64) -> Result<i64> + Send + Sync + 'static,
    ) -> Self {
        Self(self.0.with_target_transform(transform))
    }
}

impl Dataset for ImageFolder {
    type Sample = (Tensor, i64);

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        self.0.get(index)
    }
}

fn decode(path: &Path) -> Result<Tensor> {
    image::load(path)
}

pub(super) fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension().and_then(OsStr::to_str).is_some_and(|actual| {
        extensions
            .iter()
            .any(|expected| actual.eq_ignore_ascii_case(expected.trim_start_matches('.')))
    })
}

pub(super) fn class_directories(root: &Path) -> Result<Vec<(String, PathBuf)>> {
    let mut classes = Vec::new();
    for entry in fs::read_dir(root)? {
        let path = entry?.path();
        if fs::metadata(&path)?.is_dir() {
            let name = path
                .file_name()
                .and_then(OsStr::to_str)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("invalid class name: {}", path.display()),
                    )
                })?
                .to_owned();
            classes.push((name, path));
        }
    }
    classes.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(classes)
}

pub(super) fn collect_files(
    root: &Path,
    is_valid_file: &impl Fn(&Path) -> bool,
) -> Result<Vec<PathBuf>> {
    fn walk(
        root: &Path,
        is_valid_file: &impl Fn(&Path) -> bool,
        ancestors: &mut Vec<PathBuf>,
        output: &mut Vec<PathBuf>,
    ) -> Result<()> {
        let canonical = root.canonicalize()?;
        if ancestors.contains(&canonical) {
            return Ok(());
        }
        ancestors.push(canonical);
        let entries: Vec<_> = fs::read_dir(root)?.collect::<io::Result<_>>()?;
        let mut directories = Vec::new();
        let mut files = Vec::new();
        for entry in entries {
            let path = entry.path();
            let meta = fs::metadata(&path)?;
            if meta.is_dir() {
                directories.push(path);
            } else if meta.is_file() && is_valid_file(&path) {
                files.push(path);
            }
        }
        files.sort_unstable();
        output.extend(files);
        directories.sort_unstable();
        for directory in directories {
            walk(&directory, is_valid_file, ancestors, output)?;
        }
        ancestors.pop();
        Ok(())
    }
    let mut output = Vec::new();
    walk(root, is_valid_file, &mut Vec::new(), &mut output)?;
    Ok(output)
}
