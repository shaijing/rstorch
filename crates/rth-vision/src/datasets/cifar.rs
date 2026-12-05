//! The CIFAR-10 and CIFAR-100 datasets.
//!
//! The files can be downloaded from the following page:
//! <https://www.cs.toronto.edu/~kriz/cifar.html>
//! Supports the official binary and Python archives.
use rth::{IndexOp, Kind, Tensor, kind};
use std::fs::File;
use std::io::{self, BufReader, Read, Result};
use std::path::{Path, PathBuf};

use super::{cifar_pickle, vision::Dataset};

const W: i64 = 32;
const H: i64 = 32;
const C: i64 = 3;
const BYTES_PER_IMAGE: i64 = W * H * C + 1;
const SAMPLES_PER_FILE: i64 = 10000;

fn read_file_(filename: &std::path::Path) -> Result<(Tensor, Tensor)> {
    let mut buf_reader = BufReader::new(File::open(filename)?);
    let mut data = vec![0u8; (SAMPLES_PER_FILE * BYTES_PER_IMAGE) as usize];
    buf_reader.read_exact(&mut data)?;
    let content = Tensor::from_slice(&data);
    let images = Tensor::zeros([SAMPLES_PER_FILE, C, H, W], kind::FLOAT_CPU);
    let labels = Tensor::zeros([SAMPLES_PER_FILE], kind::INT64_CPU);
    for index in 0..SAMPLES_PER_FILE {
        let content_offset = BYTES_PER_IMAGE * index;
        labels.i(index).copy_(&content.i(content_offset));
        images.i(index).copy_(
            &content
                .narrow(0, 1 + content_offset, BYTES_PER_IMAGE - 1)
                .view((C, H, W))
                .to_kind(Kind::Float),
        );
    }
    Ok((images.to_kind(Kind::Float) / 255.0, labels))
}

fn read_file(filename: &std::path::Path) -> Result<(Tensor, Tensor)> {
    read_file_(filename)
        .map_err(|err| std::io::Error::new(err.kind(), format!("{filename:?} {err}")))
}

/// Loads extracted CIFAR-10 batches, preferring the binary files if both formats exist.
pub fn load_dir<T: AsRef<std::path::Path>>(dir: T) -> Result<Dataset> {
    let dir = dir.as_ref();
    let binary = dir.join("cifar-10-batches-bin");
    let dir = if binary.is_dir() {
        binary.as_path()
    } else if !dir.join("test_batch.bin").is_file()
        && (dir.join("cifar-10-batches-py").is_dir() || dir.join("test_batch").is_file())
    {
        return load_python_dir(dir);
    } else {
        dir
    };
    let (test_images, test_labels) = read_file(&dir.join("test_batch.bin"))?;
    let train_images_and_labels = [
        "data_batch_1.bin",
        "data_batch_2.bin",
        "data_batch_3.bin",
        "data_batch_4.bin",
        "data_batch_5.bin",
    ]
    .iter()
    .map(|x| read_file(&dir.join(x)))
    .collect::<Result<Vec<_>>>()?;
    let (train_images, train_labels): (Vec<_>, Vec<_>) =
        train_images_and_labels.into_iter().unzip();
    Ok(Dataset {
        train_images: Tensor::cat(&train_images, 0),
        train_labels: Tensor::cat(&train_labels, 0),
        test_images,
        test_labels,
        labels: 10,
    })
}

/// Loads the official Python batches as normalized CIFAR-10 tensors.
pub fn load_python_dir(root: impl AsRef<Path>) -> Result<Dataset> {
    let root = root.as_ref();
    let extracted = root.join("cifar-10-batches-py");
    let root = if extracted.is_dir() { extracted.as_path() } else { root };
    let read = |name: &str| {
        let (pixels, labels) = cifar_pickle::batch(&root.join(name), "labels", 10)?;
        let images = Tensor::f_from_slice(&pixels)
            .and_then(|tensor| tensor.f_view([labels.len() as i64, C, H, W]))
            .and_then(|tensor| tensor.f_to_kind(Kind::Float))
            .and_then(|tensor| tensor.f_div_scalar(255.0))
            .map_err(io::Error::other)?;
        let labels = Tensor::f_from_slice(&labels)
            .and_then(|tensor| tensor.f_to_kind(Kind::Int64))
            .map_err(io::Error::other)?;
        Ok::<_, io::Error>((images, labels))
    };
    let (test_images, test_labels) = read("test_batch")?;
    let (train_images, train_labels): (Vec<_>, Vec<_>) = (1..=5)
        .map(|index| read(&format!("data_batch_{index}")))
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .unzip();
    Ok(Dataset {
        train_images: Tensor::f_cat(&train_images, 0).map_err(io::Error::other)?,
        train_labels: Tensor::f_cat(&train_labels, 0).map_err(io::Error::other)?,
        test_images,
        test_labels,
        labels: 10,
    })
}

/// Which of the two original labels a CIFAR-100 sample returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cifar100Target {
    Fine,
    Coarse,
}

enum Cifar100Storage {
    Binary(PathBuf),
    Python { pixels: Vec<u8>, labels: Vec<u8> },
}

/// Reads the official binary or Python CIFAR-100 archive.
///
/// Pixels are returned as CHW bytes. The existing CIFAR-10 loader continues
/// to return its eagerly stacked float tensors.
pub struct Cifar100 {
    storage: Cifar100Storage,
    classes: Vec<String>,
    len: usize,
    target: Cifar100Target,
}

impl Cifar100 {
    const IMAGE_SIZE: usize = (C * H * W) as usize;
    const RECORD_SIZE: usize = Self::IMAGE_SIZE + 2;

    /// The directory can be the extracted archive itself or its parent.
    pub fn open(
        root: impl AsRef<std::path::Path>,
        split: super::classification::TrainTest,
        target: Cifar100Target,
    ) -> rth::Result<Self> {
        use super::classification::TrainTest;
        use std::fs;
        use std::io::{Error, ErrorKind};
        let root = root.as_ref();
        let extracted = root.join("cifar-100-binary");
        let filename = match split {
            TrainTest::Train => "train.bin",
            TrainTest::Test => "test.bin",
        };
        let root = if extracted.is_dir() {
            extracted.as_path()
        } else if !root.join(filename).is_file()
            && (root.join("cifar-100-python").is_dir() || root.join("meta").is_file())
        {
            return Self::open_python(root, split, target);
        } else {
            root
        };
        let file = root.join(filename);
        let bytes = fs::metadata(&file)?.len();
        let size = Self::RECORD_SIZE as u64;
        if bytes % size != 0 {
            return Err(Error::new(ErrorKind::InvalidData, "invalid CIFAR-100 record count").into());
        }
        let len = usize::try_from(bytes / size)
            .map_err(|_| Error::new(ErrorKind::InvalidData, "CIFAR-100 record count overflow"))?;
        let (classes_file, class_count) = match target {
            Cifar100Target::Fine => ("fine_label_names.txt", 100),
            Cifar100Target::Coarse => ("coarse_label_names.txt", 20),
        };
        let classes: Vec<_> = fs::read_to_string(root.join(classes_file))?
            .lines()
            .map(str::trim)
            .map(str::to_owned)
            .collect();
        if classes.len() != class_count || classes.iter().any(String::is_empty) {
            return Err(Error::new(ErrorKind::InvalidData, "invalid CIFAR-100 class names").into());
        }
        Ok(Self { storage: Cifar100Storage::Binary(file), classes, len, target })
    }

    /// Opens the official Python archive directory or its parent.
    pub fn open_python(
        root: impl AsRef<Path>,
        split: super::classification::TrainTest,
        target: Cifar100Target,
    ) -> rth::Result<Self> {
        use super::classification::TrainTest;
        let root = root.as_ref();
        let extracted = root.join("cifar-100-python");
        let root = if extracted.is_dir() { extracted.as_path() } else { root };
        let (key, names, count) = match target {
            Cifar100Target::Fine => ("fine_labels", "fine_label_names", 100),
            Cifar100Target::Coarse => ("coarse_labels", "coarse_label_names", 20),
        };
        let classes = cifar_pickle::classes(&root.join("meta"), names, count)?;
        let name = match split {
            TrainTest::Train => "train",
            TrainTest::Test => "test",
        };
        let (pixels, labels) = cifar_pickle::batch(&root.join(name), key, count)?;
        Ok(Self {
            len: labels.len(),
            storage: Cifar100Storage::Python { pixels, labels },
            classes,
            target,
        })
    }

    pub fn classes(&self) -> &[String] {
        &self.classes
    }
}

impl super::data::Dataset for Cifar100 {
    type Sample = (Tensor, i64);

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> rth::Result<Self::Sample> {
        use std::io::{Error, ErrorKind, Seek, SeekFrom};
        if index >= self.len {
            return Err(Error::new(ErrorKind::InvalidInput, "CIFAR-100 index out of bounds").into());
        }
        let path = match &self.storage {
            Cifar100Storage::Binary(path) => path,
            Cifar100Storage::Python { pixels, labels } => {
                let start = index * Self::IMAGE_SIZE;
                let image = Tensor::f_from_slice(&pixels[start..start + Self::IMAGE_SIZE])?;
                return Ok((image.f_reshape([C, H, W])?, i64::from(labels[index])));
            }
        };
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(index as u64 * Self::RECORD_SIZE as u64))?;
        let mut record = [0; Self::RECORD_SIZE];
        file.read_exact(&mut record)?;
        let target = match self.target {
            Cifar100Target::Fine => record[1],
            Cifar100Target::Coarse => record[0],
        };
        if target as usize >= self.classes.len() {
            return Err(Error::new(ErrorKind::InvalidData, "invalid CIFAR-100 target").into());
        }
        Ok((Tensor::f_from_slice(&record[2..])?.f_reshape([C, H, W])?, i64::from(target)))
    }
}
