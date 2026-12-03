//! The MNIST hand-written digit dataset.
//!
//! The files can be obtained from the following link:
//! <http://yann.lecun.com/exdb/mnist/>
use super::vision::Dataset;
use rth::{Kind, RthError, Tensor};
use std::fs::File;
use std::io::{self, BufReader, Read, Result};
use std::path::Path;

fn read_u32<T: Read>(reader: &mut T) -> Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_be_bytes(bytes))
}

fn check_magic_number<T: Read>(reader: &mut T, expected: u32) -> Result<()> {
    let magic_number = read_u32(reader)?;
    if magic_number != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("incorrect magic number {magic_number} != {expected}"),
        ));
    }
    Ok(())
}

fn read_payload(reader: &mut impl Read, length: usize) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(length as u64).read_to_end(&mut bytes)?;
    if bytes.len() != length {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated MNIST payload"));
    }
    Ok(bytes)
}

fn read_labels(path: &Path) -> Result<Tensor> {
    let read = || -> Result<Tensor> {
        let mut reader = BufReader::new(File::open(path)?);
        check_magic_number(&mut reader, 2049)?;
        let samples = read_u32(&mut reader)?;
        let bytes = read_payload(&mut reader, samples as usize)?;
        Tensor::f_from_slice(&bytes)
            .and_then(|tensor| tensor.f_to_kind(Kind::Int64))
            .map_err(io::Error::other)
    };
    read().map_err(|err| dataset_file_error("read MNIST labels from", path, err))
}

fn read_images(path: &Path) -> Result<Tensor> {
    let read = || -> Result<Tensor> {
        let mut reader = BufReader::new(File::open(path)?);
        check_magic_number(&mut reader, 2051)?;
        let samples = i64::from(read_u32(&mut reader)?);
        let rows = i64::from(read_u32(&mut reader)?);
        let cols = i64::from(read_u32(&mut reader)?);
        let invalid_dimensions =
            || io::Error::new(io::ErrorKind::InvalidData, "invalid MNIST image dimensions");
        let pixels =
            rows.checked_mul(cols).filter(|&pixels| pixels > 0).ok_or_else(invalid_dimensions)?;
        let length = samples
            .checked_mul(pixels)
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(invalid_dimensions)?;
        let bytes = read_payload(&mut reader, length)?;
        Tensor::f_from_slice(&bytes)
            .and_then(|tensor| tensor.f_view([samples, pixels]))
            .and_then(|tensor| tensor.f_to_kind(Kind::Float))
            .and_then(|tensor| tensor.f_div_scalar(255.0))
            .map_err(io::Error::other)
    };
    read().map_err(|err| dataset_file_error("read MNIST images from", path, err))
}

fn dataset_file_error(operation: &str, path: &Path, err: io::Error) -> io::Error {
    io::Error::new(
        err.kind(),
        RthError::from(err).context(format!("{operation} {}", path.display())),
    )
}

pub fn load_dir<T: AsRef<std::path::Path>>(dir: T) -> Result<Dataset> {
    let dir = dir.as_ref();
    let train_images = read_images(&dir.join("train-images-idx3-ubyte"))?;
    let train_labels = read_labels(&dir.join("train-labels-idx1-ubyte"))?;
    let test_images = read_images(&dir.join("t10k-images-idx3-ubyte"))?;
    let test_labels = read_labels(&dir.join("t10k-labels-idx1-ubyte"))?;
    Ok(Dataset { train_images, train_labels, test_images, test_labels, labels: 10 })
}

/// Opens an indexed MNIST split and yields CHW byte images and integer labels.
///
/// Unlike [load_dir], this accepts a torchvision-style root and can fetch
/// missing resources. It can be used directly with the generic data loader.
pub fn load_split(
    root: impl AsRef<std::path::Path>,
    split: super::digits::Split,
    download: bool,
) -> rth::Result<super::digits::DigitDataset> {
    super::digits::DigitDataset::mnist(root, super::digits::MnistVariant::Mnist, split, download)
}
