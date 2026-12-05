//! Indexed digit and character datasets backed by the original dataset files.

use std::fs;
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use rth::{Result, Tensor};

use super::data::{Dataset, TensorDataset};
use super::resources::{
    Checksum, download_and_extract_archive, download_url, extract_archive, open_data,
};

mod svhn;
pub use svhn::SvhnSplit;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Test,
}

impl Split {
    fn choose<T>(self, train: T, test: T) -> T {
        match self {
            Self::Train => train,
            Self::Test => test,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MnistVariant {
    Mnist,
    Fashion,
    Kuzushiji,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EmnistSubset {
    ByClass,
    ByMerge,
    Balanced,
    Letters,
    Digits,
    Mnist,
}

impl EmnistSubset {
    fn name(self) -> &'static str {
        match self {
            Self::ByClass => "byclass",
            Self::ByMerge => "bymerge",
            Self::Balanced => "balanced",
            Self::Letters => "letters",
            Self::Digits => "digits",
            Self::Mnist => "mnist",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QmnistSubset {
    Train,
    Test,
    Test10k,
    Test50k,
    Nist,
}

/// Exposes CHW byte images with int64 labels. QMNIST may expose a label row.
pub struct DigitDataset(TensorDataset);

impl Dataset for DigitDataset {
    type Sample = (Tensor, Tensor);

    fn len(&self) -> usize {
        self.0.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        self.0.get(index)
    }
}

impl DigitDataset {
    /// Reads MNIST, FashionMNIST or KMNIST from a torchvision-style root or a raw directory.
    pub fn mnist(
        root: impl AsRef<Path>,
        variant: MnistVariant,
        split: Split,
        download: bool,
    ) -> Result<Self> {
        let root = root.as_ref();
        let (directory, mirrors, checksums): (&str, &[&str], [&str; 4]) = match variant {
            MnistVariant::Mnist => (
                "MNIST",
                &[
                    "https://ossci-datasets.s3.amazonaws.com/mnist/",
                    "https://storage.googleapis.com/cvdf-datasets/mnist/",
                ],
                [
                    "f68b3c2dcbeaaa9fbdd348bbdeb94873",
                    "d53e105ee54ea40749a09fcbcd1e9432",
                    "9fb629c4189551a2d022fa330f9573f3",
                    "ec29112dd5afa0611ce80d1b7f02629c",
                ],
            ),
            MnistVariant::Fashion => (
                "FashionMNIST",
                &[
                    "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/",
                    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
                ],
                [
                    "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
                    "25c81989df183df01b3e8a0aad5dffbe",
                    "bef4ecab320f06d8554ea6380940ec79",
                    "bb300cfdad3c16e7a12a480ee83cd310",
                ],
            ),
            MnistVariant::Kuzushiji => (
                "KMNIST",
                &[
                    "https://codh.rois.ac.jp/kmnist/dataset/kmnist/",
                    "http://codh.rois.ac.jp/kmnist/dataset/kmnist/",
                ],
                [
                    "bdb82020997e1d708af4cf47b453dcf7",
                    "e144d726b3acfaa3e44228e80efcd344",
                    "5c965bf0a639b31b8f53240b1b52f4d7",
                    "7320c461ea6c1c855c0b718fb2a4b134",
                ],
            ),
        };
        let prefix = split.choose("train", "t10k");
        let checksums = if split == Split::Train { &checksums[..2] } else { &checksums[2..] };
        let raw = root.join(directory).join("raw");
        let images = format!("{prefix}-images-idx3-ubyte");
        let labels = format!("{prefix}-labels-idx1-ubyte");
        for (name, checksum) in [(&images, checksums[0]), (&labels, checksums[1])] {
            if !download || locate_idx(&[&raw, root], name).is_some() {
                continue;
            }
            let archive = format!("{name}.gz");
            let mut last_error = None;
            for mirror in mirrors {
                match download_url(
                    &format!("{mirror}{archive}"),
                    raw.join(&archive),
                    Some(Checksum::Md5(checksum)),
                ) {
                    Ok(()) => {
                        last_error = None;
                        break;
                    }
                    Err(error) => last_error = Some(error),
                }
            }
            if let Some(error) = last_error {
                return Err(error);
            }
        }
        Self::idx_pair(&[&raw, root], &images, &labels)
    }

    /// Loads one of the six EMNIST subsets, retaining the published label numbering.
    pub fn emnist(
        root: impl AsRef<Path>,
        subset: EmnistSubset,
        split: Split,
        download: bool,
    ) -> Result<Self> {
        let root = root.as_ref();
        let raw = root.join("EMNIST").join("raw");
        let nested = raw.join("gzip");
        let root_nested = root.join("gzip");
        let locations = [root, raw.as_path(), nested.as_path(), root_nested.as_path()];
        let prefix = format!("emnist-{}-{}", subset.name(), split.choose("train", "test"));
        let images = format!("{prefix}-images-idx3-ubyte");
        let labels = format!("{prefix}-labels-idx1-ubyte");
        if download
            && (locate_idx(&locations, &images).is_none()
                || locate_idx(&locations, &labels).is_none())
        {
            download_and_extract_archive(
                "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip",
                raw.join("gzip.zip"),
                &raw,
                Some(Checksum::Md5("58c8d27c78d21e728a6bc7b3cc06412e")),
            )?;
        }
        Self::idx_pair(&locations, &images, &labels)
    }

    /// Loads QMNIST, returning class labels in compatibility mode and full label rows otherwise.
    pub fn qmnist(
        root: impl AsRef<Path>,
        subset: QmnistSubset,
        compatibility: bool,
        download: bool,
    ) -> Result<Self> {
        let root = root.as_ref();
        let raw = root.join("QMNIST").join("raw");
        let (prefix, extension, checksums) = match subset {
            QmnistSubset::Train => (
                "qmnist-train",
                "gz",
                ["ed72d4157d28c017586c42bc6afe6370", "0058f8dd561b90ffdd0f734c6a30e5e4"],
            ),
            QmnistSubset::Test | QmnistSubset::Test10k | QmnistSubset::Test50k => (
                "qmnist-test",
                "gz",
                ["1394631089c404de565df7b7aeaf9412", "5b5b05890a5e13444e108efe57b788aa"],
            ),
            QmnistSubset::Nist => (
                "xnist",
                "xz",
                ["7f124b3b8ab81486c9d8c2749c17f834", "5ed0e788978e45d4a8bd4b7caec3d79d"],
            ),
        };
        let images = format!("{prefix}-images-idx3-ubyte");
        let labels = format!("{prefix}-labels-idx2-int");
        for (name, checksum) in [(&images, checksums[0]), (&labels, checksums[1])] {
            if download && locate_idx(&[&raw, root], name).is_none() {
                let archive = format!("{name}.{extension}");
                download_url(
                    &format!(
                        "https://raw.githubusercontent.com/facebookresearch/qmnist/master/{archive}"
                    ),
                    raw.join(&archive),
                    Some(Checksum::Md5(checksum)),
                )?;
            }
        }
        let images = read_idx_images(&require_idx(&[&raw, root], &images)?)?;
        let mut targets = read_qmnist_labels(&require_idx(&[&raw, root], &labels)?)?;
        if images.size()[0] != targets.size()[0] {
            return Err(invalid("QMNIST image and target counts differ"));
        }
        let (start, len) = match subset {
            QmnistSubset::Test10k => (0, images.size()[0].min(10_000)),
            QmnistSubset::Test50k => {
                let start = images.size()[0].min(10_000);
                (start, images.size()[0] - start)
            }
            _ => (0, images.size()[0]),
        };
        if compatibility {
            targets = targets.f_select(1, 0)?;
        }
        Self::tensors(images.f_narrow(0, start, len)?, targets.f_narrow(0, start, len)?)
    }

    pub fn usps(root: impl AsRef<Path>, split: Split, download: bool) -> Result<Self> {
        let (name, checksum) = split.choose(
            ("usps.bz2", "ec16c51db3855ca6c91edd34d0e9b197"),
            ("usps.t.bz2", "8ea070ee2aca1ac39742fdd1ef5ed118"),
        );
        let path = root.as_ref().join(name);
        if download {
            download_url(
                &format!(
                    "https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/multiclass/{name}"
                ),
                &path,
                Some(Checksum::Md5(checksum)),
            )?;
        }
        let mut images = Vec::new();
        let mut labels = Vec::new();
        for line in BufReader::new(open_data(&path)?).lines() {
            let line = line?;
            let mut tokens = line.split_whitespace();
            let label: i64 = tokens
                .next()
                .ok_or_else(|| invalid("empty USPS row"))?
                .parse()
                .map_err(|_| invalid("invalid USPS class label"))?;
            if !(1..=10).contains(&label) {
                return Err(invalid("USPS labels must be in 1..=10"));
            }
            let mut pixels = [127u8; 256];
            let mut seen = [false; 256];
            for token in tokens {
                let (index, value) =
                    token.split_once(':').ok_or_else(|| invalid("invalid USPS pixel"))?;
                let index = index
                    .parse::<usize>()
                    .ok()
                    .and_then(|n| n.checked_sub(1))
                    .filter(|&n| n < pixels.len())
                    .ok_or_else(|| invalid("invalid USPS pixel index"))?;
                let value = parse_pixel(value, -1., 1.)?;
                if std::mem::replace(&mut seen[index], true) {
                    return Err(invalid("duplicate USPS pixel"));
                }
                pixels[index] = ((value + 1.) * 127.5) as u8;
            }
            labels.push(label - 1);
            images.extend(pixels);
        }
        Self::grayscale(images, labels, 16)
    }

    pub fn semeion(root: impl AsRef<Path>, download: bool) -> Result<Self> {
        let path = root.as_ref().join("semeion.data");
        if download {
            download_url(
                "https://archive.ics.uci.edu/ml/machine-learning-databases/semeion/semeion.data",
                &path,
                Some(Checksum::Md5("cb545d371d2ce14ec121470795a77432")),
            )?;
        }
        let mut images = Vec::new();
        let mut labels = Vec::new();
        for line in BufReader::new(open_data(&path)?).lines() {
            let line = line?;
            let tokens: Vec<_> = line.split_whitespace().collect();
            if tokens.len() != 266 {
                return Err(invalid("SEMEION rows require 256 pixels and 10 target flags"));
            }
            for pixel in &tokens[..256] {
                images.push((parse_pixel(pixel, 0., 1.)? * 255.) as u8);
            }
            let mut label = None;
            for (i, token) in tokens[256..].iter().enumerate() {
                match parse_pixel(token, 0., 1.)? {
                    0. => {}
                    1. if label.is_none() => label = Some(i as i64),
                    _ => return Err(invalid("invalid SEMEION one-hot label")),
                }
            }
            labels.push(label.ok_or_else(|| invalid("missing SEMEION class"))?);
        }
        Self::grayscale(images, labels, 16)
    }

    fn idx_pair(dirs: &[&Path], images: &str, labels: &str) -> Result<Self> {
        Self::tensors(
            read_idx_images(&require_idx(dirs, images)?)?,
            read_idx_labels(&require_idx(dirs, labels)?)?,
        )
    }

    fn grayscale(images: Vec<u8>, labels: Vec<i64>, size: i64) -> Result<Self> {
        let len = labels.len() as i64;
        Self::tensors(
            Tensor::f_from_slice(&images)?.f_view([len, 1, size, size])?,
            Tensor::f_from_slice(&labels)?,
        )
    }

    fn tensors(images: Tensor, targets: Tensor) -> Result<Self> {
        Ok(Self(TensorDataset::new(images, targets)?))
    }
}

fn parse_pixel(value: &str, minimum: f64, maximum: f64) -> Result<f64> {
    value
        .parse::<f64>()
        .ok()
        .filter(|v| (minimum..=maximum).contains(v))
        .ok_or_else(|| invalid("pixel lies outside the expected range"))
}

fn locate_idx(dirs: &[&Path], name: &str) -> Option<PathBuf> {
    dirs.iter().find_map(|directory| {
        ["", ".gz", ".xz", ".bz2"]
            .iter()
            .map(|extension| directory.join(format!("{name}{extension}")))
            .find(|path| path.is_file())
    })
}

fn require_idx(dirs: &[&Path], name: &str) -> Result<PathBuf> {
    locate_idx(dirs, name).ok_or_else(|| {
        io::Error::new(io::ErrorKind::NotFound, format!("missing IDX file {name}")).into()
    })
}

fn invalid(message: &str) -> rth::RthError {
    io::Error::new(io::ErrorKind::InvalidData, message).into()
}

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_be_bytes(bytes))
}

fn read_idx(
    path: &Path,
    magic: u32,
    rank: usize,
    bytes_per_entry: usize,
) -> Result<(Vec<i64>, Vec<u8>)> {
    let mut data = open_data(path)?;
    if read_u32(&mut data)? != magic {
        return Err(invalid(&format!("invalid IDX header in {}", path.display())));
    }
    let mut shape = Vec::with_capacity(rank);
    let mut byte_count = bytes_per_entry;
    for _ in 0..rank {
        let size = read_u32(&mut data)?;
        shape.push(i64::from(size));
        byte_count = byte_count
            .checked_mul(size as usize)
            .ok_or_else(|| invalid("IDX dimensions overflow"))?;
    }
    let limit = u64::try_from(byte_count)
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or_else(|| invalid("IDX byte count overflow"))?;
    let mut bytes = Vec::new();
    data.take(limit).read_to_end(&mut bytes)?;
    if bytes.len() != byte_count {
        return Err(invalid(&format!(
            "IDX payload size does not match dimensions in {}",
            path.display()
        )));
    }
    Ok((shape, bytes))
}

fn read_idx_images(path: &Path) -> Result<Tensor> {
    let (shape, bytes) = read_idx(path, 2051, 3, 1)?;
    if shape[1] == 0 || shape[2] == 0 {
        return Err(invalid("IDX image has a zero-sized dimension"));
    }
    Ok(Tensor::f_from_slice(&bytes)?.f_view([shape[0], 1, shape[1], shape[2]])?)
}

fn read_idx_labels(path: &Path) -> Result<Tensor> {
    let (_, bytes) = read_idx(path, 2049, 1, 1)?;
    Ok(Tensor::f_from_slice(&bytes)?.f_to_kind(rth::Kind::Int64)?)
}

fn read_qmnist_labels(path: &Path) -> Result<Tensor> {
    let (shape, bytes) = read_idx(path, 3074, 2, 4)?;
    if shape[1] == 0 {
        return Err(invalid("QMNIST label rows have zero columns"));
    }
    let labels: Vec<_> = bytes
        .chunks_exact(4)
        .map(|bytes| i64::from(i32::from_be_bytes(bytes.try_into().unwrap())))
        .collect();
    Ok(Tensor::f_from_slice(&labels)?.f_view([shape[0], shape[1]])?)
}

/// Omniglot, with lazily loaded grayscale images and alphabet/character classes.
pub struct Omniglot {
    classes: Vec<PathBuf>,
    samples: Vec<(PathBuf, i64)>,
}

impl Omniglot {
    pub fn new(root: impl AsRef<Path>, background: bool, download: bool) -> Result<Self> {
        let root = root.as_ref();
        let (folder, checksum) = if background {
            ("images_background", "68d2efa1b9178cc56df9314c21c6e718")
        } else {
            ("images_evaluation", "6b91aef0f799c5bb55b94e3f2daec811")
        };
        let basedir = root.join("omniglot-py");
        let path =
            if root.join(folder).is_dir() { root.join(folder) } else { basedir.join(folder) };
        if !path.is_dir() && download {
            let archive = basedir.join(format!("{folder}.zip"));
            download_url(
                &format!(
                    "https://raw.githubusercontent.com/brendenlake/omniglot/master/python/{folder}.zip"
                ),
                &archive,
                Some(Checksum::Md5(checksum)),
            )?;
            extract_archive(archive, &basedir)?;
        }
        let mut classes = Vec::new();
        let mut samples = Vec::new();
        for alphabet in entries(&path, true)? {
            for character in entries(&alphabet, true)? {
                let label = classes.len() as i64;
                classes.push(character.strip_prefix(&path).map_err(io::Error::other)?.to_owned());
                for image in entries(&character, false)? {
                    if image.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("png")) {
                        samples.push((image, label));
                    }
                }
            }
        }
        if samples.is_empty() {
            return Err(invalid("Omniglot dataset has no images"));
        }
        Ok(Self { classes, samples })
    }

    pub fn classes(&self) -> &[PathBuf] {
        &self.classes
    }
}

impl Dataset for Omniglot {
    type Sample = (Tensor, i64);

    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let (path, label) = self.samples.as_slice().get(index).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "Omniglot index out of range")
        })?;
        let image = image::open(path).map_err(io::Error::other)?.into_luma8();
        let size = [1, i64::from(image.height()), i64::from(image.width())];
        Ok((Tensor::f_from_slice(image.as_raw())?.f_view(size)?, *label))
    }
}

fn entries(path: &Path, directories: bool) -> Result<Vec<PathBuf>> {
    let mut result = Vec::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let kind = entry.file_type()?;
        if (directories && kind.is_dir()) || (!directories && kind.is_file()) {
            result.push(entry.path());
        }
    }
    result.sort();
    Ok(result)
}
