use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, BufReader};
use std::path::Path;

use rth::{Result, RthError};

use super::imagenet::ImageNetSplit;
use super::{mat, resources};
use resources::Checksum::Md5;

const DEVKIT: &str = "ILSVRC2012_devkit_t12.tar.gz";

pub(super) fn image_archive(split: ImageNetSplit) -> (&'static str, &'static str) {
    match split {
        ImageNetSplit::Train => ("ILSVRC2012_img_train.tar", "1d675b47d978889d74fa0da5fadfb00e"),
        ImageNetSplit::Val => ("ILSVRC2012_img_val.tar", "29b22e2961454d5413ddabcf34fc5622"),
    }
}

fn invalid(message: impl Into<String>) -> RthError {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

fn verify(path: &Path, hash: &str) -> Result<()> {
    if resources::check_integrity(path, Md5(hash))? {
        Ok(())
    } else {
        Err(invalid(format!("missing or invalid ImageNet archive {}", path.display())))
    }
}

fn is_wnid(name: &str) -> bool {
    name.len() == 9 && name.starts_with('n') && name.as_bytes()[1..].iter().all(u8::is_ascii_digit)
}

/// Verifies and organizes the official ILSVRC2012 archives into class folders.
///
/// The archive directory contains the requested image archive and, for validation,
/// the Task 1 & 2 devkit. Existing split directories are reused.
pub fn prepare_archives(
    root: impl AsRef<Path>,
    archives: impl AsRef<Path>,
    split: ImageNetSplit,
) -> Result<()> {
    let root = root.as_ref();
    let archives = archives.as_ref();
    let destination = root.join(split.directory());
    if destination.is_dir() {
        return Ok(());
    }
    let (name, hash) = image_archive(split);
    let archive = archives.join(name);
    verify(&archive, hash)?;
    fs::create_dir_all(root)?;
    let staging = tempfile::tempdir_in(root)?;
    let output = staging.path().join(split.directory());
    fs::create_dir(&output)?;
    match split {
        ImageNetSplit::Train => {
            if extract_train(&archive, &output)? != 1000 {
                return Err(invalid("expected 1000 ImageNet training synsets"));
            }
        }
        ImageNetSplit::Val => {
            let devkit = archives.join(DEVKIT);
            verify(&devkit, "fa75699e90414af021442c21a62c3abf")?;
            resources::extract_archive(devkit, staging.path())?;
            let labels = validation_labels(&staging.path().join("ILSVRC2012_devkit_t12/data"))?;
            if labels.len() != 50_000 {
                return Err(invalid("expected 50000 ImageNet validation labels"));
            }
            let images = staging.path().join("images");
            resources::extract_archive(&archive, &images)?;
            organize_validation(&images, &output, &labels)?;
        }
    }
    match fs::rename(output, &destination) {
        Ok(()) => Ok(()),
        Err(_) if destination.is_dir() => Ok(()),
        Err(error) => Err(error.into()),
    }
}

fn extract_train(path: &Path, output: &Path) -> Result<usize> {
    let mut archive = tar::Archive::new(BufReader::new(File::open(path)?));
    let mut names = BTreeSet::new();
    for entry in archive.entries()? {
        let entry = entry?;
        let path = entry.path()?;
        let name = path.file_stem().and_then(|name| name.to_str()).unwrap_or_default();
        if !entry.header().entry_type().is_file()
            || path.components().count() != 1
            || path.extension().and_then(|ext| ext.to_str()) != Some("tar")
            || !is_wnid(name)
            || !names.insert(name.to_owned())
        {
            return Err(invalid("invalid ImageNet training synset archive"));
        }
        let directory = output.join(name);
        fs::create_dir(&directory)?;
        resources::extract_tar(entry, &directory)?;
    }
    Ok(names.len())
}

fn validation_labels(devkit: &Path) -> Result<Vec<String>> {
    let metadata = mat::read(&devkit.join("meta.mat"))?;
    let mut synsets = BTreeMap::new();
    let mut names = BTreeSet::new();
    for synset in mat::field(&metadata, "synsets")?.structs()? {
        if mat::field(synset, "num_children")?.integers()?.as_slice() != [0] {
            continue;
        }
        let id = mat::field(synset, "ILSVRC2012_ID")?.integers()?;
        let [id] = id.as_slice() else {
            return Err(invalid("invalid ImageNet synset ID"));
        };
        let name = mat::field(synset, "WNID")?.string()?;
        if !is_wnid(&name) || !names.insert(name.clone()) || synsets.insert(*id, name).is_some() {
            return Err(invalid("invalid or duplicate ImageNet synset"));
        }
    }
    fs::read_to_string(devkit.join("ILSVRC2012_validation_ground_truth.txt"))?
        .lines()
        .map(|line| {
            let id = line.trim().parse::<i64>().map_err(|_| invalid("invalid ImageNet label"))?;
            synsets.get(&id).cloned().ok_or_else(|| invalid("unknown ImageNet validation synset"))
        })
        .collect()
}

fn organize_validation(images: &Path, output: &Path, labels: &[String]) -> Result<()> {
    if fs::read_dir(images)?.count() != labels.len() {
        return Err(invalid("ImageNet validation image count differs from the devkit"));
    }
    for (index, wnid) in labels.iter().enumerate() {
        let name = format!("ILSVRC2012_val_{:08}.JPEG", index + 1);
        let source = images.join(&name);
        if !source.is_file() {
            return Err(invalid(format!("missing ImageNet validation image {name}")));
        }
        let class = output.join(wnid);
        fs::create_dir_all(&class)?;
        fs::rename(source, class.join(name))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires the official ImageNet devkit in RTH_VISION_ARCHIVES"]
    fn official_devkit_provides_all_validation_labels() -> Result<()> {
        let archives = std::env::var_os("RTH_VISION_ARCHIVES").expect("set RTH_VISION_ARCHIVES");
        let devkit = Path::new(&archives).join(DEVKIT);
        verify(&devkit, "fa75699e90414af021442c21a62c3abf")?;
        let staging = tempfile::tempdir()?;
        resources::extract_archive(devkit, staging.path())?;
        let labels = validation_labels(&staging.path().join("ILSVRC2012_devkit_t12/data"))?;
        assert_eq!(labels.len(), 50_000);
        // Digest of the newline-delimited WNIDs from torchvision's devkit parser.
        let mut digest = md5::Context::new();
        let mut counts = BTreeMap::new();
        for label in labels {
            digest.consume(label.as_bytes());
            digest.consume(b"\n");
            *counts.entry(label).or_insert(0) += 1;
        }
        assert_eq!(format!("{:x}", digest.finalize()), "eaa6788f6a51fca5fb184f235d0c4e62");
        assert_eq!(counts.len(), 1000);
        assert!(counts.values().all(|&count| count == 50));
        Ok(())
    }

    #[test]
    fn training_and_validation_archives_preserve_synset_assignment() -> Result<()> {
        let root = tempfile::tempdir()?;
        let train = root.path().join("train");
        let val = root.path().join("val");
        let images = root.path().join("images");
        fs::create_dir(&train)?;
        fs::create_dir(&images)?;
        let append = |archive: &mut tar::Builder<Vec<u8>>, name, data: &[u8]| {
            let mut header = tar::Header::new_gnu();
            header.set_size(data.len() as u64);
            header.set_mode(0o644);
            archive.append_data(&mut header, name, data)
        };
        let mut inner = tar::Builder::new(Vec::new());
        append(&mut inner, "n00000001_1.JPEG", b"train")?;
        let mut outer = tar::Builder::new(Vec::new());
        append(&mut outer, "n00000001.tar", &inner.into_inner()?)?;
        let archive = root.path().join("train.tar");
        fs::write(&archive, outer.into_inner()?)?;
        assert_eq!(extract_train(&archive, &train)?, 1);
        assert_eq!(fs::read(train.join("n00000001/n00000001_1.JPEG"))?, b"train");
        fs::write(images.join("ILSVRC2012_val_00000001.JPEG"), b"first")?;
        fs::write(images.join("ILSVRC2012_val_00000002.JPEG"), b"second")?;
        organize_validation(&images, &val, &["n00000002".into(), "n00000001".into()])?;
        assert_eq!(fs::read(val.join("n00000002/ILSVRC2012_val_00000001.JPEG"))?, b"first");
        assert_eq!(fs::read(val.join("n00000001/ILSVRC2012_val_00000002.JPEG"))?, b"second");
        Ok(())
    }
}
