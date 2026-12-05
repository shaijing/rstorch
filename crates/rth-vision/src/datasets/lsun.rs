//! Lazy access to LSUN class databases.

use std::io;
use std::path::Path;

use lmdb::{Cursor, Database, Environment, EnvironmentFlags, Transaction};
use rth::{Result, Tensor};

use super::data::{Dataset, invalid_index};
use crate::io::image::load_from_memory;

const CATEGORIES: [&str; 10] = [
    "bedroom",
    "bridge",
    "church_outdoor",
    "classroom",
    "conference_room",
    "dining_room",
    "kitchen",
    "living_room",
    "restaurant",
    "tower",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LsunSplit {
    Train,
    Val,
    Test,
}

fn validate_class(class: &str) -> Result<()> {
    let valid = class == "test"
        || class.rsplit_once('_').is_some_and(|(category, split)| {
            CATEGORIES.contains(&category) && matches!(split, "train" | "val")
        });
    if !valid {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown LSUN class {class:?}"),
        )
        .into());
    }
    Ok(())
}

/// Downloads and extracts official LSUN class archives, such as `bedroom_train`.
pub fn download_classes(
    root: impl AsRef<Path>,
    classes: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<()> {
    let root = root.as_ref();
    for class in classes {
        let class = class.as_ref();
        validate_class(class)?;
        let filename = format!("{class}_lmdb.zip");
        super::resources::download_and_extract_archive(
            &format!("http://dl.yf.io/lsun/scenes/{filename}"),
            root.join(".archives").join(filename),
            root,
            None,
        )?;
    }
    Ok(())
}

/// A single LSUN class database. Values are decoded only when accessed.
pub struct LsunClass {
    environment: Environment,
    database: Database,
    keys: Vec<Vec<u8>>,
}

impl LsunClass {
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        let environment = Environment::new()
            .set_flags(EnvironmentFlags::READ_ONLY | EnvironmentFlags::NO_TLS)
            .open(path.as_ref())
            .map_err(io::Error::other)?;
        let database = environment.open_db(None).map_err(io::Error::other)?;
        let keys = {
            let read = environment.begin_ro_txn().map_err(io::Error::other)?;
            let mut cursor = read.open_ro_cursor(database).map_err(io::Error::other)?;
            cursor.iter().map(|(key, _)| key.to_vec()).collect()
        };
        Ok(Self { environment, database, keys })
    }
}

impl Dataset for LsunClass {
    type Sample = Tensor;

    fn len(&self) -> usize {
        self.keys.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let key = self.keys.as_slice().get(index).ok_or_else(|| invalid_index(index))?;
        let read = self.environment.begin_ro_txn().map_err(io::Error::other)?;
        let image = read.get(self.database, key).map_err(io::Error::other)?;
        load_from_memory(image)
    }
}

/// An indexed concatenation of one or more LSUN class databases.
pub struct Lsun {
    classes: Vec<String>,
    databases: Vec<LsunClass>,
    ends: Vec<usize>,
}

impl Lsun {
    pub fn new(root: impl AsRef<Path>, split: LsunSplit) -> Result<Self> {
        let suffix = match split {
            LsunSplit::Train => "train",
            LsunSplit::Val => "val",
            LsunSplit::Test => return Self::with_classes(root, ["test"]),
        };
        Self::with_classes(root, CATEGORIES.map(|name| format!("{name}_{suffix}")))
    }

    /// Opens selected classes like `bedroom_train` in label order.
    pub fn with_classes(
        root: impl AsRef<Path>,
        classes: impl IntoIterator<Item = impl AsRef<str>>,
    ) -> Result<Self> {
        let mut labels = Vec::new();
        let mut databases = Vec::new();
        let mut ends = Vec::new();
        let mut count = 0usize;
        for class in classes {
            let class = class.as_ref();
            let valid = class == "test"
                || class.rsplit_once('_').is_some_and(|(category, split)| {
                    CATEGORIES.contains(&category) && matches!(split, "train" | "val" | "test")
                });
            if !valid {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("unknown LSUN class {class:?}"),
                )
                .into());
            }
            let database = LsunClass::new(root.as_ref().join(format!("{class}_lmdb")))?;
            count = count.checked_add(database.len()).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "LSUN sample count overflow")
            })?;
            labels.push(class.to_owned());
            databases.push(database);
            ends.push(count);
        }
        if labels.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected at least one LSUN class",
            )
            .into());
        }
        Ok(Self { classes: labels, databases, ends })
    }

    pub fn classes(&self) -> &[String] {
        &self.classes
    }
}

impl Dataset for Lsun {
    type Sample = (Tensor, i64);

    fn len(&self) -> usize {
        self.ends.last().copied().unwrap_or_default()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        if index >= self.len() {
            return Err(invalid_index(index));
        }
        let class = self.ends.partition_point(|&end| end <= index);
        let start = if class == 0 { 0 } else { self.ends[class - 1] };
        let image = self.databases[class].get(index - start)?;
        Ok((image, class as i64))
    }
}
