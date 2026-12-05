//! Classification datasets indexed from extracted archives and official metadata.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Component, Path, PathBuf};

use rth::{Result, RthError, Tensor};

use crate::error::{external_error, with_path};

use super::data::Dataset;
use super::folder::{
    FolderSample, IMAGE_EXTENSIONS, ImageFolder, class_directories, collect_files, has_extension,
};
use super::imagenet::ImageNetSplit;
use super::mat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainTest {
    Train,
    Test,
}

impl TrainTest {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Test => "test",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrainValTest {
    Train,
    Val,
    Test,
}

impl TrainValTest {
    fn name(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Val => "val",
            Self::Test => "test",
        }
    }
}

fn invalid(message: impl Into<String>) -> RthError {
    io::Error::new(io::ErrorKind::InvalidData, message.into()).into()
}

fn parse_number<T: std::str::FromStr>(text: &str) -> Result<T> {
    text.trim().parse().map_err(|_| invalid(format!("invalid numeric value {text:?}")))
}

fn safe_relative(value: &str) -> Result<&Path> {
    let path = Path::new(value);
    if path.as_os_str().is_empty() || path.components().any(|p| !matches!(p, Component::Normal(_)))
    {
        return Err(invalid(format!("invalid dataset-relative path {value:?}")));
    }
    Ok(path)
}

fn json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    with_path("read JSON annotation from", path, || {
        serde_json::from_reader(io::BufReader::new(File::open(path)?))
            .map_err(|error| external_error("parse JSON annotation", error))
    })
}

fn delimited(path: &Path, delimiter: u8) -> Result<csv::Reader<File>> {
    csv::ReaderBuilder::new().delimiter(delimiter).trim(csv::Trim::All).from_path(path).map_err(
        |error| external_error(format!("open delimited annotation {}", path.display()), error),
    )
}

fn field<'a>(row: &'a csv::StringRecord, column: usize) -> Result<&'a str> {
    row.get(column).ok_or_else(|| invalid(format!("missing CSV field {column}")))
}

fn column(headers: &csv::StringRecord, name: &str) -> Result<usize> {
    headers
        .iter()
        .position(|field| field == name)
        .ok_or_else(|| invalid(format!("missing CSV column {name:?}")))
}

fn csv_error(error: csv::Error) -> RthError {
    invalid(error.to_string())
}

fn sample(path: PathBuf, target: i64) -> FolderSample {
    FolderSample { path, target }
}

fn metadata_index(
    classes: Vec<String>,
    records: impl IntoIterator<Item = (PathBuf, String)>,
) -> Result<ImageFolder> {
    let labels: BTreeMap<_, _> =
        classes.iter().enumerate().map(|(i, name)| (name.as_str(), i as i64)).collect();
    let samples = records
        .into_iter()
        .map(|(path, class)| {
            let target = labels
                .get(class.as_str())
                .ok_or_else(|| invalid(format!("unknown class {class:?}")))?;
            Ok(sample(path, *target))
        })
        .collect::<Result<Vec<_>>>()?;
    ImageFolder::from_samples(classes, samples)
}

fn image_classes(root: &Path, include: impl Fn(&str) -> bool) -> Result<ImageFolder> {
    let mut classes = Vec::new();
    let mut samples = Vec::new();
    for (name, directory) in class_directories(root)? {
        if include(&name) {
            let target = classes.len() as i64;
            classes.push(name);
            samples.extend(
                collect_files(&directory, &|path| has_extension(path, IMAGE_EXTENSIONS))?
                    .into_iter()
                    .map(|path| sample(path, target)),
            );
        }
    }
    ImageFolder::from_samples(classes, samples)
}

/// Opens the category target of Caltech101, excluding the background directory.
pub fn caltech101(root: impl AsRef<Path>) -> Result<ImageFolder> {
    image_classes(&root.as_ref().join("caltech101/101_ObjectCategories"), |name| {
        name != "BACKGROUND_Google"
    })
}

pub fn caltech256(root: impl AsRef<Path>) -> Result<ImageFolder> {
    ImageFolder::new(root.as_ref().join("caltech256/256_ObjectCategories"))
}

pub fn eurosat(root: impl AsRef<Path>) -> Result<ImageFolder> {
    ImageFolder::new(root.as_ref().join("eurosat/2750"))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Country211Split {
    Train,
    Valid,
    Test,
}

pub fn country211(root: impl AsRef<Path>, split: Country211Split) -> Result<ImageFolder> {
    let split = match split {
        Country211Split::Train => "train",
        Country211Split::Valid => "valid",
        Country211Split::Test => "test",
    };
    ImageFolder::new(root.as_ref().join("country211").join(split))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImagenetteSize {
    Full,
    Px320,
    Px160,
}

/// Imagenette classes retain their ImageNet synset names.
pub fn imagenette(
    root: impl AsRef<Path>,
    split: ImageNetSplit,
    size: ImagenetteSize,
) -> Result<ImageFolder> {
    let base = match size {
        ImagenetteSize::Full => "imagenette2",
        ImagenetteSize::Px320 => "imagenette2-320",
        ImagenetteSize::Px160 => "imagenette2-160",
    };
    super::imagenet::open(root.as_ref().join(base), split)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InaturalistVersion {
    Train2021,
    TrainMini2021,
    Val2021,
    V2017,
    V2018,
    V2019,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InaturalistTarget {
    Full,
    Super,
    Kingdom,
    Phylum,
    Class,
    Order,
    Family,
    Genus,
}

/// Opens the official extracted directory layout with a chosen taxonomy rank.
pub fn inaturalist(
    root: impl AsRef<Path>,
    version: InaturalistVersion,
    target: InaturalistTarget,
) -> Result<ImageFolder> {
    let mut dataset = Inaturalist::open(root, version, &[target])?;
    let classes = dataset.classes.pop().unwrap_or_default();
    let samples = dataset.samples.into_iter().map(|(path, label)| sample(path, label[0])).collect();
    ImageFolder::from_samples(classes, samples)
}

/// iNaturalist images with taxonomy labels in the requested rank order.
pub struct Inaturalist {
    classes: Vec<Vec<String>>,
    samples: Vec<(PathBuf, Vec<i64>)>,
}

impl Inaturalist {
    pub fn open(
        root: impl AsRef<Path>,
        version: InaturalistVersion,
        targets: &[InaturalistTarget],
    ) -> Result<Self> {
        use InaturalistVersion::*;
        let directory = match version {
            Train2021 => "2021_train",
            TrainMini2021 => "2021_train_mini",
            Val2021 => "2021_valid",
            V2017 => "2017",
            V2018 => "2018",
            V2019 => "2019",
        };
        let root = root.as_ref().join(directory);
        let mut indexed = Vec::new();
        if matches!(version, Train2021 | TrainMini2021 | Val2021) {
            let parts = targets
                .iter()
                .map(|target| {
                    Ok(match target {
                        InaturalistTarget::Full => None,
                        InaturalistTarget::Kingdom => Some(1),
                        InaturalistTarget::Phylum => Some(2),
                        InaturalistTarget::Class => Some(3),
                        InaturalistTarget::Order => Some(4),
                        InaturalistTarget::Family => Some(5),
                        InaturalistTarget::Genus => Some(6),
                        InaturalistTarget::Super => {
                            return Err(invalid("iNaturalist 2021 has no super target"));
                        }
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            for (index, (name, path)) in class_directories(&root)?.into_iter().enumerate() {
                let pieces: Vec<_> = name.split('_').collect();
                if pieces.len() != 8 || parse_number::<usize>(pieces[0])? != index {
                    return Err(invalid(format!("invalid iNaturalist 2021 category {name:?}")));
                }
                let labels = parts
                    .iter()
                    .map(|part| part.map_or_else(|| name.clone(), |i| pieces[i].to_owned()))
                    .collect::<Vec<_>>();
                indexed.push((index, labels, path));
            }
        } else {
            if targets
                .iter()
                .any(|target| !matches!(target, InaturalistTarget::Full | InaturalistTarget::Super))
            {
                return Err(invalid("pre-2021 iNaturalist supports full and super targets"));
            }
            for (superclass, directory) in class_directories(&root)? {
                for (name, path) in class_directories(&directory)? {
                    let index = if version == V2017 { indexed.len() } else { parse_number(&name)? };
                    let labels = targets
                        .iter()
                        .map(|target| {
                            if *target == InaturalistTarget::Super {
                                superclass.clone()
                            } else {
                                format!("{superclass}/{name}")
                            }
                        })
                        .collect::<Vec<_>>();
                    indexed.push((index, labels, path));
                }
            }
            indexed.sort_unstable_by_key(|(i, _, _)| *i);
            if indexed.iter().enumerate().any(|(i, (index, _, _))| i != *index) {
                return Err(invalid("invalid or missing iNaturalist category indices"));
            }
        }
        let mut classes = Vec::with_capacity(targets.len());
        let mut maps = Vec::with_capacity(targets.len());
        for (rank, target) in targets.iter().enumerate() {
            let mut names = Vec::new();
            let mut seen = BTreeSet::new();
            for (_, labels, _) in &indexed {
                if seen.insert(labels[rank].clone()) {
                    names.push(labels[rank].clone());
                }
            }
            if *target == InaturalistTarget::Super {
                names.sort_unstable();
            }
            let class_to_idx: BTreeMap<_, _> = names
                .iter()
                .enumerate()
                .map(|(index, name)| (name.clone(), index as i64))
                .collect();
            classes.push(names);
            maps.push(class_to_idx);
        }
        let mut samples = Vec::new();
        for (_, labels, directory) in indexed {
            let ids: Vec<_> = labels.iter().zip(&maps).map(|(label, map)| map[label]).collect();
            samples.extend(
                collect_files(&directory, &|path| has_extension(path, IMAGE_EXTENSIONS))?
                    .into_iter()
                    .map(|path| (path, ids.clone())),
            );
        }
        Ok(Self { classes, samples })
    }

    /// Class names for each requested rank, ordered by target ID.
    pub fn classes(&self) -> &[Vec<String>] {
        &self.classes
    }
}

impl Dataset for Inaturalist {
    type Sample = (Tensor, Vec<i64>);

    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let (path, labels) = self.samples.as_slice().get(index).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "iNaturalist index out of bounds")
        })?;
        Ok((crate::io::image::load(path)?, labels.clone()))
    }
}

pub fn food101(root: impl AsRef<Path>, split: TrainTest) -> Result<ImageFolder> {
    let base = root.as_ref().join("food-101");
    let metadata: BTreeMap<String, Vec<String>> =
        json(&base.join(format!("meta/{}.json", split.name())))?;
    let classes = metadata.keys().cloned().collect();
    let mut records = Vec::new();
    for (label, values) in metadata {
        for value in values {
            let relative = safe_relative(&value)?;
            let mut path = base.join("images").join(relative);
            path.set_extension("jpg");
            records.push((path, label.clone()));
        }
    }
    metadata_index(classes, records)
}

pub fn dtd(root: impl AsRef<Path>, split: TrainValTest, partition: u8) -> Result<ImageFolder> {
    if !(1..=10).contains(&partition) {
        return Err(
            io::Error::new(io::ErrorKind::InvalidInput, "DTD partition must be in 1..=10").into()
        );
    }
    let base = root.as_ref().join("dtd/dtd");
    let manifest =
        fs::read_to_string(base.join(format!("labels/{}{partition}.txt", split.name())))?;
    let mut classes = BTreeSet::new();
    let mut records = Vec::new();
    for line in manifest.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let relative = safe_relative(line)?;
        let (label, _) =
            line.split_once('/').ok_or_else(|| invalid("missing DTD class in image path"))?;
        classes.insert(label.to_owned());
        records.push((base.join("images").join(relative), label.to_owned()));
    }
    metadata_index(classes.into_iter().collect(), records)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AircraftSplit {
    Train,
    Val,
    TrainVal,
    Test,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AircraftAnnotation {
    Variant,
    Family,
    Manufacturer,
}

pub fn fgvc_aircraft(
    root: impl AsRef<Path>,
    split: AircraftSplit,
    annotation: AircraftAnnotation,
) -> Result<ImageFolder> {
    let split = match split {
        AircraftSplit::Train => "train",
        AircraftSplit::Val => "val",
        AircraftSplit::TrainVal => "trainval",
        AircraftSplit::Test => "test",
    };
    let (annotation, classes_file) = match annotation {
        AircraftAnnotation::Variant => ("variant", "variants.txt"),
        AircraftAnnotation::Family => ("family", "families.txt"),
        AircraftAnnotation::Manufacturer => ("manufacturer", "manufacturers.txt"),
    };
    let base = root.as_ref().join("fgvc-aircraft-2013b/data");
    let classes = fs::read_to_string(base.join(classes_file))?
        .lines()
        .map(str::trim)
        .map(str::to_owned)
        .collect();
    let mut records = Vec::new();
    let manifest = fs::read_to_string(base.join(format!("images_{annotation}_{split}.txt")))?;
    for line in manifest.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let (id, label) = line
            .split_once(char::is_whitespace)
            .ok_or_else(|| invalid("invalid aircraft label line"))?;
        let id = safe_relative(id)?;
        let path = base.join("images").join(id).with_extension("jpg");
        records.push((path, label.trim().to_owned()));
    }
    metadata_index(classes, records)
}

pub fn gtsrb(root: impl AsRef<Path>, split: TrainTest) -> Result<ImageFolder> {
    let root = root.as_ref().join("gtsrb");
    let classes = (0..43).map(|index| format!("{index:05}")).collect();
    let mut samples = Vec::new();
    match split {
        TrainTest::Train => {
            for (name, path) in class_directories(&root.join("GTSRB/Training"))? {
                let label = parse_number(&name)?;
                samples.extend(
                    collect_files(&path, &|p| has_extension(p, &["ppm"]))?
                        .into_iter()
                        .map(|file| sample(file, label)),
                );
            }
        }
        TrainTest::Test => {
            let mut table = delimited(&root.join("GT-final_test.csv"), b';')?;
            let headers = table.headers().map_err(csv_error)?;
            let (filename, class) = (column(headers, "Filename")?, column(headers, "ClassId")?);
            for row in table.records() {
                let row = row.map_err(csv_error)?;
                let path = root
                    .join("GTSRB/Final_Test/Images")
                    .join(safe_relative(field(&row, filename)?)?);
                samples.push(sample(path, parse_number(field(&row, class)?)?));
            }
        }
    }
    ImageFolder::from_samples(classes, samples)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Places365Split {
    TrainStandard,
    TrainChallenge,
    Val,
    Test,
}

pub fn places365(
    root: impl AsRef<Path>,
    split: Places365Split,
    small: bool,
) -> Result<ImageFolder> {
    let root = root.as_ref();
    let size = if small { "256" } else { "large" };
    let (manifest, directory) = match split {
        Places365Split::TrainStandard => {
            ("places365_train_standard.txt", format!("data_{size}_standard"))
        }
        Places365Split::TrainChallenge => {
            ("places365_train_challenge.txt", format!("data_{size}_challenge"))
        }
        Places365Split::Val => ("places365_val.txt", format!("val_{size}")),
        Places365Split::Test => ("places365_test.txt", format!("test_{size}")),
    };
    let categories = fs::read_to_string(root.join("categories_places365.txt"))?;
    let mut classes = BTreeMap::new();
    for line in categories.lines().filter(|line| !line.trim().is_empty()) {
        let (name, index) = line
            .trim()
            .split_once(char::is_whitespace)
            .ok_or_else(|| invalid("invalid Places365 category line"))?;
        if classes.insert(parse_number::<usize>(index)?, name.to_owned()).is_some() {
            return Err(invalid("duplicate Places365 category index"));
        }
    }
    if classes.keys().copied().ne(0..classes.len()) {
        return Err(invalid("non-contiguous Places365 indices"));
    }
    let classes = classes.into_values().collect();
    let mut samples = Vec::new();
    let manifest = fs::read_to_string(root.join(manifest))?;
    for row in manifest.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = row.split_whitespace();
        let file = fields.next().ok_or_else(|| invalid("missing Places365 path"))?;
        let target = fields.next().map(parse_number).transpose()?.unwrap_or(-1);
        let path = root.join(&directory).join(safe_relative(file.trim_start_matches('/'))?);
        samples.push(sample(path, target));
    }
    ImageFolder::from_samples(classes, samples)
}

pub fn sun397(root: impl AsRef<Path>) -> Result<ImageFolder> {
    let root = root.as_ref().join("SUN397");
    let manifest = fs::read_to_string(root.join("ClassName.txt"))?;
    let mut classes = Vec::new();
    let mut samples = Vec::new();
    for row in manifest.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let path = safe_relative(row.trim_start_matches('/'))?;
        let name: PathBuf = path.components().skip(1).collect();
        if name.as_os_str().is_empty() {
            return Err(invalid("invalid SUN397 class path"));
        }
        let target = classes.len() as i64;
        classes.push(name.to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/"));
        samples.extend(
            collect_files(&root.join(path), &|p| {
                p.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("sun_"))
                    && has_extension(p, &["jpg"])
            })?
            .into_iter()
            .map(|file| sample(file, target)),
        );
    }
    ImageFolder::from_samples(classes, samples)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PetSplit {
    TrainVal,
    Test,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PetTarget {
    Category,
    BinaryCategory,
}

pub fn oxford_iiit_pet(
    root: impl AsRef<Path>,
    split: PetSplit,
    target: PetTarget,
) -> Result<ImageFolder> {
    let (classes, entries) = pet_index(root.as_ref(), split)?;
    let classes = match target {
        PetTarget::Category => classes,
        PetTarget::BinaryCategory => vec!["Cat".into(), "Dog".into()],
    };
    let samples = entries
        .into_iter()
        .map(|entry| {
            sample(
                entry.image,
                match target {
                    PetTarget::Category => entry.category,
                    PetTarget::BinaryCategory => entry.species,
                },
            )
        })
        .collect();
    ImageFolder::from_samples(classes, samples)
}

struct PetEntry {
    image: PathBuf,
    trimap: PathBuf,
    category: i64,
    species: i64,
}

fn pet_index(root: &Path, split: PetSplit) -> Result<(Vec<String>, Vec<PetEntry>)> {
    let root = root.join("oxford-iiit-pet");
    let split = match split {
        PetSplit::TrainVal => "trainval",
        PetSplit::Test => "test",
    };
    let manifest = fs::read_to_string(root.join(format!("annotations/{split}.txt")))?;
    let mut names = BTreeMap::new();
    let mut entries = Vec::new();
    for line in manifest.lines().filter(|line| !line.trim().is_empty()) {
        let mut fields = line.split_whitespace();
        let [Some(id), Some(label), Some(species), Some(_)] =
            std::array::from_fn(|_| fields.next())
        else {
            return Err(invalid("invalid Oxford-IIIT Pet annotation"));
        };
        let label: i64 = parse_number(label)?;
        let species: i64 = parse_number(species)?;
        if !(1..=37).contains(&label) || !(1..=2).contains(&species) {
            return Err(invalid("invalid Oxford-IIIT Pet class"));
        }
        let (breed, _) =
            id.rsplit_once('_').ok_or_else(|| invalid("invalid Oxford-IIIT Pet image ID"))?;
        let id = safe_relative(id)?;
        let breed = breed.replace('_', " ");
        if names.insert(label - 1, breed.clone()).is_some_and(|previous| previous != breed) {
            return Err(invalid("Oxford-IIIT Pet class has conflicting names"));
        }
        entries.push(PetEntry {
            image: root.join("images").join(id).with_extension("jpg"),
            trimap: root.join("annotations/trimaps").join(id).with_extension("png"),
            category: label - 1,
            species: species - 1,
        });
    }
    let class_count = names.last_key_value().map_or(0, |(&last, _)| last + 1);
    let classes = (0..class_count)
        .map(|label| names.remove(&label).unwrap_or_else(|| format!("class_{label}")))
        .collect();
    Ok((classes, entries))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PetAnnotation {
    Category,
    BinaryCategory,
    Segmentation,
}

#[derive(Debug)]
pub enum PetAnnotationValue {
    Category(i64),
    BinaryCategory(i64),
    /// HW values directly from the original trimap (1, 2, or 3).
    Segmentation(Tensor),
}

/// Oxford-IIIT Pet images with any combination of labels and segmentation masks.
pub struct OxfordIiitPet {
    entries: Vec<PetEntry>,
    classes: Vec<String>,
    targets: Vec<PetAnnotation>,
}

impl OxfordIiitPet {
    pub fn open(
        root: impl AsRef<Path>,
        split: PetSplit,
        targets: &[PetAnnotation],
    ) -> Result<Self> {
        let (classes, entries) = pet_index(root.as_ref(), split)?;
        Ok(Self { entries, classes, targets: targets.to_vec() })
    }

    pub fn classes(&self) -> &[String] {
        &self.classes
    }
}

impl Dataset for OxfordIiitPet {
    type Sample = (Tensor, Vec<PetAnnotationValue>);

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let entry = self.entries.as_slice().get(index).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "Oxford-IIIT Pet index out of bounds")
        })?;
        let image = crate::io::image::load(&entry.image)?;
        let targets = self
            .targets
            .iter()
            .map(|target| {
                Ok(match target {
                    PetAnnotation::Category => PetAnnotationValue::Category(entry.category),
                    PetAnnotation::BinaryCategory => {
                        PetAnnotationValue::BinaryCategory(entry.species)
                    }
                    PetAnnotation::Segmentation => {
                        PetAnnotationValue::Segmentation(super::annotated::mask_png(&entry.trimap)?)
                    }
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((image, targets))
    }
}

/// The CLEVR object-count target uses -1 for the unlabeled test split.
pub fn clevr(root: impl AsRef<Path>, split: TrainValTest) -> Result<ImageFolder> {
    #[derive(serde::Deserialize)]
    struct Scene {
        image_filename: String,
        objects: Vec<serde_json::Value>,
    }
    #[derive(serde::Deserialize)]
    struct Scenes {
        scenes: Vec<Scene>,
    }
    let root = root.as_ref().join("clevr/CLEVR_v1.0");
    let name = split.name();
    let images = root.join("images").join(name);
    let mut counts = BTreeMap::new();
    if split != TrainValTest::Test {
        let data: Scenes = json(&root.join(format!("scenes/CLEVR_{name}_scenes.json")))?;
        counts.extend(
            data.scenes.into_iter().map(|scene| (scene.image_filename, scene.objects.len() as i64)),
        );
    }
    let mut samples = Vec::new();
    for path in collect_files(&images, &|file| has_extension(file, &["png"]))? {
        let filename = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| invalid("invalid CLEVR image name"))?;
        let target = if split == TrainValTest::Test {
            -1
        } else {
            *counts
                .get(filename)
                .ok_or_else(|| invalid(format!("no CLEVR scene for {filename}")))?
        };
        samples.push(sample(path, target));
    }
    ImageFolder::from_samples((0..=10).map(|i| i.to_string()).collect(), samples)
}

/// The original binary STL-10 format. Planar pixels are transposed into CHW;
/// the unlabeled portion uses a target of -1.
pub struct Stl10 {
    splits: Vec<Stl10File>,
    classes: Vec<String>,
    len: usize,
}

struct Stl10File {
    images: PathBuf,
    labels: Vec<i64>,
    fold: Option<Vec<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stl10Split {
    Train,
    Test,
    Unlabeled,
    TrainUnlabeled,
}

impl Stl10 {
    const IMAGE_SIZE: usize = 3 * 96 * 96;

    pub fn open(root: impl AsRef<Path>, split: Stl10Split, fold: Option<usize>) -> Result<Self> {
        if fold.is_some_and(|fold| {
            fold >= 10 || !matches!(split, Stl10Split::Train | Stl10Split::TrainUnlabeled)
        }) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "STL-10 folds 0..10 apply only to training samples",
            )
            .into());
        }
        let root = root.as_ref().join("stl10_binary");
        let classes: Vec<_> =
            fs::read_to_string(root.join("class_names.txt"))?.lines().map(str::to_owned).collect();
        if classes.len() != 10 {
            return Err(invalid("STL-10 requires ten class names"));
        }
        let splits: &[&str] = match split {
            Stl10Split::Train => &["train"],
            Stl10Split::Test => &["test"],
            Stl10Split::Unlabeled => &["unlabeled"],
            Stl10Split::TrainUnlabeled => &["train", "unlabeled"],
        };
        let mut files = Vec::new();
        let mut len = 0;
        for split in splits {
            let images = root.join(format!("{split}_X.bin"));
            let size = usize::try_from(fs::metadata(&images)?.len())
                .map_err(|_| invalid("STL-10 file too large"))?;
            if size % Self::IMAGE_SIZE != 0 {
                return Err(invalid("invalid STL-10 image buffer length"));
            }
            let count = size / Self::IMAGE_SIZE;
            let labels: Vec<_> = if *split == "unlabeled" {
                vec![-1; count]
            } else {
                let values = fs::read(root.join(format!("{split}_y.bin")))?;
                if values.len() != count || values.iter().any(|label| !(1..=10).contains(label)) {
                    return Err(invalid("invalid STL-10 label buffer"));
                }
                values.into_iter().map(|label| i64::from(label) - 1).collect()
            };
            let fold = if *split == "train" {
                fold.map(|index| {
                    let list = fs::read_to_string(root.join("fold_indices.txt"))?;
                    let line =
                        list.lines().nth(index).ok_or_else(|| invalid("missing STL-10 fold"))?;
                    let indices = line
                        .split_whitespace()
                        .map(parse_number::<usize>)
                        .collect::<Result<Vec<_>>>()?;
                    if indices.iter().any(|i| *i >= count) {
                        return Err(invalid("STL-10 fold index out of range"));
                    }
                    Ok::<_, RthError>(indices)
                })
                .transpose()?
            } else {
                None
            };
            len += fold.as_ref().map_or(count, Vec::len);
            files.push(Stl10File { images, labels, fold });
        }
        Ok(Self { splits: files, classes, len })
    }

    pub fn classes(&self) -> &[String] {
        &self.classes
    }
}

impl Dataset for Stl10 {
    type Sample = (Tensor, i64);

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, mut index: usize) -> Result<Self::Sample> {
        for file in &self.splits {
            let len = file.fold.as_ref().map_or(file.labels.len(), Vec::len);
            if index < len {
                let index = file.fold.as_ref().map_or(index, |indices| indices[index]);
                let mut data = vec![0u8; Self::IMAGE_SIZE];
                let mut reader = File::open(&file.images)?;
                reader.seek(SeekFrom::Start((index * Self::IMAGE_SIZE) as u64))?;
                reader.read_exact(&mut data)?;
                let image = Tensor::f_from_slice(&data)?
                    .f_reshape([3, 96, 96])?
                    .f_transpose(1, 2)?
                    .f_contiguous()?;
                return Ok((image, file.labels[index]));
            }
            index -= len;
        }
        Err(io::Error::new(io::ErrorKind::InvalidInput, "STL-10 index out of bounds").into())
    }
}

/// Emotion recognition from the original FER2013 CSV distribution.
pub struct Fer2013 {
    samples: Vec<(Vec<u8>, Option<i64>)>,
}

impl Fer2013 {
    pub fn open(root: impl AsRef<Path>, split: TrainTest) -> Result<Self> {
        let root = root.as_ref().join("fer2013");
        let combined = [
            root.join("fer2013.csv"),
            root.join("fer2013/fer2013.csv"),
            root.join("icml_face_data.csv"),
        ]
        .into_iter()
        .find(|path| path.is_file());
        let mut table = delimited(
            &combined.clone().unwrap_or_else(|| root.join(format!("{}.csv", split.name()))),
            b',',
        )?;
        let headers = table.headers().map_err(csv_error)?;
        let pixels = column(headers, "pixels")?;
        let emotion = if combined.is_some() || split == TrainTest::Train {
            Some(column(headers, "emotion")?)
        } else {
            None
        };
        let usage = if combined.is_some() { Some(column(headers, "Usage")?) } else { None };
        let mut samples = Vec::new();
        for row in table.records() {
            let row = row.map_err(csv_error)?;
            if let Some(usage) = usage {
                let include = match split {
                    TrainTest::Train => field(&row, usage)? == "Training",
                    TrainTest::Test => matches!(field(&row, usage)?, "PublicTest" | "PrivateTest"),
                };
                if !include {
                    continue;
                }
            }
            let label =
                emotion.map(|index| parse_number::<i64>(field(&row, index)?)).transpose()?;
            let values = field(&row, pixels)?
                .split_whitespace()
                .map(parse_number::<u8>)
                .collect::<Result<Vec<_>>>()?;
            if values.len() != 48 * 48 || label.is_some_and(|label| !(0..7).contains(&label)) {
                return Err(invalid("invalid FER2013 sample"));
            }
            samples.push((values, label));
        }
        Ok(Self { samples })
    }
}

impl Dataset for Fer2013 {
    type Sample = (Tensor, Option<i64>);

    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let (pixels, label) = self.samples.as_slice().get(index).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "FER2013 index out of bounds")
        })?;
        Ok((Tensor::f_from_slice(pixels)?.f_reshape([1, 48, 48])?, *label))
    }
}

pub fn flowers102(root: impl AsRef<Path>, split: TrainValTest) -> Result<ImageFolder> {
    let root = root.as_ref().join("flowers-102");
    let splits = mat::read(&root.join("setid.mat"))?;
    let labels = mat::read(&root.join("imagelabels.mat"))?;
    let ids = mat::field(
        &splits,
        match split {
            TrainValTest::Train => "trnid",
            TrainValTest::Val => "valid",
            TrainValTest::Test => "tstid",
        },
    )?
    .integers()?;
    let labels = mat::field(&labels, "labels")?.integers()?;
    let mut samples = Vec::with_capacity(ids.len());
    for id in ids {
        if id <= 0 {
            return Err(invalid("Flowers102 image IDs must be positive"));
        }
        let label = labels
            .as_slice()
            .get((id - 1) as usize)
            .copied()
            .filter(|label| (1..=102).contains(label))
            .ok_or_else(|| invalid("invalid Flowers102 label"))?;
        samples.push(sample(root.join(format!("jpg/image_{id:05}.jpg")), label - 1));
    }
    ImageFolder::from_samples((1..=102).map(|id| id.to_string()).collect(), samples)
}

pub fn stanford_cars(root: impl AsRef<Path>, split: TrainTest) -> Result<ImageFolder> {
    let root = root.as_ref().join("stanford_cars");
    let annotations = match split {
        TrainTest::Train => "devkit/cars_train_annos.mat",
        TrainTest::Test => "cars_test_annos_withlabels.mat",
    };
    let values = mat::read(&root.join(annotations))?;
    let metadata = mat::read(&root.join("devkit/cars_meta.mat"))?;
    let classes = mat::field(&metadata, "class_names")?
        .cells()?
        .iter()
        .map(|name| name.string())
        .collect::<Result<Vec<_>>>()?;
    let mut samples = Vec::new();
    let images = root.join(format!("cars_{}", split.name()));
    for annotation in mat::field(&values, "annotations")?.structs()? {
        let filename = mat::field(annotation, "fname")?.string()?;
        let label = mat::field(annotation, "class")?.integers()?;
        if !matches!(label.as_slice(), [id] if *id > 0) {
            return Err(invalid("expected one positive Stanford Cars category"));
        }
        samples.push(sample(images.join(safe_relative(&filename)?), label[0] - 1));
    }
    ImageFolder::from_samples(classes, samples)
}

/// Caltech101 with category IDs and object contours in their original matrix shape.
pub struct Caltech101Contours {
    base: PathBuf,
    images: ImageFolder,
}

impl Caltech101Contours {
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref();
        Ok(Self { base: root.join("caltech101/Annotations"), images: caltech101(root)? })
    }

    pub fn classes(&self) -> &[String] {
        self.images.classes()
    }
}

impl Dataset for Caltech101Contours {
    type Sample = (Tensor, (i64, Tensor));

    fn len(&self) -> usize {
        self.images.len()
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        let (image, target) = self.images.get(index)?;
        let category = match self.images.classes()[target as usize].as_str() {
            "Faces" => "Faces_2",
            "Faces_easy" => "Faces_3",
            "Motorbikes" => "Motorbikes_16",
            "airplanes" => "Airplanes_Side_2",
            category => category,
        };
        let path = &self.images.samples()[index].path;
        let id = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| stem.strip_prefix("image_"))
            .ok_or_else(|| invalid("invalid Caltech101 image name"))?;
        let metadata = mat::read(&self.base.join(category).join(format!("annotation_{id}.mat")))?;
        let contour = mat::field(&metadata, "obj_contour")?;
        let &[rows, columns] = contour.dims.as_slice() else {
            return Err(invalid("Caltech101 contour must be a matrix"));
        };
        let contour = Tensor::f_from_slice(&contour.floats()?)?
            .f_reshape([columns as i64, rows as i64])?
            .f_transpose(0, 1)?;
        Ok((image, (target, contour)))
    }
}

/// PatchCamelyon patches read by index from the official pair of HDF5 files.
#[cfg(feature = "datasets-hdf5")]
pub struct Pcam {
    images: hdf5_pure::Dataset,
    labels: hdf5_pure::Dataset,
    len: usize,
    height: i64,
    width: i64,
}

#[cfg(feature = "datasets-hdf5")]
impl Pcam {
    pub fn open(root: impl AsRef<Path>, split: TrainValTest) -> Result<Self> {
        let root = root.as_ref().join("pcam");
        let split = match split {
            TrainValTest::Val => "valid",
            _ => split.name(),
        };
        let open = |field: &str| {
            let path = root.join(format!("camelyonpatch_level_2_split_{split}_{field}.h5"));
            let result = hdf5_pure::File::open(&path).and_then(|file| file.dataset(field));
            result.map_err(|error| invalid(format!("{}: {error}", path.display())))
        };
        let images = open("x")?;
        let labels = open("y")?;
        let image_shape = images.shape().map_err(hdf5_error)?;
        let [len, height, width, 3] = image_shape.as_slice() else {
            return Err(invalid("PCAM x must have shape [N, height, width, 3]"));
        };
        let label_shape = labels.shape().map_err(hdf5_error)?;
        if label_shape != [*len, 1, 1, 1] || *height == 0 || *width == 0 {
            return Err(invalid("invalid PCAM image or label dimensions"));
        }
        Ok(Self {
            images,
            labels,
            len: usize::try_from(*len).map_err(|_| invalid("PCAM sample count overflow"))?,
            height: i64::try_from(*height).map_err(|_| invalid("PCAM height overflow"))?,
            width: i64::try_from(*width).map_err(|_| invalid("PCAM width overflow"))?,
        })
    }
}

#[cfg(feature = "datasets-hdf5")]
fn hdf5_error(error: hdf5_pure::Error) -> RthError {
    invalid(error.to_string())
}

#[cfg(feature = "datasets-hdf5")]
impl Dataset for Pcam {
    type Sample = (Tensor, i64);

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        if index >= self.len {
            return Err(
                io::Error::new(io::ErrorKind::InvalidInput, "PCAM index out of bounds").into()
            );
        }
        let image = self.images.read_u8_rows(index as u64, 1).map_err(hdf5_error)?;
        let labels = self.labels.read_i64_rows(index as u64, 1).map_err(hdf5_error)?;
        let [target @ (0 | 1)] = labels.as_slice() else {
            return Err(invalid("PCAM labels must be binary"));
        };
        let image = Tensor::f_from_slice(&image)?
            .f_reshape([self.height, self.width, 3])?
            .f_permute([2, 0, 1])?
            .f_contiguous()?;
        Ok((image, *target))
    }
}
