use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use rth_vision::datasets::{
    cifar::{Cifar100, Cifar100Target},
    classification::{self, TrainTest},
    data::Dataset,
    folder::{DatasetFolder, ImageFolder},
    imagenet::{self, ImageNetSplit},
};

struct Root(PathBuf);

impl Root {
    fn new() -> io::Result<Self> {
        static SEQUENCE: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("rth-folder-tests-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error),
            }
        }
    }

    fn write(&self, path: &str, bytes: impl AsRef<[u8]>) -> io::Result<()> {
        let path = self.0.join(path);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, bytes)
    }
}

impl Drop for Root {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn folder_indexes_recursively_and_defers_the_custom_loader() -> rth::Result<()> {
    let root = Root::new()?;
    root.write("zebra/sample.TXT", b"zebra")?;
    root.write("ant/nested/sample.txt", b"ant")?;
    root.write("ant/ignored.png", b"unused")?;
    let read = |path: &Path| Ok(fs::read_to_string(path)?);
    let dataset = DatasetFolder::new(&root.0, &[".txt"], read)?
        .with_transform(|value| Ok(value.to_uppercase()))
        .with_target_transform(|target| Ok(target + 10));
    assert_eq!(dataset.classes(), &["ant", "zebra"]);
    assert_eq!(dataset.len(), 2);
    assert_eq!(dataset.get(0)?, ("ANT".to_owned(), 10));
    fs::write(root.0.join("zebra/sample.TXT"), b"edited")?;
    assert_eq!(dataset.get(1)?, ("EDITED".to_owned(), 11));
    assert!(dataset.get(2).is_err());
    Ok(())
}

#[test]
fn image_folder_decodes_on_access_and_keeps_empty_classes_when_requested() -> rth::Result<()> {
    let root = Root::new()?;
    fs::create_dir(root.0.join("empty"))?;
    root.write("filled/pixels.ppm", b"P6\n1 1\n255\n\xff\x00\x7f")?;
    assert!(ImageFolder::new(&root.0).is_err());
    let dataset = ImageFolder::with_filter(
        &root.0,
        |path| path.extension().is_some_and(|ext| ext == "ppm"),
        true,
    )?;
    let (image, target) = dataset.get(0)?;
    assert_eq!(dataset.classes(), &["empty", "filled"]);
    assert_eq!(image.size(), [3, 1, 1]);
    assert_eq!(target, 1);
    assert_eq!(image.int64_value(&[2, 0, 0]), 127);
    Ok(())
}

#[test]
fn imagenet_reuses_sorted_synset_ids_across_extracted_splits() -> rth::Result<()> {
    let root = Root::new()?;
    root.write("train/n00002/content.jpg", b"indexed without decoding")?;
    root.write("train/n00001/content.jpg", b"indexed without decoding")?;
    root.write("val/n00002/content.jpg", b"indexed without decoding")?;
    let train = imagenet::open(&root.0, ImageNetSplit::Train)?;
    let val = imagenet::open(&root.0, ImageNetSplit::Val)?;
    assert_eq!(train.classes(), &["n00001", "n00002"]);
    assert_eq!(train.class_to_idx(), val.class_to_idx());
    assert_eq!(train.samples()[1].target, val.samples()[0].target);
    assert!(val.get(0).is_err());
    Ok(())
}

#[test]
fn food101_uses_metadata_targets_and_rejects_a_path_escape() -> rth::Result<()> {
    let root = Root::new()?;
    root.write("food-101/meta/train.json", br#"{"zebra":["zebra/1"],"ant":["ant/1"]}"#)?;
    let data = classification::food101(&root.0, TrainTest::Train)?;
    assert_eq!(data.classes(), &["ant", "zebra"]);
    assert_eq!(data.samples()[0].target, 0);
    assert!(data.samples()[0].path.ends_with("images/ant/1.jpg"));
    root.write("food-101/meta/test.json", br#"{"zebra":["../1"]}"#)?;
    assert!(classification::food101(&root.0, TrainTest::Test).is_err());
    Ok(())
}

#[test]
fn cifar100_reads_both_label_fields_and_planar_pixels() -> rth::Result<()> {
    let root = Root::new()?;
    let mut sample = [0; 2 + 3 * 32 * 32];
    sample[0] = 6;
    sample[1] = 38;
    sample[2 + 32 * 32] = 255;
    root.write("cifar-100-binary/train.bin", sample)?;
    for (file, count) in [("fine_label_names.txt", 100), ("coarse_label_names.txt", 20)] {
        let labels = (0..count).map(|index| format!("label_{index}\n")).collect::<String>();
        root.write(&format!("cifar-100-binary/{file}"), labels)?;
    }
    for (target, label) in [(Cifar100Target::Fine, 38), (Cifar100Target::Coarse, 6)] {
        let dataset = Cifar100::open(&root.0, TrainTest::Train, target)?;
        assert_eq!(dataset.len(), 1);
        let (image, actual) = dataset.get(0)?;
        assert_eq!(image.size(), [3, 32, 32]);
        assert_eq!(image.int64_value(&[1, 0, 0]), 255);
        assert_eq!(actual, label);
    }
    Ok(())
}

#[cfg(feature = "datasets-hdf5")]
#[test]
fn pcam_reads_one_patch_from_chunked_compressed_hdf5() -> rth::Result<()> {
    use hdf5_pure::{DeflateLevel, FileBuilder};
    use rth_vision::datasets::classification::{Pcam, TrainValTest};

    let root = Root::new()?;
    let dataset_root = root.0.join("pcam");
    fs::create_dir(&dataset_root)?;
    let mut images = FileBuilder::new();
    images
        .create_dataset("x")
        .with_u8_data(&[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        .with_shape(&[2, 1, 2, 3])
        .with_chunks(&[1, 1, 2, 3])
        .with_deflate(DeflateLevel::Six);
    images.write(dataset_root.join("camelyonpatch_level_2_split_valid_x.h5")).unwrap();
    let mut labels = FileBuilder::new();
    labels
        .create_dataset("y")
        .with_u8_data(&[0, 1])
        .with_shape(&[2, 1, 1, 1])
        .with_chunks(&[1, 1, 1, 1])
        .with_deflate(DeflateLevel::Six);
    labels.write(dataset_root.join("camelyonpatch_level_2_split_valid_y.h5")).unwrap();
    let dataset = Pcam::open(&root.0, TrainValTest::Val)?;
    let (image, target) = dataset.get(1)?;
    assert_eq!(dataset.len(), 2);
    assert_eq!(image.size(), [3, 1, 2]);
    assert_eq!(image.int64_value(&[2, 0, 1]), 11);
    assert_eq!(target, 1);
    assert!(dataset.get(2).is_err());
    Ok(())
}

#[test]
fn flowers102_reads_compressed_matlab_split_and_label_arrays() -> rth::Result<()> {
    use rth_vision::datasets::classification::TrainValTest;
    use std::io::Write;

    fn element(kind: u32, bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend(kind.to_le_bytes());
        out.extend((bytes.len() as u32).to_le_bytes());
        out.extend(bytes);
        if kind != 15 {
            out.resize(out.len().next_multiple_of(8), 0);
        }
        out
    }

    fn matlab_file(name: &str, values: &[u8]) -> io::Result<Vec<u8>> {
        let mut out = vec![0; 128];
        out[124..].copy_from_slice(&[0, 1, b'I', b'M']);
        let mut matrix = element(6, &[9, 0, 0, 0, 0, 0, 0, 0]);
        matrix.extend(element(5, &[1, 0, 0, 0, values.len() as u8, 0, 0, 0]));
        matrix.extend(element(1, name.as_bytes()));
        matrix.extend(element(2, values));
        let mut compressed =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        compressed.write_all(&element(14, &matrix))?;
        out.extend(element(15, &compressed.finish()?));
        Ok(out)
    }

    let root = Root::new()?;
    root.write("flowers-102/setid.mat", matlab_file("valid", &[3, 1])?)?;
    root.write("flowers-102/imagelabels.mat", matlab_file("labels", &[1, 12, 102])?)?;
    let dataset = classification::flowers102(&root.0, TrainValTest::Val)?;
    assert_eq!(dataset.len(), 2);
    assert!(dataset.samples()[0].path.ends_with("image_00003.jpg"));
    assert_eq!(dataset.samples()[0].target, 101);
    assert_eq!(dataset.samples()[1].target, 0);
    Ok(())
}

#[test]
fn oxford_pet_loads_palette_trimap_and_labels_in_requested_order() -> rth::Result<()> {
    use rth_vision::datasets::classification::{
        OxfordIiitPet, PetAnnotation, PetAnnotationValue, PetSplit,
    };
    let root = Root::new()?;
    root.write("oxford-iiit-pet/annotations/trainval.txt", b"Abyssinian_1 1 1 1\n")?;
    root.write(
        "oxford-iiit-pet/images/Abyssinian_1.jpg",
        b"P6\n3 1\n255\n\x00\x01\x02\x03\x04\x05\x06\x07\x08",
    )?;
    let mut png = Vec::new();
    let mut encoder = png::Encoder::new(&mut png, 3, 1);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_palette(vec![0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255]);
    {
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(&[1, 2, 3]).unwrap();
    }
    root.write("oxford-iiit-pet/annotations/trimaps/Abyssinian_1.png", png)?;
    let data = OxfordIiitPet::open(
        &root.0,
        PetSplit::TrainVal,
        &[PetAnnotation::Segmentation, PetAnnotation::Category, PetAnnotation::BinaryCategory],
    )?;
    let (image, labels) = data.get(0)?;
    assert_eq!(image.size(), [3, 1, 3]);
    match labels.as_slice() {
        [
            PetAnnotationValue::Segmentation(mask),
            PetAnnotationValue::Category(0),
            PetAnnotationValue::BinaryCategory(0),
        ] => {
            assert_eq!(mask.size(), [1, 3]);
            for (column, id) in [1, 2, 3].into_iter().enumerate() {
                assert_eq!(mask.int64_value(&[0, column as i64]), id);
            }
        }
        _ => panic!("unexpected Oxford-IIIT Pet labels"),
    }
    Ok(())
}

#[test]
fn inaturalist_returns_multiple_ranks_in_requested_order() -> rth::Result<()> {
    use rth_vision::datasets::classification::{
        Inaturalist, InaturalistTarget, InaturalistVersion,
    };
    let root = Root::new()?;
    root.write(
        "2021_train/00000_Animalia_Chordata_Aves_Passeriformes_Corvidae_Corvus_corax/a.ppm",
        b"P6\n1 1\n255\n\x00\x01\x02",
    )?;
    root.write(
        "2021_train/00001_Animalia_Chordata_Aves_Passeriformes_Corvidae_Corvus_corone/b.ppm",
        b"P6\n1 1\n255\n\x03\x04\x05",
    )?;
    let dataset = Inaturalist::open(
        &root.0,
        InaturalistVersion::Train2021,
        &[InaturalistTarget::Full, InaturalistTarget::Genus, InaturalistTarget::Class],
    )?;
    assert_eq!(dataset.classes()[1], ["Corvus"]);
    assert_eq!(dataset.classes()[2], ["Aves"]);
    let (image, classes) = dataset.get(1)?;
    assert_eq!(image.size(), [3, 1, 1]);
    assert_eq!(classes, [1, 0, 0]);
    Ok(())
}

#[test]
fn imagenet_try_top_returns_invalid_predictions_as_errors() -> rth::Result<()> {
    let scores = rth::Tensor::f_zeros([1, 1000], (rth::Kind::Float, rth::Device::Cpu))?;
    assert_eq!(imagenet::try_top(&scores, 3)?.len(), 3);
    assert!(imagenet::try_top(&scores, 1001).is_err());
    let invalid = scores.f_reshape([2, 500])?;
    assert!(matches!(imagenet::try_top(&invalid, 3), Err(rth::RthError::Shape(_))));
    Ok(())
}
