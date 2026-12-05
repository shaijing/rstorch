use std::path::PathBuf;

use rth::Kind;
use rth_vision::datasets::{
    cifar::{self, Cifar100, Cifar100Target},
    classification::{self, ImagenetteSize, TrainTest},
    data::Dataset,
    imagenet::ImageNetSplit,
    official::OfficialDataset,
};

fn archives() -> PathBuf {
    std::env::var_os("RTH_VISION_ARCHIVES").expect("set RTH_VISION_ARCHIVES").into()
}

#[test]
#[ignore = "requires the complete official CIFAR-10 Python archive in RTH_VISION_ARCHIVES"]
fn cifar10_python_archive() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    OfficialDataset::Cifar10Python.prepare(root.path(), archives())?;
    let dataset = cifar::load_dir(root.path())?;
    assert_eq!(dataset.train_images.size(), [50_000, 3, 32, 32]);
    assert_eq!(dataset.test_images.size(), [10_000, 3, 32, 32]);
    assert_eq!(dataset.train_images.kind(), Kind::Float);
    // First and last labels and RGB pixels from torchvision's local CIFAR loader.
    for (images, labels, index, expected_label, rgb) in [
        (&dataset.train_images, &dataset.train_labels, 0, 6, [59, 62, 63]),
        (&dataset.train_images, &dataset.train_labels, 49_999, 1, [229, 229, 239]),
        (&dataset.test_images, &dataset.test_labels, 0, 3, [158, 112, 49]),
        (&dataset.test_images, &dataset.test_labels, 9_999, 7, [73, 78, 75]),
    ] {
        assert_eq!(labels.int64_value(&[index]), expected_label);
        for (channel, expected) in rgb.into_iter().enumerate() {
            let actual = images.double_value(&[index, channel as i64, 0, 0]);
            assert!((actual - f64::from(expected) / 255.0).abs() < 1e-6);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the complete official CIFAR-100 Python archive in RTH_VISION_ARCHIVES"]
fn cifar100_python_archive() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    OfficialDataset::Cifar100Python.prepare(root.path(), archives())?;
    for (split, count) in [(TrainTest::Train, 50_000), (TrainTest::Test, 10_000)] {
        for (target, classes, first_class) in
            [(Cifar100Target::Fine, 100, "apple"), (Cifar100Target::Coarse, 20, "aquatic_mammals")]
        {
            let dataset = Cifar100::open(root.path(), split, target)?;
            assert_eq!(dataset.len(), count);
            assert_eq!(dataset.classes().len(), classes);
            assert_eq!(dataset.classes()[0], first_class);
            let (image, label) = dataset.get(count - 1)?;
            assert_eq!(image.size(), [3, 32, 32]);
            assert_eq!(image.kind(), Kind::Uint8);
            assert!((0..classes as i64).contains(&label));
            if target == Cifar100Target::Fine {
                let (expected_label, rgb) = match split {
                    TrainTest::Train => (73, [31, 67, 122]),
                    TrainTest::Test => (70, [246, 246, 242]),
                };
                assert_eq!(label, expected_label);
                for (channel, expected) in rgb.into_iter().enumerate() {
                    assert_eq!(image.int64_value(&[channel as i64, 0, 0]), expected);
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires both complete official CIFAR-100 formats in RTH_VISION_ARCHIVES"]
fn cifar100_binary_matches_python() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    OfficialDataset::Cifar100Binary.prepare(root.path(), archives())?;
    OfficialDataset::Cifar100Python.prepare(root.path(), archives())?;
    for split in [TrainTest::Train, TrainTest::Test] {
        for target in [Cifar100Target::Fine, Cifar100Target::Coarse] {
            let binary = Cifar100::open(root.path().join("cifar-100-binary"), split, target)?;
            let python = Cifar100::open_python(root.path(), split, target)?;
            assert_eq!(binary.classes(), python.classes());
            assert_eq!(binary.len(), python.len());
            for index in [0, 1, binary.len() / 2, binary.len() - 1] {
                let (binary_image, binary_label) = binary.get(index)?;
                let (python_image, python_label) = python.get(index)?;
                assert_eq!(binary_label, python_label);
                assert!(binary_image.f_equal(&python_image)?);
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the complete official Imagenette 160px archive in RTH_VISION_ARCHIVES"]
fn imagenette_archive() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let size = ImagenetteSize::Px160;
    OfficialDataset::Imagenette(size).prepare(root.path(), archives())?;
    for (split, count) in [(ImageNetSplit::Train, 9469), (ImageNetSplit::Val, 3925)] {
        let dataset = classification::imagenette(root.path(), split, size)?;
        assert_eq!(dataset.len(), count);
        assert_eq!(dataset.classes().len(), 10);
        assert_eq!(dataset.get(0)?.0.size()[0], 3);
    }
    Ok(())
}

#[test]
#[ignore = "downloads the official GTSRB test ZIPs unless RTH_VISION_ARCHIVES is set"]
fn gtsrb_test_archives() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    let release = OfficialDataset::Gtsrb(TrainTest::Test);
    match std::env::var_os("RTH_VISION_ARCHIVES") {
        Some(path) => release.prepare(root.path(), PathBuf::from(path))?,
        None => release.download(root.path())?,
    }
    let dataset = classification::gtsrb(root.path(), TrainTest::Test)?;
    assert_eq!(dataset.len(), 12_630);
    assert_eq!(dataset.classes().len(), 43);
    assert_eq!(dataset.get(0)?.0.size()[0], 3);
    Ok(())
}

#[test]
#[ignore = "requires the complete official RenderedSST2 archive in RTH_VISION_ARCHIVES"]
fn rendered_sst2_archive() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    OfficialDataset::RenderedSst2.prepare(root.path(), archives())?;
    for (split, count) in [("train", 6920), ("val", 872), ("test", 1821)] {
        let dataset = rth_vision::datasets::annotated::rendered_sst2(root.path(), split)?;
        assert_eq!(dataset.len(), count);
        assert_eq!(dataset.get(0)?.0.size()[0], 3);
    }
    Ok(())
}

#[test]
#[ignore = "requires the complete official ImageNet train/val archives and devkit"]
fn imagenet_image_archives() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    for (split, count) in [(ImageNetSplit::Train, 1_281_167), (ImageNetSplit::Val, 50_000)] {
        rth_vision::datasets::imagenet::prepare_archives(root.path(), archives(), split)?;
        let dataset = rth_vision::datasets::imagenet::open(root.path(), split)?;
        assert_eq!(dataset.len(), count);
        assert_eq!(dataset.classes().len(), 1000);
        assert_eq!(dataset.get(0)?.0.size()[0], 3);
    }
    Ok(())
}

#[test]
#[ignore = "requires the complete official Caltech101 ZIP in RTH_VISION_ARCHIVES"]
fn caltech101_nested_archives() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    OfficialDataset::Caltech101.prepare(root.path(), archives())?;
    let dataset = classification::Caltech101Contours::open(root.path())?;
    assert_eq!(dataset.len(), 8677);
    assert_eq!(dataset.classes().len(), 101);
    let (image, (_, contour)) = dataset.get(0)?;
    assert_eq!(image.size()[0], 3);
    assert_eq!(contour.size()[0], 2);
    Ok(())
}

#[test]
#[ignore = "requires the complete official VOC 2007 test TAR in RTH_VISION_ARCHIVES"]
fn voc2007_detection_archive() -> anyhow::Result<()> {
    use rth_vision::datasets::{annotated::voc_detection, official::VocRelease};

    let root = tempfile::tempdir()?;
    OfficialDataset::Voc(VocRelease::Test2007).prepare(root.path(), archives())?;
    let dataset = voc_detection(root.path(), 2007, "test")?;
    assert_eq!(dataset.len(), 4952);
    let (image, annotation) = dataset.get(0)?;
    assert_eq!(image.size()[0], 3);
    assert!(!annotation.objects.is_empty());
    Ok(())
}

#[test]
fn multipart_preparation_checks_all_inputs_before_extracting() -> anyhow::Result<()> {
    use std::io::Write;
    use std::path::Path;

    fn zip_file(path: &Path, member: &str) -> anyhow::Result<()> {
        let mut writer = zip::ZipWriter::new(std::fs::File::create(path)?);
        writer.start_file(member, zip::write::SimpleFileOptions::default())?;
        writer.write_all(b"fixture")?;
        writer.finish()?;
        Ok(())
    }

    let root = tempfile::tempdir()?;
    let input = tempfile::tempdir()?;
    let release = OfficialDataset::CityscapesFine;
    let names = release.archive_filenames();
    zip_file(&input.path().join(names[0]), "leftImg8bit/train/sample.png")?;
    assert!(release.prepare(root.path(), input.path()).is_err());
    assert!(!root.path().join("leftImg8bit").exists());
    zip_file(&input.path().join(names[1]), "gtFine/train/sample.png")?;
    release.prepare(root.path(), input.path())?;
    assert_eq!(std::fs::read(root.path().join("leftImg8bit/train/sample.png"))?, b"fixture");
    assert_eq!(std::fs::read(root.path().join("gtFine/train/sample.png"))?, b"fixture");
    Ok(())
}

#[test]
#[ignore = "requires the complete official CIFAR-10 binary archive in RTH_VISION_ARCHIVES"]
fn cifar10_binary_archive() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    OfficialDataset::Cifar10Binary.prepare(root.path(), archives())?;
    let dataset = cifar::load_dir(root.path())?;
    assert_eq!(dataset.train_images.size(), [50_000, 3, 32, 32]);
    assert_eq!(dataset.test_images.size(), [10_000, 3, 32, 32]);
    assert_eq!(dataset.train_labels.int64_value(&[0]), 6);
    assert_eq!(dataset.test_labels.int64_value(&[9999]), 7);
    assert!((dataset.train_images.double_value(&[0, 0, 0, 0]) - 59.0 / 255.0).abs() < 1e-6);
    Ok(())
}

#[test]
#[ignore = "requires the complete official EuroSAT RGB ZIP in RTH_VISION_ARCHIVES"]
fn eurosat_archive() -> anyhow::Result<()> {
    let root = tempfile::tempdir()?;
    OfficialDataset::EuroSat.prepare(root.path(), archives())?;
    let dataset = classification::eurosat(root.path())?;
    assert_eq!(dataset.len(), 27_000);
    assert_eq!(dataset.classes().len(), 10);
    assert_eq!(dataset.get(0)?.0.size(), [3, 64, 64]);
    Ok(())
}
