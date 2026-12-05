use std::fs::{self, File};
use std::io::Write;

use flate2::{Compression, write::GzEncoder};
use rth::{Kind, Result};
use rth_vision::datasets::{
    data::{DataLoader, Dataset, DatasetExt, collate_vec},
    digits::{DigitDataset, EmnistSubset, MnistVariant, Omniglot, QmnistSubset, Split},
    fake_data::FakeData,
    mnist,
    resources::{Checksum, check_integrity, extract_archive},
};

fn write_idx(path: &std::path::Path, magic: u32, shape: &[u32], values: &[u8]) -> Result<()> {
    let mut writer = GzEncoder::new(File::create(path)?, Compression::default());
    writer.write_all(&magic.to_be_bytes())?;
    for size in shape {
        writer.write_all(&size.to_be_bytes())?;
    }
    writer.write_all(values)?;
    writer.finish()?;
    Ok(())
}

#[test]
fn indexed_mnist_and_emnist_read_selected_split() -> Result<()> {
    let root = tempfile::tempdir()?;
    let raw = root.path().join("MNIST/raw");
    fs::create_dir_all(&raw)?;
    write_idx(&raw.join("t10k-images-idx3-ubyte.gz"), 2051, &[2, 1, 2], &[1, 2, 3, 4])?;
    write_idx(&raw.join("t10k-labels-idx1-ubyte.gz"), 2049, &[2], &[7, 8])?;
    let digits = mnist::load_split(root.path(), Split::Test, false)?;
    let (image, label) = digits.get(1)?;
    assert_eq!(digits.len(), 2);
    assert_eq!(image.size(), [1, 1, 2]);
    assert_eq!(Vec::<u8>::try_from(image.f_view([-1])?)?, [3, 4]);
    assert_eq!(label.int64_value(&[]), 8);
    assert!(digits.get(2).is_err());

    let emnist = root.path().join("EMNIST/raw/gzip");
    fs::create_dir_all(&emnist)?;
    write_idx(&emnist.join("emnist-letters-train-images-idx3-ubyte.gz"), 2051, &[1, 1, 1], &[42])?;
    write_idx(&emnist.join("emnist-letters-train-labels-idx1-ubyte.gz"), 2049, &[1], &[26])?;
    let letters = DigitDataset::emnist(root.path(), EmnistSubset::Letters, Split::Train, false)?;
    assert_eq!(letters.get(0)?.1.int64_value(&[]), 26);
    assert!(DigitDataset::mnist(root.path(), MnistVariant::Fashion, Split::Test, false).is_err());
    Ok(())
}

#[test]
fn qmnist_supports_scalar_and_full_labels() -> Result<()> {
    let root = tempfile::tempdir()?;
    let values: Vec<_> = [6i32, 21, 4, 32].into_iter().flat_map(i32::to_be_bytes).collect();
    write_idx(&root.path().join("qmnist-test-images-idx3-ubyte.gz"), 2051, &[2, 1, 1], &[5, 6])?;
    write_idx(&root.path().join("qmnist-test-labels-idx2-int.gz"), 3074, &[2, 2], &values)?;
    let dataset = DigitDataset::qmnist(root.path(), QmnistSubset::Test10k, false, false)?;
    assert_eq!(Vec::<i64>::try_from(dataset.get(1)?.1)?, [4, 32]);
    let dataset = DigitDataset::qmnist(root.path(), QmnistSubset::Test, true, false)?;
    assert_eq!(dataset.get(0)?.1.int64_value(&[]), 6);
    Ok(())
}

#[test]
fn fake_data_is_repeatable_across_workers_and_maps_targets() -> Result<()> {
    let dataset = FakeData::new(4, [3, 5, 7], 2, 42)?;
    let (image, label) = dataset.get(2)?;
    let (repeated, _) = dataset.get(2)?;
    assert_eq!(
        Vec::<u8>::try_from(image.f_view([-1])?)?,
        Vec::<u8>::try_from(repeated.f_view([-1])?)?
    );

    let mapped = dataset.map_pair(|sample| sample.f_to_kind(Kind::Float), |target| Ok(target + 10));
    let loader = DataLoader::new(mapped, 4, collate_vec)?.num_workers(2);
    let batch = loader.iter()?.next().unwrap()?;
    assert_eq!(batch[2].0.kind(), Kind::Float);
    assert_eq!(batch[2].1, label + 10);
    Ok(())
}

#[test]
fn nested_omniglot_classes_are_sorted_and_grayscale() -> Result<()> {
    let root = tempfile::tempdir()?;
    for class in ["b/character02", "a/character99"] {
        let path = root.path().join("omniglot-py/images_background").join(class);
        fs::create_dir_all(&path)?;
        image::GrayImage::from_pixel(1, 2, image::Luma([12]))
            .save(path.join("example.png"))
            .map_err(std::io::Error::other)?;
    }
    let omniglot = Omniglot::new(root.path(), true, false)?;
    assert_eq!(omniglot.classes()[0], std::path::Path::new("a/character99"));
    assert_eq!(omniglot.get(0)?.0.size(), [1, 2, 1]);
    assert_eq!(omniglot.get(1)?.1, 1);
    Ok(())
}

#[test]
fn resource_checksums_and_gzip_extraction() -> Result<()> {
    let root = tempfile::tempdir()?;
    let compressed = root.path().join("sample.txt.gz");
    let mut writer = GzEncoder::new(File::create(&compressed)?, Compression::default());
    writer.write_all(b"hello")?;
    writer.finish()?;
    let outdir = root.path().join("extracted");
    extract_archive(&compressed, &outdir)?;
    let extracted = outdir.join("sample.txt");
    assert!(check_integrity(&extracted, Checksum::Md5("5d41402abc4b2a76b9719d911017c592"))?);
    assert!(check_integrity(
        &extracted,
        Checksum::Sha256("2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")
    )?);
    assert!(!check_integrity(extracted, Checksum::Md5("d41d8cd98f00b204e9800998ecf8427e"))?);
    Ok(())
}

#[test]
fn usps_and_semeion_validate_pixel_and_label_layout() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("usps.t.bz2");
    let mut writer =
        bzip2::write::BzEncoder::new(File::create(path)?, bzip2::Compression::default());
    writer.write_all(b"9 1:-1.0 2:1.0\n")?;
    writer.finish()?;
    let usps = DigitDataset::usps(root.path(), Split::Test, false)?;
    let (image, label) = usps.get(0)?;
    assert_eq!(image.size(), [1, 16, 16]);
    assert_eq!(image.int64_value(&[0, 0, 0]), 0);
    assert_eq!(image.int64_value(&[0, 0, 1]), 255);
    assert_eq!(label.int64_value(&[]), 8);

    let path = root.path().join("semeion.data");
    let pixels: Vec<_> = (0..256).map(|i| if i % 2 == 0 { "0.0" } else { "1.0" }).collect();
    fs::write(path, format!("{} 0 0 0 0 1 0 0 0 0 0\n", pixels.join(" ")))?;
    let semeion = DigitDataset::semeion(root.path(), false)?;
    assert_eq!(semeion.get(0)?.1.int64_value(&[]), 4);
    Ok(())
}

#[test]
fn fake_data_matches_torchvision_reference_seed() -> Result<()> {
    let dataset = FakeData::new(4, [1, 2, 3], 10, 42)?;
    let (image, label) = dataset.get(2)?;
    assert_eq!(Vec::<u8>::try_from(image.f_view([-1])?)?, [15, 157, 215, 32, 19, 213]);
    assert_eq!(label, 5);
    Ok(())
}

#[test]
fn svhn_preserves_matlab_image_axes_and_remaps_zero() -> Result<()> {
    use rth_vision::datasets::digits::SvhnSplit;

    fn element(kind: u32, bytes: &[u8]) -> Vec<u8> {
        let mut result = Vec::new();
        result.extend(kind.to_le_bytes());
        result.extend((bytes.len() as u32).to_le_bytes());
        result.extend(bytes);
        result.resize(result.len().next_multiple_of(8), 0);
        result
    }

    fn array(name: &[u8], shape: &[u32], values: &[u8]) -> Vec<u8> {
        let flags = element(6, &[9, 0, 0, 0, 0, 0, 0, 0]); // mxUINT8
        let shape_bytes: Vec<_> = shape.iter().flat_map(|dim| dim.to_le_bytes()).collect();
        let mut array = flags;
        array.extend(element(5, &shape_bytes));
        array.extend(element(1, name));
        array.extend(element(2, values));
        element(14, &array)
    }

    let root = tempfile::tempdir()?;
    let mut pixels = vec![0u8; 32 * 32 * 3];
    pixels[1 + 2 * 32 + 32 * 32] = 71;
    let mut mat = vec![0u8; 128];
    mat[125..].copy_from_slice(b"\x01IM");
    mat.extend(array(b"X", &[32, 32, 3, 1], &pixels));
    mat.extend(array(b"y", &[1, 1], &[10]));
    fs::write(root.path().join("test_32x32.mat"), mat)?;
    let dataset = DigitDataset::svhn(root.path(), SvhnSplit::Test, false)?;
    let (image, label) = dataset.get(0)?;
    assert_eq!(image.size(), [3, 32, 32]);
    assert_eq!(image.int64_value(&[1, 1, 2]), 71);
    assert_eq!(image.int64_value(&[1, 2, 1]), 0);
    assert_eq!(label.int64_value(&[]), 0);
    Ok(())
}

#[test]
fn downloads_are_checked_before_publication() -> Result<()> {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::thread;

    use rth_vision::datasets::resources::download_url;

    let listener = TcpListener::bind("127.0.0.1:0")?;
    let url = format!("http://{}/fixture", listener.local_addr()?);
    let server = thread::spawn(move || -> std::io::Result<()> {
        for body in [b"hello", b"wrong"] {
            let (mut stream, _) = listener.accept()?;
            let mut lines = BufReader::new(&mut stream);
            let mut line = String::new();
            loop {
                line.clear();
                if lines.read_line(&mut line)? == 0 || line == "\r\n" {
                    break;
                }
            }
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nConnection: close\r\n\r\n")?;
            stream.write_all(body)?;
        }
        Ok(())
    });
    let root = tempfile::tempdir()?;
    let good = root.path().join("good");
    let bad = root.path().join("bad");
    let hash = Some(Checksum::Md5("5d41402abc4b2a76b9719d911017c592"));
    download_url(&url, &good, hash)?;
    download_url(&url, &good, hash)?;
    assert!(download_url(&url, &bad, hash).is_err());
    server.join().unwrap()?;
    assert_eq!(fs::read(&good)?, b"hello");
    assert!(!bad.exists());
    Ok(())
}

#[test]
fn extracts_zip_and_tar_archives() -> Result<()> {
    let root = tempfile::tempdir()?;
    let zip_path = root.path().join("fixture.zip");
    let tar_path = root.path().join("fixture.tar");
    let bytes = b"fixture archive";
    let mut zip = zip::ZipWriter::new(File::create(&zip_path)?);
    zip.start_file("nested/example.txt", zip::write::SimpleFileOptions::default())?;
    zip.write_all(bytes)?;
    zip.finish()?;

    let mut tar = tar::Builder::new(File::create(&tar_path)?);
    let mut header = tar::Header::new_gnu();
    header.set_mode(0o644);
    header.set_size(bytes.len() as u64);
    tar.append_data(&mut header, "nested/example.txt", bytes.as_slice())?;
    tar.finish()?;

    for path in [zip_path, tar_path] {
        let destination = root.path().join(path.extension().unwrap());
        extract_archive(path, &destination)?;
        assert_eq!(fs::read(destination.join("nested/example.txt"))?, bytes);
    }
    Ok(())
}

#[test]
fn legacy_mnist_reports_overflow_and_truncated_payload() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let images = directory.path().join("train-images-idx3-ubyte");
    for (dimensions, expected) in [
        ([u32::MAX, u32::MAX, u32::MAX], std::io::ErrorKind::InvalidData),
        ([1, 2, 2], std::io::ErrorKind::UnexpectedEof),
    ] {
        let bytes: Vec<_> =
            [2051].into_iter().chain(dimensions).flat_map(u32::to_be_bytes).collect();
        std::fs::write(&images, bytes)?;
        let err = rth_vision::datasets::mnist::load_dir(directory.path()).unwrap_err();
        assert_eq!(err.kind(), expected);
        assert!(err.to_string().contains("train-images-idx3-ubyte"));
    }
    Ok(())
}
