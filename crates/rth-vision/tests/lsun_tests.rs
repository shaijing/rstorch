#![cfg(feature = "lsun")]

use std::fs;
use std::io::{self, Cursor};
use std::path::Path;

use lmdb::{Environment, Transaction, WriteFlags};
use rth::Result;
use rth_vision::datasets::{
    data::{DataLoader, Dataset, collate_vec},
    lsun::{Lsun, LsunSplit},
};

fn write_database(path: &Path, entries: &[(&[u8], u8)]) -> Result<()> {
    fs::create_dir(path)?;
    let environment = Environment::new().open(path).map_err(io::Error::other)?;
    let database = environment.open_db(None).map_err(io::Error::other)?;
    let mut write = environment.begin_rw_txn().map_err(io::Error::other)?;
    for &(key, value) in entries {
        let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            1,
            2,
            image::Rgb([value, 0, 0]),
        ));
        let mut output = Cursor::new(Vec::new());
        image.write_to(&mut output, image::ImageOutputFormat::Png).map_err(io::Error::other)?;
        write
            .put(database, &key, &output.into_inner(), WriteFlags::empty())
            .map_err(io::Error::other)?;
    }
    write.commit().map_err(io::Error::other)?;
    Ok(())
}

#[test]
fn classes_index_lmdb_images_and_work_across_loader_threads() -> Result<()> {
    let root = tempfile::tempdir()?;
    write_database(&root.path().join("bedroom_train_lmdb"), &[(b"b", 20), (b"a", 10)])?;
    write_database(&root.path().join("kitchen_val_lmdb"), &[])?;
    write_database(&root.path().join("bridge_train_lmdb"), &[(b"a", 30)])?;
    let lsun = Lsun::with_classes(root.path(), ["bedroom_train", "kitchen_val", "bridge_train"])?;
    assert_eq!(lsun.classes(), ["bedroom_train", "kitchen_val", "bridge_train"]);
    assert_eq!(lsun.len(), 3);
    assert!(lsun.get(3).is_err());
    let loader = DataLoader::new(lsun, 1, collate_vec)?.num_workers(2);
    let mut rows = loader.iter()?;
    for (value, class) in [(10, 0), (20, 0), (30, 2)] {
        let row = rows.next().unwrap()?;
        assert_eq!(row[0].0.size(), [3, 2, 1]);
        assert_eq!(row[0].0.int64_value(&[0, 0, 0]), value);
        assert_eq!(row[0].1, class);
    }
    assert!(rows.next().is_none());
    Ok(())
}

#[test]
fn test_split_uses_the_test_database() -> Result<()> {
    let root = tempfile::tempdir()?;
    write_database(&root.path().join("test_lmdb"), &[(b"sample", 1)])?;
    let lsun = Lsun::new(root.path(), LsunSplit::Test)?;
    assert_eq!(lsun.classes(), ["test"]);
    assert_eq!(lsun.get(0)?.1, 0);
    Ok(())
}
