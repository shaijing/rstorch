use rth::{Kind, Tensor};

mod test_utils;
use test_utils::*;

struct TmpFile(std::path::PathBuf);

impl TmpFile {
    fn create(base: &str) -> TmpFile {
        let filename = std::env::temp_dir().join(format!(
            "rth-{}-{}-{:?}",
            base,
            std::process::id(),
            std::thread::current().id(),
        ));
        TmpFile(filename)
    }
}

impl std::convert::AsRef<std::path::Path> for TmpFile {
    fn as_ref(&self) -> &std::path::Path {
        self.0.as_path()
    }
}

impl Drop for TmpFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).unwrap()
    }
}

#[test]
fn save_and_load() {
    let tmp_file = TmpFile::create("save-and-load");
    let vec = [3.0, 1.0, 4.0, 1.0, 5.0].to_vec();
    let t1 = Tensor::from_slice(&vec);
    t1.save(&tmp_file).unwrap();
    let t2 = Tensor::load(&tmp_file).unwrap();
    assert_eq!(vec_f64_from(&t2), vec)
}

#[test]
fn save_to_stream_and_load() {
    let tmp_file = TmpFile::create("write-stream");
    let vec = [3.0, 1.0, 4.0, 1.0, 5.0].to_vec();
    let t1 = Tensor::from_slice(&vec);
    t1.save_to_stream(std::fs::File::create(&tmp_file).unwrap()).unwrap();
    let t2 = Tensor::load(&tmp_file).unwrap();
    assert_eq!(vec_f64_from(&t2), vec)
}

#[test]
fn save_and_load_from_stream() {
    let tmp_file = TmpFile::create("read-stream");
    let vec = [3.0, 1.0, 4.0, 1.0, 5.0].to_vec();
    let t1 = Tensor::from_slice(&vec);
    t1.save(&tmp_file).unwrap();
    let reader = std::io::BufReader::new(std::fs::File::open(&tmp_file).unwrap());
    let t2 = Tensor::load_from_stream(reader).unwrap();
    assert_eq!(vec_f64_from(&t2), vec)
}

#[test]
fn save_and_load_multi() {
    let tmp_file = TmpFile::create("save-and-load-multi");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]);
    let e = Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]);
    Tensor::save_multi(&[(&"pi", &pi), (&"e", &e)], &tmp_file).unwrap();
    let named_tensors = Tensor::load_multi(&tmp_file).unwrap();
    assert_eq!(named_tensors.len(), 2);
    assert_eq!(named_tensors[0].0, "pi");
    assert_eq!(named_tensors[1].0, "e");
    assert_eq!(from::<i64>(&named_tensors[1].1.sum(rth::Kind::Float)), 57);
}

#[test]
fn save_to_stream_and_load_multi() {
    let tmp_file = TmpFile::create("save-to-stream-and-load-multi");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]);
    let e = Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]);
    Tensor::save_multi_to_stream(
        &[(&"pi", &pi), (&"e", &e)],
        std::fs::File::create(&tmp_file).unwrap(),
    )
    .unwrap();
    let named_tensors = Tensor::load_multi(&tmp_file).unwrap();
    assert_eq!(named_tensors.len(), 2);
    assert_eq!(named_tensors[0].0, "pi");
    assert_eq!(named_tensors[1].0, "e");
    assert_eq!(from::<i64>(&named_tensors[1].1.sum(rth::Kind::Float)), 57);
}

#[test]
fn save_and_load_multi_from_stream() {
    let tmp_file = TmpFile::create("save-and-load-multi-from-stream");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]);
    let e = Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]);
    Tensor::save_multi(&[(&"pi", &pi), (&"e", &e)], &tmp_file).unwrap();
    let reader = std::io::BufReader::new(std::fs::File::open(&tmp_file).unwrap());
    let named_tensors = Tensor::load_multi_from_stream(reader).unwrap();
    assert_eq!(named_tensors.len(), 2);
    assert_eq!(named_tensors[0].0, "pi");
    assert_eq!(named_tensors[1].0, "e");
    assert_eq!(from::<i64>(&named_tensors[1].1.sum(rth::Kind::Float)), 57);
}

#[test]
fn save_and_load_npz() {
    let tmp_file = TmpFile::create("save-and-load-npz");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]);
    let e = Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]);
    Tensor::write_npz(&[(&"pi", &pi), (&"e", &e)], &tmp_file).unwrap();
    let named_tensors = Tensor::read_npz(&tmp_file).unwrap();
    assert_eq!(named_tensors.len(), 2);
    assert_eq!(named_tensors[0].0, "pi");
    assert_eq!(named_tensors[1].0, "e");
    assert_eq!(from::<i64>(&named_tensors[1].1.sum(rth::Kind::Float)), 57);
}

#[test]
fn save_and_load_npz_half() {
    let tmp_file = TmpFile::create("save-and-load-npz-half");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]).to_dtype(Kind::Half, true, false);
    let e =
        Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]).to_dtype(Kind::Half, true, false);
    Tensor::write_npz(&[(&"pi", &pi), (&"e", &e)], &tmp_file).unwrap();
    let named_tensors = Tensor::read_npz(&tmp_file).unwrap();
    assert_eq!(named_tensors.len(), 2);
    assert_eq!(named_tensors[0].0, "pi");
    assert_eq!(named_tensors[1].0, "e");
    assert_eq!(from::<i64>(&named_tensors[1].1.sum(rth::Kind::Float)), 57);
}

#[test]
fn save_and_load_npz_byte() {
    let tmp_file = TmpFile::create("save-and-load-npz-byte");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]).to_dtype(Kind::Int8, true, false);
    let e =
        Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]).to_dtype(Kind::Int8, true, false);
    Tensor::write_npz(&[(&"pi", &pi), (&"e", &e)], &tmp_file).unwrap();
    let named_tensors = Tensor::read_npz(&tmp_file).unwrap();
    assert_eq!(named_tensors.len(), 2);
    assert_eq!(named_tensors[0].0, "pi");
    assert_eq!(named_tensors[1].0, "e");
    assert_eq!(from::<i8>(&named_tensors[1].1.sum(rth::Kind::Int8)), 57);
}

#[test]
fn save_and_load_npy() {
    let tmp_file = TmpFile::create("save-and-load-npy");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0, 9.0]);
    pi.write_npy(&tmp_file).unwrap();
    let pi = Tensor::read_npy(&tmp_file).unwrap();
    assert_eq!(vec_f64_from(&pi), [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]);
    let pi = pi.reshape([3, 1, 2]);
    pi.write_npy(&tmp_file).unwrap();
    let pi = Tensor::read_npy(&tmp_file).unwrap();
    assert_eq!(pi.size(), [3, 1, 2]);
    assert_eq!(vec_f64_from(&pi.flatten(0, -1)), [3.0, 1.0, 4.0, 1.0, 5.0, 9.0]);
}

#[test]
fn save_and_load_safetensors() {
    let tmp_file = TmpFile::create("save-and-load-safetensors");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]);
    let e = Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]);
    Tensor::write_safetensors(&[(&"pi", &pi), (&"e", &e)], &tmp_file).unwrap();
    let named_tensors = Tensor::read_safetensors(&tmp_file).unwrap();
    assert_eq!(named_tensors.len(), 2);
    for (name, tensor) in named_tensors {
        match name.as_str() {
            "pi" => assert_eq!(from::<i64>(&tensor.sum(rth::Kind::Float)), 14),
            "e" => assert_eq!(from::<i64>(&tensor.sum(rth::Kind::Float)), 57),
            _ => panic!("unknow name tensors"),
        }
    }
}

#[test]
fn save_and_load_safetensors_half() {
    let tmp_file = TmpFile::create("save-and-load-safetensors-half");
    let pi = Tensor::from_slice(&[3.0, 1.0, 4.0, 1.0, 5.0]).to_dtype(Kind::Half, true, false);
    let e =
        Tensor::from_slice(&[2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 6]).to_dtype(Kind::Half, true, false);
    Tensor::write_safetensors(&[(&"pi", &pi), (&"e", &e)], &tmp_file).unwrap();
    let named_tensors = Tensor::read_safetensors(&tmp_file).unwrap();
    assert_eq!(named_tensors.len(), 2);
    for (name, tensor) in named_tensors {
        match name.as_str() {
            "pi" => assert_eq!(from::<i64>(&tensor.sum(rth::Kind::Float)), 14),
            "e" => assert_eq!(from::<i64>(&tensor.sum(rth::Kind::Float)), 57),
            _ => panic!("unknow name tensors"),
        }
    }
}

#[test]
fn safetensors_and_path_context_preserve_error_sources() -> anyhow::Result<()> {
    use std::error::Error;

    let directory = tempfile::tempdir()?;
    let path = directory.path().join("corrupt.safetensors");
    std::fs::write(&path, b"bad")?;

    let err = Tensor::read_safetensors(&path).unwrap_err();
    assert!(err.source().unwrap().is::<safetensors::SafeTensorError>());
    let err = err.path_context("load model weights");
    assert!(err.to_string().contains("load model weights"));
    assert!(err.source().unwrap().is::<rth::RthError>());
    assert!(err.source().unwrap().source().unwrap().is::<safetensors::SafeTensorError>());
    let io = std::fs::File::open(directory.path().join("missing")).unwrap_err();
    let err = anyhow::Error::new(rth::RthError::from(io).context("open input"));
    let io = err.chain().find_map(|source| source.downcast_ref::<std::io::Error>()).unwrap();
    assert_eq!(io.kind(), std::io::ErrorKind::NotFound);
    Ok(())
}

#[test]
fn tensor_archive_path_errors_include_operation_and_source() {
    use std::error::Error;

    let err = Tensor::load("invalid\0archive.ot").unwrap_err();
    assert!(err.to_string().contains("load tensor from"));
    assert!(err.to_string().contains("archive.ot"));
    assert!(err.source().unwrap().source().unwrap().is::<std::ffi::NulError>());
}

#[test]
fn safetensors_copy_failure_preserves_destination() -> anyhow::Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("weights.safetensors");
    let original = Tensor::f_from_slice(&[7i64])?;
    Tensor::write_safetensors(&[("original", original)], &path)?;
    let before = std::fs::read(&path)?;

    let tensor = Tensor::f_zeros([2], (rth::Kind::Float, rth::Device::Meta))?;
    let error = Tensor::write_safetensors(&[("meta", tensor)], &path).unwrap_err();
    let error = anyhow::Error::new(error);
    assert!(error.chain().any(|cause| cause.to_string().contains("copy tensor meta")));
    assert_eq!(std::fs::read(path)?, before);
    Ok(())
}

#[test]
fn var_store_save_returns_error_for_poisoned_lock() -> anyhow::Result<()> {
    let store = rth::nn::VarStore::new(rth::Device::Cpu);
    let variables = store.variables_.clone();
    let thread = std::thread::spawn(move || {
        let _guard = variables.lock().unwrap();
        panic!("poison test variable store");
    });
    assert!(thread.join().is_err());

    let directory = tempfile::tempdir()?;
    let path = directory.path().join("weights.safetensors");
    let error = store.save(&path).unwrap_err();
    assert!(error.to_string().contains("variable store lock poisoned"));
    assert!(!path.exists());
    Ok(())
}
