//! Reads the data and NumPy array state in the official CIFAR Python batches.
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader};
use std::path::Path;

use serde_pickle::{DeOptions, HashableValue, Value};

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn dictionary(path: &Path) -> io::Result<BTreeMap<HashableValue, Value>> {
    // serde-pickle treats Python globals as data and retains NumPy's BUILD state.
    let options = DeOptions::new().keep_restore_state().replace_unresolved_globals();
    match serde_pickle::value_from_reader(BufReader::new(File::open(path)?), options)
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?
    {
        Value::Dict(values) => Ok(values),
        _ => Err(invalid("expected a CIFAR pickle dictionary")),
    }
}

fn take(dict: &mut BTreeMap<HashableValue, Value>, name: &str) -> io::Result<Value> {
    dict.remove(&HashableValue::Bytes(name.as_bytes().to_vec()))
        .or_else(|| dict.remove(&HashableValue::String(name.to_owned())))
        .ok_or_else(|| invalid(&format!("missing CIFAR pickle field {name}")))
}

pub(super) fn batch(
    path: &Path,
    label_key: &str,
    class_count: usize,
) -> io::Result<(Vec<u8>, Vec<u8>)> {
    let mut dict = dictionary(path)?;
    let Value::List(labels) = take(&mut dict, label_key)? else {
        return Err(invalid("expected a CIFAR label list"));
    };
    let labels = labels
        .into_iter()
        .map(|label| match label {
            Value::I64(label) if (0..class_count as i64).contains(&label) => Ok(label as u8),
            _ => Err(invalid("invalid CIFAR label")),
        })
        .collect::<io::Result<Vec<_>>>()?;
    let Value::Tuple(state) = take(&mut dict, "data")? else {
        return Err(invalid("expected a NumPy array in CIFAR batch"));
    };
    let [Value::I64(1), Value::Tuple(shape), _, Value::Bool(false), Value::Bytes(_)] =
        state.as_slice()
    else {
        return Err(invalid("invalid CIFAR NumPy array state"));
    };
    if !matches!(shape.as_slice(), [Value::I64(rows), Value::I64(3072)] if *rows == labels.len() as i64)
    {
        return Err(invalid("invalid CIFAR image shape"));
    }
    let Some(Value::Bytes(pixels)) = state.into_iter().last() else { unreachable!() };
    if pixels.len() != labels.len() * 3072 {
        return Err(invalid("invalid CIFAR pixel count"));
    }
    Ok((pixels, labels))
}

pub(super) fn classes(path: &Path, key: &str, count: usize) -> io::Result<Vec<String>> {
    let Value::List(values) = take(&mut dictionary(path)?, key)? else {
        return Err(invalid("expected a CIFAR class name list"));
    };
    if values.len() != count {
        return Err(invalid("invalid CIFAR class count"));
    }
    values
        .into_iter()
        .map(|value| {
            let name = match value {
                Value::String(name) => name,
                Value::Bytes(name) => {
                    String::from_utf8(name).map_err(|_| invalid("invalid CIFAR class name"))?
                }
                _ => return Err(invalid("invalid CIFAR class name")),
            };
            if name.is_empty() {
                return Err(invalid("empty CIFAR class name"));
            }
            Ok(name)
        })
        .collect()
}
