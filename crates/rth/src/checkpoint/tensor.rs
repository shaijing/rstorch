//! Serde adapters for writing tensor references into an rth checkpoint.
//! Use these adapters on fields of custom optimizer states serialized by
//! [super::save].

use crate::{Device, Result, RthError, Tensor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cell::RefCell;

enum Storage {
    Write(Vec<Tensor>),
    Read { tensors: Vec<Option<Tensor>>, device: Option<Device> },
}

thread_local! {
    static STORAGE: RefCell<Option<Storage>> = const { RefCell::new(None) };
}

struct Scope;

impl Scope {
    fn new(storage: Storage) -> Result<Self> {
        STORAGE.with(|cell| {
            let mut active = cell.borrow_mut();
            if active.is_some() {
                return Err(RthError::FileFormat(
                    "nested checkpoint encoding is unsupported".into(),
                ));
            }
            *active = Some(storage);
            Ok(Self)
        })
    }

    fn finish(self) -> Storage {
        STORAGE.with(|cell| cell.borrow_mut().take().unwrap())
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        STORAGE.with(|cell| cell.borrow_mut().take());
    }
}

pub(super) fn encode(value: &impl Serialize) -> Result<(Vec<u8>, Vec<Tensor>)> {
    let scope = Scope::new(Storage::Write(Vec::new()))?;
    let bytes = serde_json::to_vec(value).map_err(format_error)?;
    let Storage::Write(tensors) = scope.finish() else { unreachable!() };
    Ok((bytes, tensors))
}

pub(super) fn decode<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
    tensors: Vec<Tensor>,
    device: Option<Device>,
) -> Result<T> {
    let tensors = tensors.into_iter().map(Some).collect();
    let scope = Scope::new(Storage::Read { tensors, device })?;
    let value = serde_json::from_slice(bytes).map_err(format_error)?;
    let Storage::Read { tensors, .. } = scope.finish() else { unreachable!() };
    if tensors.iter().any(Option::is_some) {
        return Err(RthError::FileFormat("checkpoint contains unused state tensors".into()));
    }
    Ok(value)
}

fn format_error(error: serde_json::Error) -> RthError {
    RthError::FileFormat(format!("checkpoint state: {error}"))
}

pub fn serialize<S: Serializer>(
    tensor: &Tensor,
    serializer: S,
) -> std::result::Result<S::Ok, S::Error> {
    let id = STORAGE.with(|cell| {
        if let Some(Storage::Write(tensors)) = cell.borrow_mut().as_mut() {
            let id = tensors.len();
            tensors.push(tensor.shallow_clone());
            Ok(id)
        } else {
            Err(serde::ser::Error::custom("serialize tensor state through rth::checkpoint"))
        }
    })?;
    id.serialize(serializer)
}

pub fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> std::result::Result<Tensor, D::Error> {
    let id = usize::deserialize(deserializer)?;
    STORAGE.with(|cell| {
        if let Some(Storage::Read { tensors, .. }) = cell.borrow_mut().as_mut() {
            tensors.get_mut(id).and_then(Option::take).ok_or_else(|| {
                serde::de::Error::custom("invalid or duplicate checkpoint tensor ID")
            })
        } else {
            Err(serde::de::Error::custom("deserialize tensor state through rth::checkpoint"))
        }
    })
}

pub(crate) fn deserialize_device<'de, D: Deserializer<'de>>(
    d: D,
) -> std::result::Result<Device, D::Error> {
    let saved = Device::deserialize(d)?;
    Ok(STORAGE.with(|cell| match cell.borrow().as_ref() {
        Some(Storage::Read { device: Some(device), .. }) => *device,
        _ => saved,
    }))
}

#[derive(Serialize)]
struct Borrowed<'a>(#[serde(serialize_with = "serialize")] &'a Tensor);

#[derive(Deserialize)]
struct Owned(#[serde(deserialize_with = "deserialize")] Tensor);

pub mod optional {
    use super::*;
    pub fn serialize<S: Serializer>(
        value: &Option<Tensor>,
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.as_ref().map(Borrowed).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Option<Tensor>, D::Error> {
        Ok(Option::<Owned>::deserialize(d)?.map(|value| value.0))
    }
}

pub mod list {
    use super::*;
    pub fn serialize<S: Serializer>(
        value: &[Tensor],
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        s.collect_seq(value.iter().map(Borrowed))
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> std::result::Result<Vec<Tensor>, D::Error> {
        Ok(Vec::<Owned>::deserialize(d)?.into_iter().map(|value| value.0).collect())
    }
}

pub(crate) mod float {
    use super::*;
    pub fn serialize<S: Serializer>(value: &f64, s: S) -> std::result::Result<S::Ok, S::Error> {
        value.to_bits().serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<f64, D::Error> {
        u64::deserialize(d).map(f64::from_bits)
    }
}

pub(crate) mod float_pair {
    use super::*;
    pub fn serialize<S: Serializer>(
        value: &[f64; 2],
        s: S,
    ) -> std::result::Result<S::Ok, S::Error> {
        value.map(f64::to_bits).serialize(s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> std::result::Result<[f64; 2], D::Error> {
        <[u64; 2]>::deserialize(d).map(|values| values.map(f64::from_bits))
    }
}
