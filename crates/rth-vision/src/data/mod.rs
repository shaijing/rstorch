//! Indexed datasets, samplers, and batched data loading.
//!
//! ```
//! use rth_vision::data::{DataLoader, RandomSampler, collate_vec};
//!
//! # fn main() -> rth::Result<()> {
//! let loader = DataLoader::new(vec![10, 20, 30, 40], 2, collate_vec)?
//!     .with_sampler(RandomSampler::seeded(42))
//!     .num_workers(2);
//! for batch in loader.iter()? {
//!     assert_eq!(batch?.len(), 2);
//! }
//! # Ok(())
//! # }
//! ```

mod loader;
mod sampler;

pub use loader::{DataLoader, DataLoaderIter};
pub use sampler::{RandomSampler, Sampler, SequentialSampler};

use std::io;
use std::sync::Mutex;

use rth::{Result, Tensor};

/// A finite dataset whose samples can be retrieved by index.
///
/// Parallel loaders call `get` concurrently. Implementations should report
/// invalid indices and loading failures as errors.
pub trait Dataset {
    type Sample;

    fn len(&self) -> usize;
    fn get(&self, index: usize) -> Result<Self::Sample>;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T: Clone> Dataset for Vec<T> {
    type Sample = T;

    fn len(&self) -> usize {
        Vec::len(self)
    }

    fn get(&self, index: usize) -> Result<T> {
        self.as_slice().get(index).cloned().ok_or_else(|| invalid_index(index))
    }
}

/// Pairs samples from two tensors with the same leading dimension.
///
/// Samples are views into the original tensors and should be treated as
/// read-only while a loader is active.
pub struct TensorDataset {
    tensors: Mutex<(Tensor, Tensor)>,
    len: usize,
}

impl TensorDataset {
    pub fn new(inputs: Tensor, targets: Tensor) -> Result<Self> {
        let inputs_len = inputs.size().first().copied();
        let targets_len = targets.size().first().copied();
        let len = inputs_len
            .filter(|_| inputs_len == targets_len)
            .and_then(|len| usize::try_from(len).ok())
            .ok_or_else(|| {
                rth::RthError::Shape(
                    "input and target tensors must share a leading dimension".into(),
                )
            })?;
        Ok(Self { tensors: Mutex::new((inputs, targets)), len })
    }
}

impl Dataset for TensorDataset {
    type Sample = (Tensor, Tensor);

    fn len(&self) -> usize {
        self.len
    }

    fn get(&self, index: usize) -> Result<Self::Sample> {
        if index >= self.len {
            return Err(invalid_index(index));
        }
        let tensors =
            self.tensors.lock().map_err(|_| io::Error::other("tensor dataset lock poisoned"))?;
        Ok((tensors.0.f_get(index as i64)?, tensors.1.f_get(index as i64)?))
    }
}

fn invalid_index(index: usize) -> rth::RthError {
    io::Error::new(io::ErrorKind::InvalidInput, format!("dataset index {index} is out of bounds"))
        .into()
}

/// Keeps samples in a vector, including samples with variable shapes or types.
pub fn collate_vec<T>(samples: Vec<T>) -> Result<Vec<T>> {
    Ok(samples)
}

/// Stacks equally shaped samples along a new leading batch dimension.
pub fn collate_tensor(samples: Vec<Tensor>) -> Result<Tensor> {
    Tensor::f_stack(&samples, 0)
}

/// Stacks inputs and targets independently along the leading batch dimension.
pub fn collate_tensor_pair(samples: Vec<(Tensor, Tensor)>) -> Result<(Tensor, Tensor)> {
    let (inputs, targets): (Vec<_>, Vec<_>) = samples.into_iter().unzip();
    Ok((collate_tensor(inputs)?, collate_tensor(targets)?))
}
