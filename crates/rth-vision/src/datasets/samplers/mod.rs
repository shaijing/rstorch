//! Index samplers for vision data loaders.

mod clip_sampler;

pub use clip_sampler::{DistributedClipSampler, RandomClipSampler, UniformClipSampler};

use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;

/// Produces sample indices for one pass through a dataset.
///
/// Repeated indices are allowed. Indices must be smaller than `dataset_len`.
pub trait Sampler {
    fn indices(&self, dataset_len: usize) -> impl Iterator<Item = usize>;
}

/// Visits each index once, in ascending order.
#[derive(Debug, Default, Clone, Copy)]
pub struct SequentialSampler;

impl Sampler for SequentialSampler {
    fn indices(&self, dataset_len: usize) -> impl Iterator<Item = usize> {
        0..dataset_len
    }
}

/// Visits each index once, in a shuffled order.
#[derive(Debug, Default, Clone, Copy)]
pub struct RandomSampler {
    seed: Option<u64>,
}

impl RandomSampler {
    /// Uses the same shuffle on each pass for a given dataset length.
    /// The default sampler draws a fresh shuffle on each pass.
    pub fn seeded(seed: u64) -> Self {
        Self { seed: Some(seed) }
    }
}

impl Sampler for RandomSampler {
    fn indices(&self, dataset_len: usize) -> impl Iterator<Item = usize> {
        let mut indices: Vec<_> = (0..dataset_len).collect();
        match self.seed {
            Some(seed) => indices.shuffle(&mut StdRng::seed_from_u64(seed)),
            None => indices.shuffle(&mut rand::thread_rng()),
        }
        indices.into_iter()
    }
}
