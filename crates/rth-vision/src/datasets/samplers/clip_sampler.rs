use rand::SeedableRng;
use rand::rngs::StdRng;
use rand::seq::{SliceRandom, index};
use rth::Result;

use super::Sampler;
use crate::datasets::geometry_files::format_error;
use crate::datasets::video::VideoClips;

/// Uniformly spaced clips per video. Videos with fewer clips repeat indices.
#[derive(Debug, Clone)]
pub struct UniformClipSampler {
    counts: Vec<usize>,
    clips_per_video: usize,
}

impl UniformClipSampler {
    pub fn new(clips: &VideoClips, clips_per_video: usize) -> Self {
        Self { counts: clips.clip_counts().collect(), clips_per_video }
    }
}

impl Sampler for UniformClipSampler {
    fn indices(&self, dataset_len: usize) -> impl Iterator<Item = usize> {
        groups(&self.counts, dataset_len).flat_map(move |(offset, count)| {
            (0..self.clips_per_video).map(move |i| {
                let denominator = self.clips_per_video.saturating_sub(1).max(1);
                let local = (i as u128 * (count - 1) as u128 / denominator as u128) as usize;
                offset + local
            })
        })
    }
}

/// Random clips without replacement from each video, shuffled across videos.
#[derive(Debug, Clone)]
pub struct RandomClipSampler {
    counts: Vec<usize>,
    max_clips_per_video: usize,
    seed: Option<u64>,
}

impl RandomClipSampler {
    pub fn new(clips: &VideoClips, max_clips_per_video: usize) -> Self {
        Self { counts: clips.clip_counts().collect(), max_clips_per_video, seed: None }
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }
}

impl Sampler for RandomClipSampler {
    fn indices(&self, dataset_len: usize) -> impl Iterator<Item = usize> {
        let mut rng = self
            .seed
            .map(StdRng::seed_from_u64)
            .unwrap_or_else(|| StdRng::from_rng(&mut rand::rng()));
        let mut indices = Vec::new();
        for (offset, count) in groups(&self.counts, dataset_len) {
            let choices = index::sample(&mut rng, count, count.min(self.max_clips_per_video));
            indices.extend(choices.into_iter().map(|local| offset + local));
        }
        indices.shuffle(&mut rng);
        indices.into_iter()
    }
}

fn groups(counts: &[usize], dataset_len: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    counts
        .iter()
        .scan(0usize, move |offset, &count| {
            let start = *offset;
            *offset = start.saturating_add(count);
            if start >= dataset_len {
                return None;
            }
            Some((start, count.min(dataset_len - start)))
        })
        .filter(|&(_, count)| count > 0)
}

/// Shards consecutive groups of sampler outputs across replicas. Short groups
/// and ranks are padded with repeated indices, so every rank gets equal work.
#[derive(Debug, Clone)]
pub struct DistributedClipSampler<S> {
    sampler: S,
    replicas: usize,
    rank: usize,
    group_size: usize,
    shuffle: bool,
    epoch: u64,
}

impl<S: Sampler> DistributedClipSampler<S> {
    pub fn new(
        sampler: S,
        replicas: usize,
        rank: usize,
        group_size: usize,
        shuffle: bool,
    ) -> Result<Self> {
        if replicas == 0
            || rank >= replicas
            || group_size == 0
            || replicas.checked_mul(group_size).is_none()
        {
            return Err(format_error("invalid distributed sampler rank, replicas, or group size"));
        }
        Ok(Self { sampler, replicas, rank, group_size, shuffle, epoch: 0 })
    }

    pub fn set_epoch(&mut self, epoch: u64) {
        self.epoch = epoch;
    }
}

impl<S: Sampler> Sampler for DistributedClipSampler<S> {
    fn indices(&self, dataset_len: usize) -> impl Iterator<Item = usize> {
        let indices: Vec<_> = self.sampler.indices(dataset_len).collect();
        let count = indices.len().div_ceil(self.group_size);
        let mut groups: Vec<_> = (0..count).collect();
        if self.shuffle {
            groups.shuffle(&mut StdRng::seed_from_u64(self.epoch));
        }
        let group_size = self.group_size;
        (0..count.div_ceil(self.replicas))
            .flat_map(move |i| {
                let group = groups[(self.rank + i * self.replicas) % count];
                let start = group * group_size;
                (0..group_size).map(move |offset| start.wrapping_add(offset))
            })
            .map(move |index| indices[index % indices.len()])
    }
}
