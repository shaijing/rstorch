use std::collections::HashSet;
use std::thread;

use rth::Tensor;
use rth_vision::datasets::{
    data::{collate_tensor_pair, collate_vec, DataLoader, Dataset},
    samplers::{RandomSampler, Sampler},
};

struct FixedSampler([usize; 5]);

impl Sampler for FixedSampler {
    fn indices(&self, _: usize) -> impl Iterator<Item = usize> {
        self.0.into_iter()
    }
}

#[test]
fn parallel_batches_keep_sampler_order() -> rth::Result<()> {
    let loader =
        DataLoader::new(vec![10, 20, 30], 2, |samples| Ok((samples, thread::current().id())))?
            .with_sampler(FixedSampler([2, 0, 2, 1, 0]))
            .num_workers(2);

    let batches = loader.iter()?.collect::<rth::Result<Vec<_>>>()?;
    let worker_ids: HashSet<_> = batches.iter().map(|(_, worker)| *worker).collect();
    assert_eq!(worker_ids.len(), 2);
    assert!(!worker_ids.contains(&thread::current().id()));
    let samples: Vec<_> = batches.into_iter().map(|(samples, _)| samples).collect();
    assert_eq!(samples, [vec![30, 10], vec![30, 20], vec![10]]);
    assert_eq!(loader.drop_last(true).iter()?.count(), 2);
    Ok(())
}

#[test]
fn invalid_indices_are_reported_in_order() -> rth::Result<()> {
    for workers in [0, 2] {
        let loader = DataLoader::new(vec![10, 20], 2, collate_vec)?
            .with_sampler(FixedSampler([0, 1, 2, 0, 1]))
            .num_workers(workers);
        let mut batches = loader.iter()?;
        assert_eq!(batches.next().unwrap()?, [10, 20]);
        assert!(batches.next().unwrap().is_err());
        assert_eq!(batches.next().unwrap()?, [20]);
        assert!(batches.next().is_none());
    }
    Ok(())
}

#[test]
fn seeded_sampler_repeats_a_permutation() {
    let sampler = RandomSampler::seeded(42);
    let mut first: Vec<_> = sampler.indices(16).collect();
    assert_eq!(first, sampler.indices(16).collect::<Vec<_>>());
    first.sort_unstable();
    assert_eq!(first, (0..16).collect::<Vec<_>>());
}

#[test]
fn workers_can_be_dropped_before_exhaustion() -> rth::Result<()> {
    let loader = DataLoader::new(vec![1, 2, 3], 1, collate_vec)?.num_workers(2);
    drop(loader.iter()?);
    assert_eq!(loader.iter()?.count(), 3);
    let empty = DataLoader::new(Vec::<u8>::new(), 1, collate_vec)?.num_workers(2);
    assert_eq!(empty.iter()?.count(), 0);
    assert!(DataLoader::new(vec![1], 0, collate_vec).is_err());
    Ok(())
}

#[test]
fn tensor_pairs_are_stacked_by_field() -> rth::Result<()> {
    let images = Tensor::from_slice(&[1i64, 2, 3, 4, 5, 6]).view([3, 2]);
    let labels = Tensor::from_slice(&[7i64, 8, 9]);
    let splits = rth_vision::datasets::vision::Dataset {
        test_images: images.narrow(0, 0, 1),
        test_labels: labels.narrow(0, 0, 1),
        train_images: images,
        train_labels: labels,
        labels: 10,
    };
    assert_eq!(splits.test_dataset()?.len(), 1);
    let dataset = splits.train_dataset()?;
    assert_eq!(dataset.len(), 3);
    assert!(dataset.get(3).is_err());

    let loader = DataLoader::new(dataset, 2, collate_tensor_pair)?.num_workers(2);
    let mut batches = loader.iter()?;
    let (images, labels) = batches.next().unwrap()?;
    assert_eq!(images.size(), [2, 2]);
    assert_eq!(Vec::<i64>::try_from(images.view([-1]))?, [1, 2, 3, 4]);
    assert_eq!(Vec::<i64>::try_from(labels)?, [7, 8]);
    let (images, labels) = batches.next().unwrap()?;
    assert_eq!(images.size(), [1, 2]);
    assert_eq!(Vec::<i64>::try_from(labels)?, [9]);
    assert!(batches.next().is_none());
    Ok(())
}
