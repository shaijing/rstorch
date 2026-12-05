use std::collections::HashSet;
use std::thread;

use rth::Tensor;
use rth_vision::datasets::{
    data::{DataLoader, Dataset, collate_tensor_pair, collate_vec},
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

#[test]
fn collation_errors_keep_context_in_both_loader_modes() -> anyhow::Result<()> {
    for workers in [0, 2] {
        let loader = DataLoader::new(vec![1], 1, |_| -> rth::Result<()> {
            Err(rth::RthError::Shape("incompatible sample sizes".into()))
        })?
        .num_workers(workers);
        let err = anyhow::Error::new(loader.iter()?.next().unwrap().unwrap_err());
        assert!(err.to_string().contains("collate dataset batch"));
        assert!(err.chain().any(|cause| matches!(
            cause.downcast_ref::<rth::RthError>(),
            Some(rth::RthError::Shape(_))
        )));
    }
    Ok(())
}

#[test]
fn fallible_augmentation_rejects_invalid_inputs() -> rth::Result<()> {
    use rth_vision::datasets::vision::{
        try_augmentation, try_random_crop, try_random_cutout, try_random_flip,
    };

    assert!(try_random_flip(&Tensor::from(0)).is_err());
    let images = Tensor::ones([2, 1, 3, 4], rth::kind::FLOAT_CPU);
    assert!(try_random_crop(&images, 3).is_err());
    assert!(try_random_cutout(&images, -1).is_err());
    assert!(try_augmentation(&images, false, -1, 0).is_err());
    assert!(try_random_crop(&images, 0)?.equal(&images));
    assert_eq!(try_augmentation(&images, true, 1, 2)?.size(), images.size());
    Ok(())
}
