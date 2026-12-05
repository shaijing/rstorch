use std::collections::VecDeque;
use std::io;
use std::num::NonZeroUsize;
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};

use rth::{Result, RthError};

use super::{Dataset, invalid_index};
use crate::datasets::samplers::{Sampler, SequentialSampler};

/// Loads and collates batches from an indexed dataset.
///
/// By default, iteration visits every index in order on the calling thread
/// and includes the final partial batch.
pub struct DataLoader<D, C, S = SequentialSampler> {
    dataset: Arc<D>,
    collate: Arc<C>,
    sampler: S,
    batch_size: NonZeroUsize,
    drop_last: bool,
    num_workers: usize,
}

impl<D, C> DataLoader<D, C> {
    pub fn new<B>(dataset: D, batch_size: usize, collate: C) -> Result<Self>
    where
        D: Dataset,
        C: Fn(Vec<D::Sample>) -> Result<B>,
    {
        let batch_size = NonZeroUsize::new(batch_size).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "batch size must be positive")
        })?;
        Ok(Self {
            dataset: Arc::new(dataset),
            collate: Arc::new(collate),
            sampler: SequentialSampler,
            batch_size,
            drop_last: false,
            num_workers: 0,
        })
    }
}

impl<D, C, S> DataLoader<D, C, S> {
    pub fn with_sampler<T: Sampler>(self, sampler: T) -> DataLoader<D, C, T> {
        DataLoader {
            dataset: self.dataset,
            collate: self.collate,
            sampler,
            batch_size: self.batch_size,
            drop_last: self.drop_last,
            num_workers: self.num_workers,
        }
    }

    pub fn drop_last(mut self, drop_last: bool) -> Self {
        self.drop_last = drop_last;
        self
    }

    /// Sets the maximum number of worker threads per iterator. Each worker
    /// fetches and collates one batch at a time. Zero uses the calling thread.
    pub fn num_workers(mut self, num_workers: usize) -> Self {
        self.num_workers = num_workers;
        self
    }
}

impl<D, C, S, B> DataLoader<D, C, S>
where
    D: Dataset + Send + Sync + 'static,
    C: Fn(Vec<D::Sample>) -> Result<B> + Send + Sync + 'static,
    S: Sampler,
    B: Send + 'static,
{
    /// Starts a fresh pass. Batches (including batch errors) are yielded in
    /// sampler order. Drop the iterator to stop scheduling work and join its workers.
    pub fn iter(&self) -> Result<DataLoaderIter<'_, B>> {
        let dataset_len = self.dataset.len();
        let mut indices = self.sampler.indices(dataset_len).fuse();
        let mut batches = std::iter::from_fn(move || {
            let batch: Vec<_> = indices.by_ref().take(self.batch_size.get()).collect();
            (!batch.is_empty() && (!self.drop_last || batch.len() == self.batch_size.get()))
                .then_some(batch)
        })
        .fuse();
        let load = move |dataset: &D, collate: &C, indices: Vec<usize>| {
            let samples = indices
                .into_iter()
                .map(|index| {
                    if index >= dataset_len {
                        return Err(invalid_index(index));
                    }
                    dataset.get(index).map_err(|err| err.context(format!("load sample {index}")))
                })
                .collect::<Result<Vec<_>>>()?;
            collate(samples).map_err(|err| err.context("collate dataset batch"))
        };
        if self.num_workers == 0 {
            return Ok(DataLoaderIter {
                batches: Box::new(
                    batches.map(move |batch| load(&self.dataset, &self.collate, batch)),
                ),
            });
        }

        let mut workers = VecDeque::new();
        for batch in batches.by_ref().take(self.num_workers) {
            let dataset = Arc::clone(&self.dataset);
            let collate = Arc::clone(&self.collate);
            let worker = Worker::spawn(move |batch| load(&dataset, &collate, batch))
                .map_err(|err| RthError::from(err).context("start data loader worker"))?;
            worker.submit(batch);
            workers.push_back(worker);
        }

        Ok(DataLoaderIter {
            batches: Box::new(std::iter::from_fn(move || {
                let worker = workers.pop_front()?;
                let result = worker.result.recv().unwrap_or_else(|_| {
                    Err(io::Error::other("data loader worker stopped unexpectedly").into())
                });
                if let Some(batch) = batches.next() {
                    worker.submit(batch);
                    workers.push_back(worker);
                }
                Some(result)
            })),
        })
    }
}

/// An iterator over collated batches for one pass through a loader.
pub struct DataLoaderIter<'a, B> {
    batches: Box<dyn Iterator<Item = Result<B>> + 'a>,
}

impl<B> Iterator for DataLoaderIter<'_, B> {
    type Item = Result<B>;

    fn next(&mut self) -> Option<Self::Item> {
        self.batches.next()
    }
}

struct Worker<B> {
    jobs: Option<mpsc::SyncSender<Vec<usize>>>,
    result: mpsc::Receiver<Result<B>>,
    thread: Option<JoinHandle<()>>,
}

impl<B: Send + 'static> Worker<B> {
    fn spawn(load: impl Fn(Vec<usize>) -> Result<B> + Send + 'static) -> io::Result<Self> {
        let (jobs, pending) = mpsc::sync_channel(1);
        let (completed, result) = mpsc::channel();
        let thread = thread::Builder::new().name("rth-data-loader".into()).spawn(move || {
            for batch in pending {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| load(batch)))
                    .unwrap_or_else(
                        |_| Err(io::Error::other("data loader worker panicked").into()),
                    );
                if completed.send(result).is_err() {
                    break;
                }
            }
        })?;
        Ok(Self { jobs: Some(jobs), result, thread: Some(thread) })
    }

    fn submit(&self, batch: Vec<usize>) {
        // A disconnected job channel also closes the result channel.
        let _ = self.jobs.as_ref().unwrap().send(batch);
    }
}

impl<B> Drop for Worker<B> {
    fn drop(&mut self) {
        drop(self.jobs.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
