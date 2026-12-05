//! Batch normalization over synchronized training statistics.

use super::ModuleT;
use crate::{Kind, Result, RthError, Tensor, nn::Path};
use std::borrow::Borrow;

/// A sum collective for SyncBatchNorm. It must return the sum on every
/// participant and sum incoming gradients in backward for differentiable inputs.
/// Every participant must call the collective, including those with empty batches.
pub trait SyncBatchNormCollective: std::fmt::Debug + Send {
    fn sum(&self, input: &Tensor) -> Result<Tensor>;
}

#[derive(Debug, Clone, Copy)]
pub struct SyncBatchNormConfig {
    pub eps: f64,
    /// `None` takes the cumulative average of batch statistics.
    pub momentum: Option<f64>,
    pub affine: bool,
    pub track_running_stats: bool,
}

impl Default for SyncBatchNormConfig {
    fn default() -> Self {
        Self { eps: 1e-5, momentum: Some(0.1), affine: true, track_running_stats: true }
    }
}

#[derive(Debug)]
pub struct SyncBatchNorm {
    pub ws: Option<Tensor>,
    pub bs: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
    pub num_batches_tracked: Option<Tensor>,
    channels: i64,
    config: SyncBatchNormConfig,
    collective: Option<Box<dyn SyncBatchNormCollective>>,
}

pub fn sync_batch_norm<'a>(
    path: impl Borrow<Path<'a>>,
    channels: i64,
    config: SyncBatchNormConfig,
) -> SyncBatchNorm {
    assert!(
        channels > 0 && config.eps.is_finite() && config.eps > 0.,
        "invalid SyncBatchNorm configuration"
    );
    assert!(
        config.momentum.is_none_or(|m| (0. ..=1.).contains(&m)),
        "invalid SyncBatchNorm momentum"
    );
    let path = path.borrow();
    let options = (path.kind(), path.device());
    SyncBatchNorm {
        ws: config.affine.then(|| path.ones("weight", &[channels])),
        bs: config.affine.then(|| path.zeros("bias", &[channels])),
        running_mean: config
            .track_running_stats
            .then(|| path.add("running_mean", Tensor::zeros([channels], options), false)),
        running_var: config
            .track_running_stats
            .then(|| path.add("running_var", Tensor::ones([channels], options), false)),
        num_batches_tracked: config.track_running_stats.then(|| {
            path.add("num_batches_tracked", Tensor::zeros([], (Kind::Int64, path.device())), false)
        }),
        channels,
        config,
        collective: None,
    }
}

struct Batch<'a> {
    original: &'a Tensor,
    values: Tensor,
    axes: Vec<i64>,
    broadcast: Vec<i64>,
}

impl SyncBatchNorm {
    pub fn with_collective(mut self, collective: impl SyncBatchNormCollective + 'static) -> Self {
        self.collective = Some(Box::new(collective));
        self
    }

    pub fn try_forward_t(&self, input: &Tensor, train: bool) -> Result<Tensor> {
        let reduce = |value: &Tensor| match &self.collective {
            Some(collective) if train => collective.sum(value),
            _ => Ok(value.shallow_clone()),
        };
        Ok(self.forward_batches(&[input], train, reduce)?.remove(0))
    }

    /// Normalizes replicas together in a single process, including across
    /// devices. The returned tensors stay on their respective input devices.
    pub fn try_forward_replicas(&self, inputs: &[Tensor], train: bool) -> Result<Vec<Tensor>> {
        let inputs: Vec<_> = inputs.iter().collect();
        self.forward_batches(&inputs, train, |value| Ok(value.shallow_clone()))
    }

    fn forward_batches(
        &self,
        inputs: &[&Tensor],
        train: bool,
        reduce: impl Fn(&Tensor) -> Result<Tensor>,
    ) -> Result<Vec<Tensor>> {
        let first = inputs
            .first()
            .ok_or_else(|| RthError::Shape("SyncBatchNorm requires at least one input".into()))?;
        let stats_device = first.device();
        let kind = match first.f_kind()? {
            Kind::Half | Kind::BFloat16 | Kind::Float => Kind::Float,
            Kind::Double => Kind::Double,
            _ => {
                return Err(RthError::Kind(
                    "SyncBatchNorm requires real floating-point inputs".into(),
                ));
            }
        };
        let batches: Vec<_> = inputs
            .iter()
            .map(|&input| {
                let shape = input.size();
                if shape.len() < 2
                    || shape[1] != self.channels
                    || input.f_kind()? != first.f_kind()?
                {
                    return Err(RthError::Shape(
                        "SyncBatchNorm input channels or dtype differ".into(),
                    ));
                }
                let axes = (0..shape.len() as i64).filter(|&axis| axis != 1).collect();
                let mut broadcast = vec![1; shape.len()];
                broadcast[1] = self.channels;
                Ok(Batch { original: input, values: input.f_to_kind(kind)?, axes, broadcast })
            })
            .collect::<Result<_>>()?;

        let (mean, variance) = match (&self.running_mean, &self.running_var) {
            (Some(mean), Some(variance)) if !train => {
                (mean.f_to_kind(kind)?, variance.f_to_kind(kind)?)
            }
            _ => {
                let sum = |f: &dyn Fn(&Batch<'_>) -> Result<Tensor>| -> Result<Tensor> {
                    let mut total = Tensor::f_zeros([self.channels], (kind, stats_device))?;
                    for batch in &batches {
                        total = total.f_add(&f(batch)?.f_to_device(stats_device)?)?;
                    }
                    Ok(total)
                };
                let stats =
                    sum(&|batch| batch.values.f_sum_dim_intlist(&batch.axes[..], false, kind))?;
                let local_count = batches
                    .iter()
                    .map(|batch| batch.original.numel() / self.channels as usize)
                    .sum::<usize>();
                let count = Tensor::f_full([1], local_count as f64, (kind, stats_device))?;
                let packed = reduce(&Tensor::f_cat(&[stats, count], 0)?)?;
                if packed.size() != [self.channels + 1] {
                    return Err(RthError::Shape(
                        "SyncBatchNorm collective returned incorrect statistics shape".into(),
                    ));
                }
                let count = packed.f_narrow(0, self.channels, 1)?.f_detach()?;
                let samples = count.f_double_value(&[0])?;
                if !samples.is_finite() || samples < 0. || samples == 1. {
                    return Err(RthError::Shape(
                        "SyncBatchNorm requires more than one global value per channel".into(),
                    ));
                }
                let denominator = count.f_clamp_min(1.)?;
                let mean = packed.f_narrow(0, 0, self.channels)?.f_div(&denominator)?;
                let squares = sum(&|batch| {
                    let mean =
                        mean.f_to_device(batch.values.device())?.f_reshape(&batch.broadcast[..])?;
                    batch.values.f_sub(&mean)?.f_square()?.f_sum_dim_intlist(
                        &batch.axes[..],
                        false,
                        kind,
                    )
                })?;
                let squares = reduce(&squares)?;
                if squares.size() != [self.channels] {
                    return Err(RthError::Shape(
                        "SyncBatchNorm collective returned incorrect variance shape".into(),
                    ));
                }
                let variance = squares.f_div(&denominator)?;
                if train && samples > 1. {
                    self.update_running(&mean, &variance, samples)?;
                }
                (mean, variance)
            }
        };

        batches
            .into_iter()
            .map(|batch| {
                let device = batch.original.device();
                let view = |tensor: &Tensor| {
                    tensor.f_to_device(device)?.f_to_kind(kind)?.f_reshape(&batch.broadcast[..])
                };
                let mut output = batch
                    .values
                    .f_sub(&view(&mean)?)?
                    .f_mul(&view(&variance)?.f_add_scalar(self.config.eps)?.f_rsqrt()?)?;
                if let Some(weight) = &self.ws {
                    output = output.f_mul(&view(weight)?)?;
                }
                if let Some(bias) = &self.bs {
                    output = output.f_add(&view(bias)?)?;
                }
                output.f_to_kind(batch.original.f_kind()?)
            })
            .collect()
    }

    fn update_running(&self, mean: &Tensor, variance: &Tensor, count: f64) -> Result<()> {
        if let (Some(mean_buffer), Some(var_buffer), Some(tracked)) =
            (&self.running_mean, &self.running_var, &self.num_batches_tracked)
        {
            let _guard = crate::no_grad_guard();
            let tracked = tracked.shallow_clone().f_add_scalar_(1i64)?;
            let momentum = match self.config.momentum {
                Some(momentum) => momentum,
                None => (tracked.f_int64_value(&[])? as f64).recip(),
            };
            let next_mean =
                mean.f_to_device(mean_buffer.device())?.f_to_kind(mean_buffer.f_kind()?)?;
            let next_var = variance
                .f_mul_scalar(count / (count - 1.))?
                .f_to_device(var_buffer.device())?
                .f_to_kind(var_buffer.f_kind()?)?;
            let _ = mean_buffer.shallow_clone().f_lerp_(&next_mean, momentum)?;
            let _ = var_buffer.shallow_clone().f_lerp_(&next_var, momentum)?;
        }
        Ok(())
    }
}

impl ModuleT for SyncBatchNorm {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.try_forward_t(xs, train).unwrap()
    }
}

/// A synchronous sum transport. Returns the sum on the same device and
/// leaves the input unchanged. Each rank must participate in the same order.
pub trait SyncBatchNormAllReduce: std::fmt::Debug + Send + Sync {
    fn all_reduce_sum(&self, input: &Tensor) -> Result<Tensor>;
}

impl SyncBatchNorm {
    /// Adapts a sum transport by applying the same collective to gradients.
    /// All participating ranks must run backward, even for empty local batches.
    pub fn with_all_reduce(self, transport: impl SyncBatchNormAllReduce + 'static) -> Self {
        self.with_collective(AutogradAllReduce(std::sync::Arc::new(transport)))
    }
}

#[derive(Debug)]
struct AutogradAllReduce<R>(std::sync::Arc<R>);

impl<R: SyncBatchNormAllReduce + 'static> SyncBatchNormCollective for AutogradAllReduce<R> {
    fn sum(&self, input: &Tensor) -> Result<Tensor> {
        let reduced = self.0.all_reduce_sum(&input.f_detach()?)?;
        if reduced.size() != input.size()
            || reduced.device() != input.device()
            || reduced.f_kind()? != input.f_kind()?
        {
            return Err(RthError::Shape("all-reduce returned incompatible metadata".into()));
        }
        if !input.requires_grad() {
            return Ok(reduced);
        }
        let mut output = input.f_clone_with_memory_format(None)?;
        {
            let _guard = crate::no_grad_guard();
            output.f_copy_(&reduced)?;
        }
        if output.requires_grad() {
            let transport = std::sync::Arc::clone(&self.0);
            super::hooks::attach_gradient_hook(
                &output,
                std::sync::Arc::new(move |grad| {
                    transport.all_reduce_sum(&grad.shallow_clone()?).map(Some)
                }),
            )?;
        }
        Ok(output)
    }
}
