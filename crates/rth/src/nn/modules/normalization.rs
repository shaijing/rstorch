//! Instance normalization, RMS normalization and local response normalization.

use super::{Module, ModuleT};
use crate::{
    nn::{Init, Path},
    Tensor,
};
use std::borrow::Borrow;

#[derive(Debug, Clone, Copy)]
pub struct InstanceNormConfig {
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub track_running_stats: bool,
    pub cudnn_enabled: bool,
}

impl Default for InstanceNormConfig {
    fn default() -> Self {
        Self {
            eps: 1e-5,
            momentum: 0.1,
            affine: false,
            track_running_stats: false,
            cudnn_enabled: true,
        }
    }
}

#[derive(Debug)]
pub struct InstanceNorm {
    spatial_dims: usize,
    features: i64,
    config: InstanceNormConfig,
    pub ws: Option<Tensor>,
    pub bs: Option<Tensor>,
    pub running_mean: Option<Tensor>,
    pub running_var: Option<Tensor>,
}

fn instance_norm(
    vs: &Path<'_>,
    spatial_dims: usize,
    features: i64,
    config: InstanceNormConfig,
) -> InstanceNorm {
    InstanceNorm {
        spatial_dims,
        features,
        config,
        ws: config.affine.then(|| vs.ones("weight", &[features])),
        bs: config.affine.then(|| vs.zeros("bias", &[features])),
        running_mean: config.track_running_stats.then(|| {
            vs.add("running_mean", Tensor::zeros([features], (vs.kind(), vs.device())), false)
        }),
        running_var: config.track_running_stats.then(|| {
            vs.add("running_var", Tensor::ones([features], (vs.kind(), vs.device())), false)
        }),
    }
}

pub fn instance_norm1d<'a>(
    vs: impl Borrow<Path<'a>>,
    features: i64,
    config: InstanceNormConfig,
) -> InstanceNorm {
    instance_norm(vs.borrow(), 1, features, config)
}

pub fn instance_norm2d<'a>(
    vs: impl Borrow<Path<'a>>,
    features: i64,
    config: InstanceNormConfig,
) -> InstanceNorm {
    instance_norm(vs.borrow(), 2, features, config)
}

pub fn instance_norm3d<'a>(
    vs: impl Borrow<Path<'a>>,
    features: i64,
    config: InstanceNormConfig,
) -> InstanceNorm {
    instance_norm(vs.borrow(), 3, features, config)
}

impl ModuleT for InstanceNorm {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        let unbatched = xs.dim() == self.spatial_dims + 1;
        assert!(
            unbatched || xs.dim() == self.spatial_dims + 2,
            "invalid instance normalization input rank"
        );
        if self.config.affine {
            assert_eq!(xs.size()[usize::from(!unbatched)], self.features);
        }
        let xs = if unbatched { xs.unsqueeze(0) } else { xs.shallow_clone() };
        let output = xs.instance_norm(
            self.ws.as_ref(),
            self.bs.as_ref(),
            self.running_mean.as_ref(),
            self.running_var.as_ref(),
            train || !self.config.track_running_stats,
            self.config.momentum,
            self.config.eps,
            self.config.cudnn_enabled,
        );
        if unbatched {
            output.squeeze_dim(0)
        } else {
            output
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RMSNormConfig {
    pub eps: Option<f64>,
    pub elementwise_affine: bool,
}

impl Default for RMSNormConfig {
    fn default() -> Self {
        Self { eps: None, elementwise_affine: true }
    }
}

#[derive(Debug)]
pub struct RMSNorm {
    pub ws: Option<Tensor>,
    pub normalized_shape: Vec<i64>,
    eps: Option<f64>,
}

pub fn rms_norm<'a>(
    vs: impl Borrow<Path<'a>>,
    normalized_shape: Vec<i64>,
    config: RMSNormConfig,
) -> RMSNorm {
    let ws = config
        .elementwise_affine
        .then(|| vs.borrow().var("weight", &normalized_shape, Init::Const(1.)));
    RMSNorm { ws, normalized_shape, eps: config.eps }
}

impl Module for RMSNorm {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.rms_norm(self.normalized_shape.as_slice(), self.ws.as_ref(), self.eps)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LocalResponseNorm {
    pub size: i64,
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
}

impl LocalResponseNorm {
    pub fn new(size: i64) -> Self {
        Self { size, alpha: 1e-4, beta: 0.75, k: 1. }
    }
}

impl Module for LocalResponseNorm {
    fn forward(&self, xs: &Tensor) -> Tensor {
        super::super::functional::local_response_norm(xs, self.size, self.alpha, self.beta, self.k)
    }
}
