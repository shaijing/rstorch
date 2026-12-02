//! A batch-normalization layer.
use crate::Tensor;
use std::borrow::Borrow;

/// Batch-normalization config.
#[derive(Debug, Clone, Copy)]
pub struct BatchNormConfig {
    pub cudnn_enabled: bool,
    pub eps: f64,
    pub momentum: f64,
    pub affine: bool,
    pub ws_init: crate::nn::Init,
    pub bs_init: crate::nn::Init,
}

impl Default for BatchNormConfig {
    fn default() -> Self {
        BatchNormConfig {
            cudnn_enabled: true,
            eps: 1e-5,
            momentum: 0.1,
            affine: true,
            ws_init: crate::nn::Init::Uniform { lo: 0., up: 1. },
            bs_init: crate::nn::Init::Const(0.),
        }
    }
}

/// A batch-normalization layer.
#[derive(Debug)]
pub struct BatchNorm {
    config: BatchNormConfig,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub ws: Option<Tensor>,
    pub bs: Option<Tensor>,
    pub nd: usize,
}

fn batch_norm<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    nd: usize,
    out_dim: i64,
    config: BatchNormConfig,
) -> BatchNorm {
    let vs = vs.borrow();
    let (ws, bs) = if config.affine {
        let ws = vs.var("weight", &[out_dim], config.ws_init);
        let bs = vs.var("bias", &[out_dim], config.bs_init);
        (Some(ws), Some(bs))
    } else {
        (None, None)
    };
    BatchNorm {
        config,
        running_mean: vs.add(
            "running_mean",
            Tensor::zeros([out_dim], (vs.kind(), vs.device())),
            false,
        ),
        running_var: vs.add(
            "running_var",
            Tensor::ones([out_dim], (vs.kind(), vs.device())),
            false,
        ),
        ws,
        bs,
        nd,
    }
}

/// Applies Batch Normalization over a three dimension input.
///
/// The input shape is assumed to be (N, C, L). Normalization
/// is performed over the first batch dimension N.
pub fn batch_norm1d<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    out_dim: i64,
    config: BatchNormConfig,
) -> BatchNorm {
    batch_norm(vs, 1, out_dim, config)
}

/// Applies Batch Normalization over a four dimension input.
///
/// The input shape is assumed to be (N, C, H, W). Normalization
/// is performed over the first batch dimension N.
pub fn batch_norm2d<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    out_dim: i64,
    config: BatchNormConfig,
) -> BatchNorm {
    batch_norm(vs, 2, out_dim, config)
}

/// Applies Batch Normalization over a five dimension input.
///
/// The input shape is assumed to be (N, C, D, H, W). Normalization
/// is performed over the first batch dimension N.
pub fn batch_norm3d<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    out_dim: i64,
    config: BatchNormConfig,
) -> BatchNorm {
    batch_norm(vs, 3, out_dim, config)
}

impl super::module::ModuleT for BatchNorm {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.try_forward_t(xs, train).unwrap()
    }
}

impl BatchNorm {
    pub fn try_forward_t(&self, input: &Tensor, train: bool) -> crate::Result<Tensor> {
        let dim = input.dim();
        let valid = if self.nd == 1 { matches!(dim, 2 | 3) } else { dim == self.nd + 2 };
        if !valid {
            return Err(crate::RthError::Shape(format!(
                "BatchNorm{}d received an input of rank {dim}",
                self.nd
            )));
        }
        if train {
            if let Some(result) = crate::optim::swa_utils::recalibrated_forward(self, input) {
                return result;
            }
        }
        self.batch_norm(
            input,
            Some(&self.running_mean),
            Some(&self.running_var),
            train,
            self.config.momentum,
        )
    }

    pub(crate) fn batch_norm(
        &self,
        input: &Tensor,
        mean: Option<&Tensor>,
        var: Option<&Tensor>,
        train: bool,
        momentum: f64,
    ) -> crate::Result<Tensor> {
        input.f_batch_norm(
            self.ws.as_ref(),
            self.bs.as_ref(),
            mean,
            var,
            train,
            momentum,
            self.config.eps,
            self.config.cudnn_enabled,
        )
    }

    /// Epsilon used to stabilize normalization.
    pub fn eps(&self) -> f64 {
        self.config.eps
    }
}
