//! Stateless neural-network operations backed by ATen.

use super::{GeluApproximation, PadMode};
use crate::{Kind, Reduction, Result, Tensor};
mod convolution;
mod loss;
mod normalization;
mod spatial;

pub use convolution::*;
pub use loss::*;
pub use normalization::*;
pub use spatial::*;

pub fn relu(input: &Tensor) -> Tensor {
    input.relu()
}
pub fn gelu(input: &Tensor, approximate: GeluApproximation) -> Tensor {
    input.gelu(approximate.as_str())
}
pub fn silu(input: &Tensor) -> Tensor {
    input.silu()
}
pub fn softmax(input: &Tensor, dim: i64, dtype: Option<Kind>) -> Tensor {
    input.softmax(dim, dtype)
}
pub fn log_softmax(input: &Tensor, dim: i64, dtype: Option<Kind>) -> Tensor {
    input.log_softmax(dim, dtype)
}
pub fn dropout(input: &Tensor, p: f64, train: bool) -> Tensor {
    input.dropout(p, train)
}
pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Tensor {
    input.linear(weight, bias)
}

pub fn pad(input: &Tensor, padding: &[i64], mode: PadMode) -> Tensor {
    let (mode, value) = match mode {
        PadMode::Constant(value) => ("constant", Some(value)),
        PadMode::Reflect => ("reflect", None),
        PadMode::Replicate => ("replicate", None),
        PadMode::Circular => ("circular", None),
    };
    input.pad(padding, mode, value)
}

pub fn mse_loss(input: &Tensor, target: &Tensor, reduction: Reduction) -> Tensor {
    input.mse_loss(target, reduction)
}

pub fn cross_entropy(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: Reduction,
    ignore_index: i64,
    label_smoothing: f64,
) -> Tensor {
    input.cross_entropy_loss(target, weight, reduction, ignore_index, label_smoothing)
}

pub fn binary_cross_entropy_with_logits(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    pos_weight: Option<&Tensor>,
    reduction: Reduction,
) -> Tensor {
    input.binary_cross_entropy_with_logits(target, weight, pos_weight, reduction)
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ScaledDotProductAttentionOptions {
    pub dropout_p: f64,
    pub is_causal: bool,
    pub scale: Option<f64>,
    pub enable_gqa: bool,
}

pub fn scaled_dot_product_attention(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    mask: Option<&Tensor>,
    options: ScaledDotProductAttentionOptions,
) -> Result<Tensor> {
    Tensor::f_scaled_dot_product_attention(
        query,
        key,
        value,
        mask,
        options.dropout_p,
        options.is_causal,
        options.scale,
        options.enable_gqa,
    )
}

pub fn local_response_norm(input: &Tensor, size: i64, alpha: f64, beta: f64, k: f64) -> Tensor {
    assert!(input.dim() >= 3 && size > 0, "invalid local response normalization input or size");
    if input.numel() == 0 {
        return input.shallow_clone();
    }
    let shape = input.size();
    let [batch, channels] = [shape[0], shape[1]];
    let pooled = input
        .square()
        .reshape([batch, 1, channels, -1])
        .constant_pad_nd([0, 0, size / 2, (size - 1) / 2])
        .avg_pool2d([size, 1], [1, 1], [0, 0], false, true, None)
        .reshape(shape.as_slice());
    input / (pooled * alpha + k).pow_tensor_scalar(beta)
}

pub fn l1_loss(input: &Tensor, target: &Tensor, reduction: Reduction) -> Tensor {
    input.l1_loss(target, reduction)
}

pub fn nll_loss(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: Reduction,
    ignore_index: i64,
) -> Tensor {
    input.nll_loss_nd(target, weight, reduction, ignore_index)
}

pub fn binary_cross_entropy(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: Reduction,
) -> Tensor {
    input.binary_cross_entropy(target, weight, reduction)
}

pub fn leaky_relu(input: &Tensor, negative_slope: f64) -> Tensor {
    input.leaky_relu_with_params(negative_slope)
}

pub fn hardtanh(input: &Tensor, min_val: f64, max_val: f64) -> Tensor {
    input.hardtanh_with_params(min_val, max_val)
}

pub fn softplus(input: &Tensor, beta: f64, threshold: f64) -> Tensor {
    input.softplus_with_params(beta, threshold)
}

pub fn normalize(input: &Tensor, p: f64, dim: i64, eps: f64) -> Tensor {
    let norm = input.linalg_vector_norm(p, &[dim][..], true, None).clamp_min(eps);
    input / norm
}

pub fn cosine_similarity(x: &Tensor, y: &Tensor, dim: i64, eps: f64) -> Tensor {
    Tensor::cosine_similarity(x, y, dim, eps)
}

pub fn pairwise_distance(x: &Tensor, y: &Tensor, p: f64, eps: f64, keepdim: bool) -> Tensor {
    Tensor::pairwise_distance(x, y, p, eps, keepdim)
}

pub fn interpolate(
    input: &Tensor,
    shape: super::ResizeShape,
    mode: super::InterpolationMode,
    align_corners: bool,
) -> Result<Tensor> {
    super::Upsample { shape, mode, align_corners }.try_forward(input)
}
