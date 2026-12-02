//! Utilities for training parameters and preparing inference layers.

mod clip;
mod fusion;
mod parametrizations;
pub mod rnn;
mod vector;

pub use clip::{
    clip_grad_norm, clip_grad_value, clip_grads_with_norm, get_total_norm, ClipGradNormOptions,
};
pub use fusion::{
    fuse_conv_bn_eval, fuse_conv_bn_weights, fuse_linear_bn_eval, fuse_linear_bn_weights,
    BatchNormState,
};
pub use parametrizations::{
    spectral_norm, weight_norm, SpectralNorm, SpectralNormOptions, WeightNorm,
};
pub use rnn::PackedSequence;
pub use vector::{parameters_to_vector, vector_to_parameters};
