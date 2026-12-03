//! Vision operators and layers built on rstorch tensors.

pub mod boxes;
pub mod deform_conv;
pub mod drop_block;
pub mod feature_pyramid_network;
pub mod focal_loss;
pub mod misc;
pub mod onnx;
pub mod roi;
pub mod stochastic_depth;

pub use boxes::*;
pub use deform_conv::{deform_conv2d, DeformConv2d, DeformConv2dConfig};
pub use drop_block::*;
pub use feature_pyramid_network::{
    ExtraFpnBlock, FeaturePyramidNetwork, LastLevelMaxPool, LastLevelP6P7,
};
pub use focal_loss::sigmoid_focal_loss;
pub use misc::*;
pub use roi::*;
pub use stochastic_depth::{stochastic_depth, StochasticDepth, StochasticDepthMode};

fn invalid(message: impl Into<String>) -> rth::RthError {
    std::io::Error::new(std::io::ErrorKind::InvalidInput, message.into()).into()
}

fn check_probability(p: f64) -> rth::Result<()> {
    if !(0.0..=1.0).contains(&p) {
        return Err(invalid("probability must be in [0, 1]"));
    }
    Ok(())
}
