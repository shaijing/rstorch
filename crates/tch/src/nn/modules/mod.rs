//! Neural-network layers, module traits, and containers.

mod activation;
mod adaptive;
mod attention;
mod batch_norm;
mod container;
mod conv;
mod conv_transpose;
mod distance;
mod dropout;
mod func;
mod group_norm;
mod hooks;
mod layer_norm;
mod lazy;
mod linear;
mod loss;
mod module;
mod normalization;
mod pooling;
mod reshape;
mod rnn;
mod sparse;
mod sync_batch_norm;
mod transformer;
mod upsampling;

pub use activation::*;
pub use adaptive::*;
pub use attention::*;
pub use batch_norm::*;
pub use container::*;
pub use conv::*;
pub use conv_transpose::*;
pub use distance::*;
pub use dropout::*;
pub use func::*;
pub use group_norm::*;
pub use hooks::*;
pub use layer_norm::*;
pub use lazy::*;
pub use linear::*;
pub use loss::*;
pub use module::{Module, ModuleT};
pub use normalization::*;
pub use pooling::*;
pub use reshape::*;
pub use rnn::*;
pub use sparse::*;
pub use sync_batch_norm::*;
pub use transformer::*;
pub use upsampling::*;

/// An identity layer. This just propagates its tensor input as output.
#[derive(Debug)]
pub struct Id();

impl ModuleT for Id {
    fn forward_t(&self, xs: &crate::Tensor, _train: bool) -> crate::Tensor {
        xs.shallow_clone()
    }
}

impl Module for crate::CModule {
    fn forward(&self, xs: &crate::Tensor) -> crate::Tensor {
        self.forward_ts(&[xs]).unwrap()
    }
}

impl ModuleT for crate::TrainableCModule {
    fn forward_t(&self, xs: &crate::Tensor, _train: bool) -> crate::Tensor {
        self.inner.forward_ts(&[xs]).unwrap()
    }
}
