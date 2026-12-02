//! Activation layers.

use super::Module;
use crate::{nn::Path, Tensor};
use std::borrow::Borrow;

#[derive(Debug, Default, Clone, Copy)]
pub struct ReLU;

impl Module for ReLU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.relu()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct ReLU6;

impl Module for ReLU6 {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.relu6()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Sigmoid;

impl Module for Sigmoid {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.sigmoid()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Tanh;

impl Module for Tanh {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.tanh()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct LogSigmoid;

impl Module for LogSigmoid {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.log_sigmoid()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SiLU;

impl Module for SiLU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.silu()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Mish;

impl Module for Mish {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.mish()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct SELU;

impl Module for SELU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.selu()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Hardsigmoid;

impl Module for Hardsigmoid {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.hardsigmoid()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Hardswish;

impl Module for Hardswish {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.hardswish()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Tanhshrink;

impl Module for Tanhshrink {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs - xs.tanh()
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Softsign;

impl Module for Softsign {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs / (xs.abs() + 1.)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub enum GeluApproximation {
    #[default]
    None,
    Tanh,
}

impl GeluApproximation {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Tanh => "tanh",
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GELU {
    pub approximate: GeluApproximation,
}

impl Default for GELU {
    fn default() -> Self {
        Self { approximate: GeluApproximation::None }
    }
}

impl Module for GELU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.gelu(self.approximate.as_str())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LeakyReLU {
    pub negative_slope: f64,
}

impl Default for LeakyReLU {
    fn default() -> Self {
        Self { negative_slope: 0.01 }
    }
}

impl Module for LeakyReLU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.leaky_relu_with_params(self.negative_slope)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ELU {
    pub alpha: f64,
}

impl Default for ELU {
    fn default() -> Self {
        Self { alpha: 1. }
    }
}

impl Module for ELU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.elu_with_params(self.alpha, 1., 1.)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CELU {
    pub alpha: f64,
}

impl Default for CELU {
    fn default() -> Self {
        Self { alpha: 1. }
    }
}

impl Module for CELU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.celu_with_params(self.alpha)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Hardtanh {
    pub min_val: f64,
    pub max_val: f64,
}

impl Default for Hardtanh {
    fn default() -> Self {
        Self { min_val: -1., max_val: 1. }
    }
}

impl Module for Hardtanh {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.hardtanh_with_params(self.min_val, self.max_val)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Softplus {
    pub beta: f64,
    pub threshold: f64,
}

impl Default for Softplus {
    fn default() -> Self {
        Self { beta: 1., threshold: 20. }
    }
}

impl Module for Softplus {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.softplus_with_params(self.beta, self.threshold)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Threshold {
    pub threshold: f64,
    pub value: f64,
}

impl Module for Threshold {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.threshold(self.threshold, self.value)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GLU {
    pub dim: i64,
}

impl Default for GLU {
    fn default() -> Self {
        Self { dim: -1 }
    }
}

impl Module for GLU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.glu(self.dim)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Softmax {
    pub dim: i64,
}

impl Module for Softmax {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.softmax(self.dim, None)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LogSoftmax {
    pub dim: i64,
}

impl Module for LogSoftmax {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.log_softmax(self.dim, None)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Softmin {
    pub dim: i64,
}

impl Module for Softmin {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.neg().softmax(self.dim, None)
    }
}

#[derive(Debug)]
pub struct PReLU {
    pub ws: Tensor,
}

pub fn prelu<'a>(vs: impl Borrow<Path<'a>>, num_parameters: i64, init: f64) -> PReLU {
    assert!(num_parameters > 0, "PReLU requires at least one parameter");
    PReLU { ws: vs.borrow().var("weight", &[num_parameters], crate::nn::Init::Const(init)) }
}

impl Module for PReLU {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.prelu(&self.ws)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Hardshrink {
    pub lambd: f64,
}

impl Default for Hardshrink {
    fn default() -> Self {
        Self { lambd: 0.5 }
    }
}

impl Module for Hardshrink {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.hardshrink_with_params(self.lambd)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Softshrink {
    pub lambd: f64,
}

impl Default for Softshrink {
    fn default() -> Self {
        Self { lambd: 0.5 }
    }
}

impl Module for Softshrink {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.softshrink_with_params(self.lambd)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RReLU {
    pub lower: f64,
    pub upper: f64,
}

impl Default for RReLU {
    fn default() -> Self {
        Self { lower: 1. / 8., upper: 1. / 3. }
    }
}

impl super::ModuleT for RReLU {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        xs.rrelu_with_generator(self.lower, self.upper, train, None)
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct Softmax2d;

impl Module for Softmax2d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        assert!(matches!(xs.dim(), 3 | 4), "Softmax2d expects rank three or four");
        xs.softmax(-3, None)
    }
}
