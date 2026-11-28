//! A linear fully-connected layer.
use crate::Tensor;
use std::borrow::Borrow;

/// Configuration for a linear layer.
#[derive(Debug, Clone, Copy)]
pub struct LinearConfig {
    pub ws_init: crate::nn::Init,
    pub bs_init: Option<crate::nn::Init>,
    pub bias: bool,
}

impl Default for LinearConfig {
    fn default() -> Self {
        LinearConfig {
            ws_init: crate::nn::init::DEFAULT_KAIMING_UNIFORM,
            bs_init: None,
            bias: true,
        }
    }
}

/// A linear fully-connected layer.
#[derive(Debug)]
pub struct Linear {
    pub ws: Tensor,
    pub bs: Option<Tensor>,
}

/// Creates a new linear layer.
pub fn linear<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    in_dim: i64,
    out_dim: i64,
    c: LinearConfig,
) -> Linear {
    let vs = vs.borrow();
    let bs = if c.bias {
        let bs_init = c.bs_init.unwrap_or_else(|| {
            let bound = 1.0 / (in_dim as f64).sqrt();
            crate::nn::Init::Uniform { lo: -bound, up: bound }
        });
        Some(vs.var("bias", &[out_dim], bs_init))
    } else {
        None
    };

    Linear { ws: vs.var("weight", &[out_dim, in_dim], c.ws_init), bs }
}

impl super::module::Module for Linear {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.linear(&self.ws, self.bs.as_ref())
    }
}

#[test]
fn matches_pytorch() {
    use crate::nn::Module;

    let input = Tensor::read_npy("tests/linear/in.npy").unwrap();
    let expected_output = Tensor::read_npy("tests/linear/out.npy").unwrap();
    let ws = Tensor::read_npy("tests/linear/ws.npy").unwrap();
    let bs = Some(Tensor::read_npy("tests/linear/bs.npy").unwrap());

    let original_output =
        if let Some(bias) = &bs { input.matmul(&ws.tr()) + bias } else { input.matmul(&ws.tr()) };

    let linear = Linear { ws, bs };
    let output = linear.forward(&input);

    let delta_output: f32 = (&output - &expected_output).norm().try_into().unwrap();
    let delta_original: f32 = (&original_output - &expected_output).norm().try_into().unwrap();

    // The `matmul()` implementation is close, but `linear()` is at least as close or closer.
    assert!(output.allclose(&expected_output, 1e-5, 1e-8, false));
    assert!(delta_output <= delta_original);
}

/// A bilinear transformation of two tensors.
#[derive(Debug)]
pub struct Bilinear {
    pub ws: Tensor,
    pub bs: Option<Tensor>,
}

pub fn bilinear<'a>(
    vs: impl Borrow<crate::nn::Path<'a>>,
    in1: i64,
    in2: i64,
    out: i64,
    bias: bool,
) -> Bilinear {
    assert!(in1 > 0 && in2 > 0 && out > 0, "bilinear dimensions must be positive");
    let vs = vs.borrow();
    let bound = (in1 as f64).sqrt().recip();
    let init = crate::nn::Init::Uniform { lo: -bound, up: bound };
    Bilinear {
        ws: vs.var("weight", &[out, in1, in2], init),
        bs: bias.then(|| vs.var("bias", &[out], init)),
    }
}

impl Bilinear {
    pub fn forward(&self, input1: &Tensor, input2: &Tensor) -> Tensor {
        Tensor::bilinear(input1, input2, &self.ws, self.bs.as_ref())
    }
}
