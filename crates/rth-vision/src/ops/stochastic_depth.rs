//! Stochastic depth for residual branches.

use rth::{nn::ModuleT, Result, Tensor};

use super::{check_probability, invalid};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StochasticDepthMode {
    /// Apply one randomly sampled multiplier to the entire batch.
    Batch,
    /// Apply one independently sampled multiplier per batch row.
    Row,
}

/// Randomly drops residual branches and scales survivors by `1 / (1 - p)`.
pub fn stochastic_depth(
    input: &Tensor,
    p: f64,
    mode: StochasticDepthMode,
    training: bool,
) -> Result<Tensor> {
    check_probability(p)?;
    if !training || p == 0.0 {
        return Ok(input.shallow_clone());
    }
    if !input.f_is_floating_point()? {
        return Err(invalid("stochastic depth requires floating-point features"));
    }
    let mut shape = vec![1; input.dim()];
    if mode == StochasticDepthMode::Row {
        let first =
            shape.first_mut().ok_or_else(|| invalid("row mode requires a batch dimension"))?;
        *first = input.size()[0];
    }
    let survival = 1.0 - p;
    let mut noise = Tensor::f_empty(shape, (input.f_kind()?, input.device()))?;
    let noise = noise.f_bernoulli_float_(survival)?;
    if survival == 0.0 {
        input.f_mul(&noise)
    } else {
        input.f_mul(&noise.f_div_scalar(survival)?)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StochasticDepth {
    pub p: f64,
    pub mode: StochasticDepthMode,
}

impl StochasticDepth {
    pub fn new(p: f64, mode: StochasticDepthMode) -> Result<Self> {
        check_probability(p)?;
        Ok(Self { p, mode })
    }
}

impl ModuleT for StochasticDepth {
    fn forward_t(&self, input: &Tensor, training: bool) -> Tensor {
        stochastic_depth(input, self.p, self.mode, training).expect("stochastic depth")
    }
}
