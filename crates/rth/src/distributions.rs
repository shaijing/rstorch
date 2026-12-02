//! Tensor-valued probability distributions with explicit sample and event dimensions.

use crate::{Kind, Result, RthError, Tensor};

pub trait Distribution {
    fn batch_shape(&self) -> Vec<i64>;
    fn event_shape(&self) -> Vec<i64> {
        Vec::new()
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor>;

    /// Samples without recording an autograd graph.
    fn sample(&self, shape: &[i64]) -> Result<Tensor> {
        crate::no_grad(|| self.rsample(shape))
    }

    /// Samples with a differentiable path to the distribution parameters.
    fn rsample(&self, _shape: &[i64]) -> Result<Tensor> {
        Err(error("this distribution does not support reparameterized sampling"))
    }
}

pub trait KlDivergence<Rhs = Self> {
    fn kl_divergence(&self, rhs: &Rhs) -> Result<Tensor>;
}

pub fn kl_divergence<P: KlDivergence<Q>, Q>(p: &P, q: &Q) -> Result<Tensor> {
    p.kl_divergence(q)
}

fn error(message: &str) -> RthError {
    RthError::Torch(message.into())
}

fn check(t: &Tensor, message: &str) -> Result<()> {
    if t.f_all()?.f_int64_value(&[])? == 0 {
        Err(error(message))
    } else {
        Ok(())
    }
}

fn finite(t: &Tensor) -> Result<()> {
    if !t.f_is_floating_point()? {
        return Err(error("distribution parameters must be floating point"));
    }
    check(&t.f_isfinite()?, "distribution parameters must be finite")
}

fn positive(t: &Tensor) -> Result<()> {
    finite(t)?;
    check(&t.f_gt(0.)?, "distribution parameter must be positive")
}

fn pair(x: &Tensor, y: &Tensor) -> Result<(Tensor, Tensor)> {
    let mut parts = Tensor::f_broadcast_tensors(&[x, y])?.into_iter();
    Ok((parts.next().unwrap(), parts.next().unwrap()))
}

fn expanded(t: &Tensor, shape: &[i64]) -> Result<Tensor> {
    let mut size = shape.to_vec();
    size.extend(t.size());
    t.f_expand(&size[..], false)
}

fn noise(t: &Tensor, shape: &[i64], normal: bool) -> Result<Tensor> {
    let mut size = shape.to_vec();
    size.extend(t.size());
    let options = (t.kind(), t.device());
    if normal {
        Tensor::f_randn(size, options)
    } else {
        Tensor::f_rand(size, options)
    }
}

#[derive(Debug)]
pub struct Normal {
    loc: Tensor,
    scale: Tensor,
}

impl Normal {
    pub fn new(loc: &Tensor, scale: &Tensor) -> Result<Self> {
        finite(loc)?;
        positive(scale)?;
        let (loc, scale) = pair(loc, scale)?;
        Ok(Self { loc, scale })
    }
}

impl Distribution for Normal {
    fn batch_shape(&self) -> Vec<i64> {
        self.loc.size()
    }
    fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        self.loc.f_add(&self.scale.f_mul(&noise(&self.loc, shape, true)?)?)
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        value
            .f_sub(&self.loc)?
            .f_div(&self.scale)?
            .f_square()?
            .f_mul_scalar(-0.5)?
            .f_sub(&self.scale.f_log()?)?
            .f_sub_scalar(0.5 * std::f64::consts::TAU.ln())
    }
}

impl KlDivergence for Normal {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        let ratio = self.scale.f_div(&rhs.scale)?;
        let mean = self.loc.f_sub(&rhs.loc)?.f_div(&rhs.scale)?;
        ratio
            .f_square()?
            .f_add(&mean.f_square()?)?
            .f_sub_scalar(1.)?
            .f_mul_scalar(0.5)?
            .f_sub(&ratio.f_log()?)
    }
}

#[derive(Debug)]
pub struct Uniform {
    low: Tensor,
    high: Tensor,
}

impl Uniform {
    pub fn new(low: &Tensor, high: &Tensor) -> Result<Self> {
        finite(low)?;
        finite(high)?;
        let (low, high) = pair(low, high)?;
        check(&high.f_gt_tensor(&low)?, "Uniform requires high > low")?;
        Ok(Self { low, high })
    }
}

impl Distribution for Uniform {
    fn batch_shape(&self) -> Vec<i64> {
        self.low.size()
    }
    fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        self.low.f_add(&self.high.f_sub(&self.low)?.f_mul(&noise(&self.low, shape, false)?)?)
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        let invalid =
            value.f_lt_tensor(&self.low)?.f_logical_or(&value.f_ge_tensor(&self.high)?)?;
        self.high.f_sub(&self.low)?.f_log()?.f_neg()?.f_masked_fill(&invalid, f64::NEG_INFINITY)
    }
}

impl KlDivergence for Uniform {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        let outside =
            self.low.f_lt_tensor(&rhs.low)?.f_logical_or(&self.high.f_gt_tensor(&rhs.high)?)?;
        rhs.high
            .f_sub(&rhs.low)?
            .f_log()?
            .f_sub(&self.high.f_sub(&self.low)?.f_log()?)?
            .f_masked_fill(&outside, f64::INFINITY)
    }
}

#[derive(Debug)]
pub struct Exponential {
    rate: Tensor,
}

impl Exponential {
    pub fn new(rate: &Tensor) -> Result<Self> {
        positive(rate)?;
        Ok(Self { rate: rate.shallow_clone() })
    }
}

impl Distribution for Exponential {
    fn batch_shape(&self) -> Vec<i64> {
        self.rate.size()
    }
    fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        noise(&self.rate, shape, false)?.f_neg()?.f_log1p()?.f_neg()?.f_div(&self.rate)
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        self.rate
            .f_log()?
            .f_sub(&self.rate.f_mul(value)?)?
            .f_masked_fill(&value.f_lt(0.)?, f64::NEG_INFINITY)
    }
}

impl KlDivergence for Exponential {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        let ratio = rhs.rate.f_div(&self.rate)?;
        ratio.f_sub_scalar(1.)?.f_sub(&ratio.f_log()?)
    }
}

#[derive(Debug)]
pub struct Bernoulli {
    probs: Tensor,
}

impl Bernoulli {
    pub fn new(probs: &Tensor) -> Result<Self> {
        finite(probs)?;
        check(
            &probs.f_ge(0.)?.f_logical_and(&probs.f_le(1.)?)?,
            "Bernoulli probabilities must be in [0, 1]",
        )?;
        Ok(Self { probs: probs.shallow_clone() })
    }
}

fn complement(value: &Tensor) -> Result<Tensor> {
    value.f_neg()?.f_add_scalar(1.)
}

impl Distribution for Bernoulli {
    fn batch_shape(&self) -> Vec<i64> {
        self.probs.size()
    }
    fn sample(&self, shape: &[i64]) -> Result<Tensor> {
        crate::no_grad(|| expanded(&self.probs, shape)?.f_bernoulli())
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        let invalid = value.f_ne(0.)?.f_logical_and(&value.f_ne(1.)?)?;
        let value = value.f_to_kind(self.probs.kind())?;
        value
            .f_xlogy(&self.probs)?
            .f_add(&complement(&value)?.f_xlogy(&complement(&self.probs)?)?)?
            .f_masked_fill(&invalid, f64::NEG_INFINITY)
    }
}

impl KlDivergence for Bernoulli {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        discrete_kl(&self.probs, &rhs.probs)?
            .f_add(&discrete_kl(&complement(&self.probs)?, &complement(&rhs.probs)?)?)
    }
}

fn discrete_kl(p: &Tensor, q: &Tensor) -> Result<Tensor> {
    p.f_xlogy(p)?.f_sub(&p.f_xlogy(q)?)
}

#[derive(Debug)]
pub struct Categorical {
    probs: Tensor,
}

impl Categorical {
    pub fn new(probs: &Tensor) -> Result<Self> {
        finite(probs)?;
        if probs.dim() == 0 || probs.size().last() == Some(&0) {
            return Err(error("Categorical requires a nonempty category dimension"));
        }
        check(&probs.f_ge(0.)?, "Categorical probabilities must be nonnegative")?;
        let sum = probs.f_sum_dim_intlist(&[-1i64][..], true, None)?;
        positive(&sum)?;
        Ok(Self { probs: probs.f_div(&sum)? })
    }
}

impl Distribution for Categorical {
    fn batch_shape(&self) -> Vec<i64> {
        let mut shape = self.probs.size();
        shape.pop();
        shape
    }
    fn sample(&self, shape: &[i64]) -> Result<Tensor> {
        crate::no_grad(|| {
            let probs = expanded(&self.probs, shape)?;
            let mut output = probs.size();
            let categories = output.pop().unwrap();
            if probs.numel() == 0 {
                return Tensor::f_empty(output, (Kind::Int64, probs.device()));
            }
            probs.f_reshape([-1, categories])?.f_multinomial(1, true)?.f_reshape(output)
        })
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        let indices = value.f_to_kind(Kind::Int64)?;
        let upper = self.probs.size().last().copied().unwrap() - 1;
        let valid = indices
            .f_ge(0)?
            .f_logical_and(&indices.f_le(upper)?)?
            .f_logical_and(&value.f_eq_tensor(&indices)?)?;
        let (indices, probs) = pair(&indices.f_clamp(0, upper)?.f_unsqueeze(-1)?, &self.probs)?;
        probs
            .f_gather(-1, &indices.f_narrow(-1, 0, 1)?, false)?
            .f_squeeze_dim(-1)?
            .f_log()?
            .f_masked_fill(&valid.f_logical_not()?, f64::NEG_INFINITY)
    }
}

impl KlDivergence for Categorical {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        if self.probs.size().last() != rhs.probs.size().last() {
            return Err(error("Categorical KL requires matching category counts"));
        }
        discrete_kl(&self.probs, &rhs.probs)?.f_sum_dim_intlist(&[-1i64][..], false, None)
    }
}

#[derive(Debug)]
pub struct Gamma {
    concentration: Tensor,
    rate: Tensor,
}

impl Gamma {
    pub fn new(concentration: &Tensor, rate: &Tensor) -> Result<Self> {
        positive(concentration)?;
        positive(rate)?;
        let (concentration, rate) = pair(concentration, rate)?;
        Ok(Self { concentration, rate })
    }
}

impl Distribution for Gamma {
    fn batch_shape(&self) -> Vec<i64> {
        self.concentration.size()
    }
    fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        expanded(&self.concentration, shape)?.f_internal_standard_gamma()?.f_div(&self.rate)
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        let valid = value.f_ge(0.)?;
        let x = value.f_masked_fill(&valid.f_logical_not()?, 1.)?;
        self.concentration
            .f_mul(&self.rate.f_log()?)?
            .f_add(&self.concentration.f_sub_scalar(1.)?.f_xlogy(&x)?)?
            .f_sub(&self.rate.f_mul(&x)?)?
            .f_sub(&self.concentration.f_lgamma()?)?
            .f_masked_fill(&valid.f_logical_not()?, f64::NEG_INFINITY)
    }
}

impl KlDivergence for Gamma {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        let ratio = rhs.rate.f_div(&self.rate)?;
        self.concentration
            .f_sub(&rhs.concentration)?
            .f_mul(&self.concentration.f_digamma()?)?
            .f_add(&rhs.concentration.f_lgamma()?)?
            .f_sub(&self.concentration.f_lgamma()?)?
            .f_sub(&rhs.concentration.f_mul(&ratio.f_log()?)?)?
            .f_add(&self.concentration.f_mul(&ratio.f_sub_scalar(1.)?)?)
    }
}

#[derive(Debug)]
pub struct Dirichlet {
    concentration: Tensor,
}

impl Dirichlet {
    pub fn new(concentration: &Tensor) -> Result<Self> {
        positive(concentration)?;
        if concentration.dim() == 0 || concentration.size().last() == Some(&0) {
            return Err(error("Dirichlet requires a nonempty event dimension"));
        }
        Ok(Self { concentration: concentration.shallow_clone() })
    }
}

fn event_sum(t: &Tensor, keepdim: bool) -> Result<Tensor> {
    t.f_sum_dim_intlist(&[-1i64][..], keepdim, None)
}

impl Distribution for Dirichlet {
    fn batch_shape(&self) -> Vec<i64> {
        let mut shape = self.concentration.size();
        shape.pop();
        shape
    }
    fn event_shape(&self) -> Vec<i64> {
        vec![*self.concentration.size().last().unwrap()]
    }
    fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        let gamma = expanded(&self.concentration, shape)?.f_internal_standard_gamma()?;
        gamma.f_div(&event_sum(&gamma, true)?)
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        if value.size().last() != self.event_shape().last() {
            return Err(error("Dirichlet value has the wrong event size"));
        }
        let valid = value
            .f_ge(0.)?
            .f_all_dim(-1, false)?
            .f_logical_and(&event_sum(value, false)?.f_sub_scalar(1.)?.f_abs()?.f_le(1e-6)?)?;
        let positive = value.f_masked_fill(&value.f_lt(0.)?, 1.)?;
        event_sum(&self.concentration.f_sub_scalar(1.)?.f_xlogy(&positive)?, false)?
            .f_add(&event_sum(&self.concentration, false)?.f_lgamma()?)?
            .f_sub(&event_sum(&self.concentration.f_lgamma()?, false)?)?
            .f_masked_fill(&valid.f_logical_not()?, f64::NEG_INFINITY)
    }
}

impl KlDivergence for Dirichlet {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        if self.event_shape() != rhs.event_shape() {
            return Err(error("Dirichlet KL requires matching event sizes"));
        }
        let a = &self.concentration;
        let b = &rhs.concentration;
        let sum_a = event_sum(a, true)?;
        let sum_b = event_sum(b, true)?;
        let term = a.f_sub(b)?.f_mul(&a.f_digamma()?.f_sub(&sum_a.f_digamma()?)?)?;
        event_sum(&term.f_add(&b.f_lgamma()?)?.f_sub(&a.f_lgamma()?)?, false)?
            .f_add(&sum_a.f_lgamma()?.f_squeeze_dim(-1)?)?
            .f_sub(&sum_b.f_lgamma()?.f_squeeze_dim(-1)?)
    }
}

#[derive(Debug)]
pub struct Beta {
    dirichlet: Dirichlet,
}

impl Beta {
    pub fn new(concentration1: &Tensor, concentration0: &Tensor) -> Result<Self> {
        let (a, b) = pair(concentration1, concentration0)?;
        Ok(Self { dirichlet: Dirichlet::new(&Tensor::f_stack(&[a, b], -1)?)? })
    }
}

impl Distribution for Beta {
    fn batch_shape(&self) -> Vec<i64> {
        self.dirichlet.batch_shape()
    }
    fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        self.dirichlet.rsample(shape)?.f_select(-1, 0)
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        self.dirichlet.log_prob(&Tensor::f_stack(&[value, &complement(value)?], -1)?)
    }
}

impl KlDivergence for Beta {
    fn kl_divergence(&self, rhs: &Self) -> Result<Tensor> {
        self.dirichlet.kl_divergence(&rhs.dirichlet)
    }
}

/// Scalar bijections applied independently to each element of a sample.
pub trait Transform {
    fn forward(&self, input: &Tensor) -> Result<Tensor>;
    /// Returns a safe inverse, its forward log-Jacobian, and a validity mask.
    fn inverse(&self, output: &Tensor) -> Result<(Tensor, Tensor, Tensor)>;
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineTransform {
    loc: f64,
    scale: f64,
}

impl AffineTransform {
    pub fn new(loc: f64, scale: f64) -> Result<Self> {
        if !loc.is_finite() || !scale.is_finite() || scale == 0. {
            return Err(error(
                "affine transform requires finite location and nonzero finite scale",
            ));
        }
        Ok(Self { loc, scale })
    }
}

impl Transform for AffineTransform {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.f_mul_scalar(self.scale)?.f_add_scalar(self.loc)
    }
    fn inverse(&self, output: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        Ok((
            output.f_sub_scalar(self.loc)?.f_div_scalar(self.scale)?,
            output.f_full_like(self.scale.abs().ln())?,
            output.f_isfinite()?,
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpTransform;

impl Transform for ExpTransform {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.f_exp()
    }
    fn inverse(&self, output: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let valid = output.f_gt(0.)?;
        let inverse = output.f_masked_fill(&valid.f_logical_not()?, 1.)?.f_log()?;
        Ok((inverse.shallow_clone(), inverse, valid))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComposeTransform<A, B>(pub A, pub B);

impl<A: Transform, B: Transform> Transform for ComposeTransform<A, B> {
    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.1.forward(&self.0.forward(input)?)
    }
    fn inverse(&self, output: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let (middle, second, valid_second) = self.1.inverse(output)?;
        let (input, first, valid_first) = self.0.inverse(&middle)?;
        Ok((input, first.f_add(&second)?, valid_first.f_logical_and(&valid_second)?))
    }
}

#[derive(Debug)]
pub struct Transformed<D, T> {
    pub base: D,
    pub transform: T,
}

impl<D: Distribution, T: Transform> Distribution for Transformed<D, T> {
    fn batch_shape(&self) -> Vec<i64> {
        self.base.batch_shape()
    }
    fn event_shape(&self) -> Vec<i64> {
        self.base.event_shape()
    }
    fn sample(&self, shape: &[i64]) -> Result<Tensor> {
        crate::no_grad(|| self.transform.forward(&self.base.sample(shape)?))
    }
    fn rsample(&self, shape: &[i64]) -> Result<Tensor> {
        self.transform.forward(&self.base.rsample(shape)?)
    }
    fn log_prob(&self, value: &Tensor) -> Result<Tensor> {
        let (inverse, mut log_det, mut valid) = self.transform.inverse(value)?;
        for _ in self.event_shape() {
            log_det = event_sum(&log_det, false)?;
            valid = valid.f_all_dim(-1, false)?;
        }
        self.base
            .log_prob(&inverse)?
            .f_sub(&log_det)?
            .f_masked_fill(&valid.f_logical_not()?, f64::NEG_INFINITY)
    }
}

impl<P: KlDivergence<Q>, Q, T: PartialEq> KlDivergence<Transformed<Q, T>> for Transformed<P, T> {
    fn kl_divergence(&self, rhs: &Transformed<Q, T>) -> Result<Tensor> {
        if self.transform != rhs.transform {
            return Err(error("transformed KL requires identical transforms"));
        }
        self.base.kl_divergence(&rhs.base)
    }
}
