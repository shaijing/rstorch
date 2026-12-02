use crate::nn::KLReduction;
use crate::{Reduction, Result, TchError, Tensor};
use std::num::NonZeroUsize;

pub fn smooth_l1_loss(input: &Tensor, target: &Tensor, reduction: Reduction, beta: f64) -> Tensor {
    input.smooth_l1_loss(target, reduction, beta)
}

pub fn huber_loss(input: &Tensor, target: &Tensor, reduction: Reduction, delta: f64) -> Tensor {
    input.huber_loss(target, reduction, delta)
}

pub fn soft_margin_loss(input: &Tensor, target: &Tensor, reduction: Reduction) -> Tensor {
    input.soft_margin_loss(target, reduction)
}

pub fn multilabel_margin_loss(input: &Tensor, target: &Tensor, reduction: Reduction) -> Tensor {
    input.multilabel_margin_loss(target, reduction)
}

pub fn hinge_embedding_loss(
    input: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> Tensor {
    input.hinge_embedding_loss(target, margin, reduction)
}

pub fn margin_ranking_loss(
    input1: &Tensor,
    input2: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> Tensor {
    Tensor::margin_ranking_loss(input1, input2, target, margin, reduction)
}

pub fn cosine_embedding_loss(
    input1: &Tensor,
    input2: &Tensor,
    target: &Tensor,
    margin: f64,
    reduction: Reduction,
) -> Tensor {
    Tensor::cosine_embedding_loss(input1, input2, target, margin, reduction)
}

pub fn multi_margin_loss(
    input: &Tensor,
    target: &Tensor,
    p: i64,
    margin: f64,
    weight: Option<&Tensor>,
    reduction: Reduction,
) -> Tensor {
    input.multi_margin_loss(
        target,
        crate::Scalar::from(p),
        crate::Scalar::from(margin),
        weight,
        reduction,
    )
}

pub fn multilabel_soft_margin_loss(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: Reduction,
) -> Tensor {
    let loss = input.binary_cross_entropy_with_logits(target, weight, None, Reduction::None);
    reduce(loss.mean_dim(&[-1i64][..], false, None), reduction)
}

pub fn poisson_nll_loss(
    input: &Tensor,
    target: &Tensor,
    log_input: bool,
    full: bool,
    eps: f64,
    reduction: Reduction,
) -> Tensor {
    input.poisson_nll_loss(target, log_input, full, eps, reduction)
}

/// Computes Gaussian negative log-likelihood. The variance can be scalar or
/// match the input with one broadcast dimension.
pub fn gaussian_nll_loss(
    input: &Tensor,
    target: &Tensor,
    variance: &Tensor,
    full: bool,
    eps: f64,
    reduction: Reduction,
) -> Tensor {
    let shape = input.size();
    let var_shape = variance.size();
    let mut variance = if var_shape.len() + 1 == shape.len() && shape.starts_with(&var_shape) {
        variance.unsqueeze(-1).clone_with_memory_format(None)
    } else {
        assert!(
            var_shape.is_empty()
                || var_shape == shape
                || (var_shape.len() == shape.len()
                    && var_shape
                        .iter()
                        .zip(&shape)
                        .filter(|(var, size)| var != size)
                        .map(|(var, _)| *var)
                        .eq([1])),
            "variance must be scalar or match the input with one broadcast dimension"
        );
        variance.clone_with_memory_format(None)
    };
    assert!(variance.lt(0.).any().int64_value(&[]) == 0, "variance must be nonnegative");
    {
        let _guard = crate::no_grad_guard();
        let _ = variance.clamp_min_(eps);
    }
    let loss = (variance.log() + (input - target).square() / variance) * 0.5;
    reduce(if full { loss + 0.5 * (2. * std::f64::consts::PI).ln() } else { loss }, reduction)
}

pub fn kl_div(input: &Tensor, target: &Tensor, reduction: KLReduction, log_target: bool) -> Tensor {
    let native = match reduction {
        KLReduction::None => Reduction::None,
        KLReduction::Mean => Reduction::Mean,
        KLReduction::Sum | KLReduction::BatchMean => Reduction::Sum,
    };
    let output = input.kl_div(target, native, log_target);
    if matches!(reduction, KLReduction::BatchMean) && input.dim() != 0 {
        output / input.size()[0]
    } else {
        output
    }
}

pub fn ctc_loss(
    log_probs: &Tensor,
    targets: &Tensor,
    input_lengths: &Tensor,
    target_lengths: &Tensor,
    blank: i64,
    reduction: Reduction,
    zero_infinity: bool,
) -> Tensor {
    Tensor::ctc_loss_tensor(
        log_probs,
        targets,
        input_lengths,
        target_lengths,
        blank,
        reduction,
        zero_infinity,
    )
}

#[derive(Debug, Clone, Copy)]
pub struct TripletMarginOptions {
    pub margin: f64,
    pub p: f64,
    pub eps: f64,
    pub swap: bool,
    pub reduction: Reduction,
}

impl Default for TripletMarginOptions {
    fn default() -> Self {
        Self { margin: 1., p: 2., eps: 1e-6, swap: false, reduction: Reduction::Mean }
    }
}

pub fn triplet_margin_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    options: TripletMarginOptions,
) -> Tensor {
    Tensor::triplet_margin_loss(
        anchor,
        positive,
        negative,
        options.margin,
        options.p,
        options.eps,
        options.swap,
        options.reduction,
    )
}

pub fn triplet_margin_with_distance_loss(
    anchor: &Tensor,
    positive: &Tensor,
    negative: &Tensor,
    distance: impl Fn(&Tensor, &Tensor) -> Tensor,
    margin: f64,
    swap: bool,
    reduction: Reduction,
) -> Tensor {
    assert!(margin >= 0., "triplet margin must be nonnegative");
    let positive_distance = distance(anchor, positive);
    let negative_distance = distance(anchor, negative);
    let negative_distance = if swap {
        negative_distance.minimum(&distance(positive, negative))
    } else {
        negative_distance
    };
    reduce((positive_distance - negative_distance + margin).clamp_min(0.), reduction)
}

/// Weighted mean divides by the sum of the weights.
pub fn weighted_l1_loss(
    input: &Tensor,
    target: &Tensor,
    weight: &Tensor,
    reduction: Reduction,
) -> Tensor {
    weighted_loss(input, weight, input.l1_loss(target, Reduction::None), reduction, true)
}

/// Weighted mean divides by the sum of the weights.
pub fn weighted_mse_loss(
    input: &Tensor,
    target: &Tensor,
    weight: &Tensor,
    reduction: Reduction,
) -> Tensor {
    weighted_loss(input, weight, input.mse_loss(target, Reduction::None), reduction, true)
}

/// Weighted mean divides by the number of elements, as in PyTorch's Huber loss.
pub fn weighted_huber_loss(
    input: &Tensor,
    target: &Tensor,
    weight: &Tensor,
    reduction: Reduction,
    delta: f64,
) -> Tensor {
    weighted_loss(input, weight, input.huber_loss(target, Reduction::None, delta), reduction, false)
}

fn weighted_loss(
    input: &Tensor,
    weight: &Tensor,
    loss: Tensor,
    reduction: Reduction,
    normalize: bool,
) -> Tensor {
    assert_eq!(weight.size(), input.size(), "weights and input must have the same shape");
    let loss = loss * weight;
    if normalize && reduction == Reduction::Mean {
        loss.sum(None) / weight.sum(None)
    } else {
        reduce(loss, reduction)
    }
}

fn reduce(loss: Tensor, reduction: Reduction) -> Tensor {
    match reduction {
        Reduction::None => loss,
        Reduction::Sum => loss.sum(None),
        Reduction::Mean => loss.mean(None),
        Reduction::Other(_) => panic!("invalid loss reduction"),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LinearCrossEntropyOptions<'a> {
    pub linear_bias: Option<&'a Tensor>,
    pub weight: Option<&'a Tensor>,
    pub reduction: Reduction,
    pub ignore_index: i64,
    pub label_smoothing: f64,
    /// Limits the number of batch rows per block. This path supports first-order gradients.
    pub chunk_size: Option<NonZeroUsize>,
}

impl Default for LinearCrossEntropyOptions<'_> {
    fn default() -> Self {
        Self {
            linear_bias: None,
            weight: None,
            reduction: Reduction::Mean,
            ignore_index: -100,
            label_smoothing: 0.,
            chunk_size: None,
        }
    }
}

/// Projects features to logits and applies cross entropy. The first weight
/// dimension is the class axis; any middle dimensions become spatial axes.
pub fn linear_cross_entropy(
    input: &Tensor,
    linear_weight: &Tensor,
    target: &Tensor,
    options: LinearCrossEntropyOptions<'_>,
) -> Result<Tensor> {
    if !matches!(input.dim(), 1 | 2) || linear_weight.dim() < 2 {
        return Err(TchError::Shape(
            "linear cross-entropy expects vector or matrix input and weight of rank at least two"
                .into(),
        ));
    }
    let weight_shape = linear_weight.size();
    let (features, logit_shape) = weight_shape.split_last().unwrap();
    let outputs = logit_shape
        .iter()
        .try_fold(1i64, |count, &size| count.checked_mul(size))
        .ok_or_else(|| TchError::Shape("linear cross-entropy output size overflow".into()))?;
    let linear_weight = linear_weight.f_reshape([outputs, *features])?;
    let linear_bias = options.linear_bias.map(|bias| bias.f_reshape([outputs])).transpose()?;
    let unbatched = input.dim() == 1;
    let input = if unbatched { input.f_unsqueeze(0)? } else { input.shallow_clone() };
    let batch = input.size()[0];
    let mut shape = vec![batch];
    shape.extend(logit_shape);
    let target = if unbatched { target.f_unsqueeze(0)? } else { target.shallow_clone() };
    let loss = if let Some(chunk) =
        options.chunk_size.filter(|size| i64::try_from(size.get()).is_ok_and(|size| size < batch))
    {
        let mut expected = shape.clone();
        if !target.f_is_floating_point()? {
            expected.remove(1);
        }
        if target.size() != expected {
            return Err(TchError::Shape("linear cross-entropy target has the wrong shape".into()));
        }
        let optional =
            |tensor: Option<&Tensor>| tensor.map_or(std::ptr::null_mut(), |t| t.c_tensor);
        let c_tensor = unsafe_torch_err!(torch_sys::at_linear_cross_entropy_chunked(
            input.c_tensor,
            linear_weight.c_tensor,
            optional(linear_bias.as_ref()),
            target.c_tensor,
            optional(options.weight),
            shape.as_ptr(),
            shape.len(),
            chunk.get() as i64,
            options.reduction.to_int(),
            options.ignore_index,
            options.label_smoothing,
        ));
        Tensor { c_tensor }
    } else {
        let logits = input.f_linear(&linear_weight, linear_bias.as_ref())?.f_reshape(&shape[..])?;
        logits.f_cross_entropy_loss(
            &target,
            options.weight,
            options.reduction,
            options.ignore_index,
            options.label_smoothing,
        )?
    };
    if unbatched && options.reduction == Reduction::None {
        loss.f_squeeze_dim(0)
    } else {
        Ok(loss)
    }
}
