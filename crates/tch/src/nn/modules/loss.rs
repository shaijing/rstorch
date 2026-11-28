//! Loss modules take predictions and targets separately.

use super::super::functional;
use crate::{Reduction, Tensor};

pub trait Loss: std::fmt::Debug + Send {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor;
}

macro_rules! reduced_loss {
    ($name:ident, $method:ident $(, $field:ident = $default:expr)?) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            pub reduction: Reduction,
            $(pub $field: f64,)?
        }
        impl Default for $name {
            fn default() -> Self {
                Self { reduction: Reduction::Mean, $($field: $default,)? }
            }
        }
        impl Loss for $name {
            fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
                input.$method(target, self.reduction $(, self.$field)?)
            }
        }
    };
}

reduced_loss!(L1Loss, l1_loss);
reduced_loss!(MSELoss, mse_loss);
reduced_loss!(SmoothL1Loss, smooth_l1_loss, beta = 1.);
reduced_loss!(HuberLoss, huber_loss, delta = 1.);
reduced_loss!(SoftMarginLoss, soft_margin_loss);

#[derive(Debug)]
pub struct NLLLoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
    pub ignore_index: i64,
}

impl Default for NLLLoss {
    fn default() -> Self {
        Self { weight: None, reduction: Reduction::Mean, ignore_index: -100 }
    }
}

impl Loss for NLLLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        functional::nll_loss(input, target, self.weight.as_ref(), self.reduction, self.ignore_index)
    }
}

#[derive(Debug)]
pub struct CrossEntropyLoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
    pub ignore_index: i64,
    pub label_smoothing: f64,
}

impl Default for CrossEntropyLoss {
    fn default() -> Self {
        Self { weight: None, reduction: Reduction::Mean, ignore_index: -100, label_smoothing: 0. }
    }
}

impl Loss for CrossEntropyLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        functional::cross_entropy(
            input,
            target,
            self.weight.as_ref(),
            self.reduction,
            self.ignore_index,
            self.label_smoothing,
        )
    }
}

#[derive(Debug)]
pub struct BCELoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
}

impl Default for BCELoss {
    fn default() -> Self {
        Self { weight: None, reduction: Reduction::Mean }
    }
}

impl Loss for BCELoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        functional::binary_cross_entropy(input, target, self.weight.as_ref(), self.reduction)
    }
}

#[derive(Debug)]
pub struct BCEWithLogitsLoss {
    pub weight: Option<Tensor>,
    pub pos_weight: Option<Tensor>,
    pub reduction: Reduction,
}

impl Default for BCEWithLogitsLoss {
    fn default() -> Self {
        Self { weight: None, pos_weight: None, reduction: Reduction::Mean }
    }
}

impl Loss for BCEWithLogitsLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        functional::binary_cross_entropy_with_logits(
            input,
            target,
            self.weight.as_ref(),
            self.pos_weight.as_ref(),
            self.reduction,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub enum KLReduction {
    None,
    Mean,
    Sum,
    BatchMean,
}

#[derive(Debug, Clone, Copy)]
pub struct KLDivLoss {
    pub reduction: KLReduction,
    pub log_target: bool,
}

impl Default for KLDivLoss {
    fn default() -> Self {
        Self { reduction: KLReduction::Mean, log_target: false }
    }
}

impl Loss for KLDivLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        let reduction = match self.reduction {
            KLReduction::None => Reduction::None,
            KLReduction::Mean => Reduction::Mean,
            KLReduction::Sum | KLReduction::BatchMean => Reduction::Sum,
        };
        let output = input.kl_div(target, reduction, self.log_target);
        if matches!(self.reduction, KLReduction::BatchMean) && input.dim() != 0 {
            output / input.size()[0]
        } else {
            output
        }
    }
}

reduced_loss!(MultiLabelMarginLoss, multilabel_margin_loss);

#[derive(Debug, Clone, Copy)]
pub struct PoissonNLLLoss {
    pub log_input: bool,
    pub full: bool,
    pub eps: f64,
    pub reduction: Reduction,
}

impl Default for PoissonNLLLoss {
    fn default() -> Self {
        Self { log_input: true, full: false, eps: 1e-8, reduction: Reduction::Mean }
    }
}

impl Loss for PoissonNLLLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        input.poisson_nll_loss(target, self.log_input, self.full, self.eps, self.reduction)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GaussianNLLLoss {
    pub full: bool,
    pub eps: f64,
    pub reduction: Reduction,
}

impl Default for GaussianNLLLoss {
    fn default() -> Self {
        Self { full: false, eps: 1e-6, reduction: Reduction::Mean }
    }
}

impl GaussianNLLLoss {
    pub fn forward(&self, input: &Tensor, target: &Tensor, variance: &Tensor) -> Tensor {
        let shape = input.size();
        let var_shape = variance.size();
        let mut variance =
            if variance.dim() + 1 == input.dim() && shape.starts_with(&var_shape) {
                variance.unsqueeze(-1).clone_with_memory_format(None)
            } else {
                assert!(variance.dim() == 0 || var_shape == shape ||
                (variance.dim() == input.dim() && var_shape.last() == Some(&1)
                    && var_shape[..var_shape.len() - 1] == shape[..shape.len() - 1]),
                "variance must be scalar or match the input shape apart from its final dimension");
                variance.clone_with_memory_format(None)
            };
        assert!(variance.lt(0.).any().int64_value(&[]) == 0, "variance must be nonnegative");
        {
            let _guard = crate::no_grad_guard();
            let _ = variance.clamp_min_(self.eps);
        }
        let loss = (variance.log() + (input - target).square() / variance) * 0.5;
        let loss = if self.full { loss + 0.5 * (2. * std::f64::consts::PI).ln() } else { loss };
        reduce(loss, self.reduction)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HingeEmbeddingLoss {
    pub margin: f64,
    pub reduction: Reduction,
}

impl Default for HingeEmbeddingLoss {
    fn default() -> Self {
        Self { margin: 1., reduction: Reduction::Mean }
    }
}

impl Loss for HingeEmbeddingLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        input.hinge_embedding_loss(target, self.margin, self.reduction)
    }
}

macro_rules! pair_loss {
    ($name:ident, $method:ident) => {
        #[derive(Debug, Clone, Copy)]
        pub struct $name {
            pub margin: f64,
            pub reduction: Reduction,
        }
        impl Default for $name {
            fn default() -> Self {
                Self { margin: 0., reduction: Reduction::Mean }
            }
        }
        impl $name {
            pub fn forward(&self, input1: &Tensor, input2: &Tensor, target: &Tensor) -> Tensor {
                Tensor::$method(input1, input2, target, self.margin, self.reduction)
            }
        }
    };
}

pair_loss!(MarginRankingLoss, margin_ranking_loss);
pair_loss!(CosineEmbeddingLoss, cosine_embedding_loss);

#[derive(Debug, Clone, Copy)]
pub struct CTCLoss {
    pub blank: i64,
    pub reduction: Reduction,
    pub zero_infinity: bool,
}

impl Default for CTCLoss {
    fn default() -> Self {
        Self { blank: 0, reduction: Reduction::Mean, zero_infinity: false }
    }
}

impl CTCLoss {
    pub fn forward(
        &self,
        log_probs: &Tensor,
        targets: &Tensor,
        input_lengths: &Tensor,
        target_lengths: &Tensor,
    ) -> Tensor {
        Tensor::ctc_loss_tensor(
            log_probs,
            targets,
            input_lengths,
            target_lengths,
            self.blank,
            self.reduction,
            self.zero_infinity,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TripletMarginLoss {
    pub margin: f64,
    pub p: f64,
    pub eps: f64,
    pub swap: bool,
    pub reduction: Reduction,
}

impl Default for TripletMarginLoss {
    fn default() -> Self {
        Self { margin: 1., p: 2., eps: 1e-6, swap: false, reduction: Reduction::Mean }
    }
}

impl TripletMarginLoss {
    pub fn forward(&self, anchor: &Tensor, positive: &Tensor, negative: &Tensor) -> Tensor {
        Tensor::triplet_margin_loss(
            anchor,
            positive,
            negative,
            self.margin,
            self.p,
            self.eps,
            self.swap,
            self.reduction,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TripletMarginWithDistanceLoss<D = fn(&Tensor, &Tensor) -> Tensor> {
    pub distance: D,
    pub margin: f64,
    pub swap: bool,
    pub reduction: Reduction,
}

impl Default for TripletMarginWithDistanceLoss {
    fn default() -> Self {
        Self {
            distance: |x, y| super::PairwiseDistance::default().forward(x, y),
            margin: 1.,
            swap: false,
            reduction: Reduction::Mean,
        }
    }
}

impl<D: Fn(&Tensor, &Tensor) -> Tensor> TripletMarginWithDistanceLoss<D> {
    pub fn forward(&self, anchor: &Tensor, positive: &Tensor, negative: &Tensor) -> Tensor {
        assert!(self.margin >= 0., "triplet margin must be nonnegative");
        let positive_distance = (self.distance)(anchor, positive);
        let negative_distance = (self.distance)(anchor, negative);
        let negative_distance = if self.swap {
            negative_distance.minimum(&(self.distance)(positive, negative))
        } else {
            negative_distance
        };
        reduce((positive_distance - negative_distance + self.margin).clamp_min(0.), self.reduction)
    }
}

#[derive(Debug)]
pub struct MultiLabelSoftMarginLoss {
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
}

impl Default for MultiLabelSoftMarginLoss {
    fn default() -> Self {
        Self { weight: None, reduction: Reduction::Mean }
    }
}

impl Loss for MultiLabelSoftMarginLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        let loss = input.binary_cross_entropy_with_logits(
            target,
            self.weight.as_ref(),
            None,
            Reduction::None,
        );
        reduce(loss.mean_dim(&[-1i64][..], false, None), self.reduction)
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

/// Configuration for the dense linear cross-entropy path.
#[derive(Debug)]
pub struct LinearCrossEntropyConfig {
    pub out_features: Vec<i64>,
    pub bias: bool,
    pub loss: CrossEntropyLoss,
}

impl Default for LinearCrossEntropyConfig {
    fn default() -> Self {
        Self { out_features: Vec::new(), bias: false, loss: CrossEntropyLoss::default() }
    }
}

#[derive(Debug)]
pub struct LinearCrossEntropyLoss {
    pub linear: super::Linear,
    pub loss: CrossEntropyLoss,
    logit_shape: Vec<i64>,
    chunk_size: Option<std::num::NonZeroUsize>,
}

pub fn linear_cross_entropy_loss<'a>(
    vs: impl std::borrow::Borrow<crate::nn::Path<'a>>,
    in_features: i64,
    num_classes: i64,
    config: LinearCrossEntropyConfig,
) -> LinearCrossEntropyLoss {
    assert!(
        in_features > 0 && num_classes > 0 && config.out_features.iter().all(|&n| n > 0),
        "linear cross-entropy dimensions must be positive"
    );
    if let Some(weight) = &config.loss.weight {
        assert_eq!(weight.size(), [num_classes]);
    }
    let mut logit_shape = vec![num_classes];
    logit_shape.extend(config.out_features);
    let outputs = logit_shape
        .iter()
        .try_fold(1i64, |total, &n| total.checked_mul(n))
        .expect("linear cross-entropy output size overflow");
    let bound = (in_features as f64).sqrt().recip();
    let linear = super::linear(
        vs.borrow() / "linear",
        in_features,
        outputs,
        super::LinearConfig {
            bias: config.bias,
            ws_init: crate::nn::Init::Uniform { lo: -bound, up: bound },
            ..Default::default()
        },
    );
    LinearCrossEntropyLoss { linear, loss: config.loss, logit_shape, chunk_size: None }
}

impl LinearCrossEntropyLoss {
    /// Limits the number of batch rows used to compute logits at once.
    /// Backward recomputes each block and supports first-order gradients.
    pub fn with_chunk_size(mut self, size: std::num::NonZeroUsize) -> Self {
        self.chunk_size = Some(size);
        self
    }

    pub fn try_forward(&self, input: &Tensor, target: &Tensor) -> crate::Result<Tensor> {
        if !matches!(input.dim(), 1 | 2) {
            return Err(crate::TchError::Shape(
                "linear cross-entropy expects a vector or a matrix".into(),
            ));
        }
        let unbatched = input.dim() == 1;
        let input = if unbatched { input.f_unsqueeze(0)? } else { input.shallow_clone() };
        let batch = input.size()[0];
        let mut shape = vec![batch];
        shape.extend(&self.logit_shape);
        let target = if unbatched { target.f_unsqueeze(0)? } else { target.shallow_clone() };
        let reduction = self.loss.reduction;
        let loss = if let Some(chunk) =
            self.chunk_size.filter(|size| i64::try_from(size.get()).is_ok_and(|size| size < batch))
        {
            let mut expected = shape.clone();
            if !target.f_is_floating_point()? {
                expected.remove(1);
            }
            if target.size() != expected {
                return Err(crate::TchError::Shape(
                    "linear cross-entropy target has the wrong shape".into(),
                ));
            }
            let optional = |tensor: Option<&Tensor>| {
                tensor.map_or(std::ptr::null_mut(), |tensor| tensor.c_tensor())
            };
            let c_tensor = unsafe_torch_err!(torch_sys::at_linear_cross_entropy_chunked(
                input.c_tensor(),
                self.linear.ws.c_tensor(),
                optional(self.linear.bs.as_ref()),
                target.c_tensor(),
                optional(self.loss.weight.as_ref()),
                shape.as_ptr(),
                shape.len(),
                chunk.get() as i64,
                reduction.to_int(),
                self.loss.ignore_index,
                self.loss.label_smoothing,
            ));
            unsafe { Tensor::from_ptr(c_tensor) }
        } else {
            let logits =
                input.f_linear(&self.linear.ws, self.linear.bs.as_ref())?.f_reshape(&shape[..])?;
            logits.f_cross_entropy_loss(
                &target,
                self.loss.weight.as_ref(),
                reduction,
                self.loss.ignore_index,
                self.loss.label_smoothing,
            )?
        };
        if unbatched && reduction == Reduction::None {
            loss.f_squeeze_dim(0)
        } else {
            Ok(loss)
        }
    }
}

impl Loss for LinearCrossEntropyLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        self.try_forward(input, target).unwrap()
    }
}

#[derive(Debug)]
pub struct MultiMarginLoss {
    pub p: i64,
    pub margin: f64,
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
}

impl Default for MultiMarginLoss {
    fn default() -> Self {
        Self { p: 1, margin: 1., weight: None, reduction: Reduction::Mean }
    }
}

impl Loss for MultiMarginLoss {
    fn forward(&self, input: &Tensor, target: &Tensor) -> Tensor {
        input.multi_margin_loss(
            target,
            crate::Scalar::from(self.p),
            crate::Scalar::from(self.margin),
            self.weight.as_ref(),
            self.reduction,
        )
    }
}
