//! Sparse Layers
use crate::Tensor;
use std::borrow::Borrow;

/// Configuration option for an embedding layer.
#[derive(Debug, Clone, Copy)]
pub struct EmbeddingConfig {
    pub sparse: bool,
    pub scale_grad_by_freq: bool,
    pub ws_init: crate::nn::Init,
    pub padding_idx: i64,
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        EmbeddingConfig {
            sparse: false,
            scale_grad_by_freq: false,
            ws_init: crate::nn::Init::Randn { mean: 0., stdev: 1. },
            padding_idx: -1,
        }
    }
}

/// An embedding layer.
///
/// An embedding layer acts as a simple lookup table that stores embeddings.
/// This is commonly used to store word embeddings.
#[derive(Debug)]
pub struct Embedding {
    pub ws: Tensor,
    config: EmbeddingConfig,
}

pub fn embedding<'a, T: Borrow<crate::nn::Path<'a>>>(
    vs: T,
    num_embeddings: i64,
    embedding_dim: i64,
    config: EmbeddingConfig,
) -> Embedding {
    let vs = vs.borrow();
    Embedding { ws: vs.var("weight", &[num_embeddings, embedding_dim], config.ws_init), config }
}

impl super::module::Module for Embedding {
    fn forward(&self, xs: &Tensor) -> Tensor {
        Tensor::embedding(
            &self.ws,
            xs,
            self.config.padding_idx,
            self.config.scale_grad_by_freq,
            self.config.sparse,
        )
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum EmbeddingBagMode {
    Sum,
    #[default]
    Mean,
    Max,
}

#[derive(Debug, Clone, Copy)]
pub struct EmbeddingBagConfig {
    pub mode: EmbeddingBagMode,
    pub sparse: bool,
    pub scale_grad_by_freq: bool,
    pub include_last_offset: bool,
    pub padding_idx: Option<i64>,
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub ws_init: crate::nn::Init,
}

impl Default for EmbeddingBagConfig {
    fn default() -> Self {
        Self {
            mode: EmbeddingBagMode::Mean,
            sparse: false,
            scale_grad_by_freq: false,
            include_last_offset: false,
            padding_idx: None,
            max_norm: None,
            norm_type: 2.,
            ws_init: crate::nn::Init::Randn { mean: 0., stdev: 1. },
        }
    }
}

#[derive(Debug)]
pub struct EmbeddingBag {
    pub ws: Tensor,
    config: EmbeddingBagConfig,
}

pub fn embedding_bag<'a>(
    vs: impl Borrow<crate::nn::Path<'a>>,
    num_embeddings: i64,
    embedding_dim: i64,
    mut config: EmbeddingBagConfig,
) -> EmbeddingBag {
    assert!(num_embeddings > 0 && embedding_dim > 0, "embedding dimensions must be positive");
    if let Some(index) = &mut config.padding_idx {
        assert!((-num_embeddings..num_embeddings).contains(index), "invalid padding index");
        if *index < 0 {
            *index += num_embeddings;
        }
    }
    let ws = vs.borrow().var("weight", &[num_embeddings, embedding_dim], config.ws_init);
    if let Some(index) = config.padding_idx {
        let _guard = crate::no_grad_guard();
        let _ = ws.get(index).zero_();
    }
    EmbeddingBag { ws, config }
}

impl EmbeddingBag {
    /// One-dimensional indices use explicit offsets. Two-dimensional indices
    /// represent fixed-width bags and take no offsets.
    pub fn try_forward(
        &self,
        input: &Tensor,
        offsets: Option<&Tensor>,
        per_sample_weights: Option<&Tensor>,
    ) -> crate::Result<Tensor> {
        use crate::RthError;
        if per_sample_weights.is_some_and(|weights| weights.size() != input.size()) {
            return Err(RthError::Shape("per-sample weights must match the indices".into()));
        }
        if per_sample_weights.is_some() && self.config.mode != EmbeddingBagMode::Sum {
            return Err(RthError::Shape("per-sample weights require sum mode".into()));
        }
        if self.config.mode == EmbeddingBagMode::Max
            && (self.config.sparse || self.config.scale_grad_by_freq)
        {
            return Err(RthError::Shape(
                "max mode requires dense gradients without frequency scaling".into(),
            ));
        }
        let mode = match self.config.mode {
            EmbeddingBagMode::Sum => 0,
            EmbeddingBagMode::Mean => 1,
            EmbeddingBagMode::Max => 2,
        };
        let (indices, offsets) =
            match (input.size().as_slice(), offsets) {
                ([_], Some(offsets)) => (input.shallow_clone(), offsets.shallow_clone()),
                ([bags, width], None) => {
                    let n = bags + i64::from(self.config.include_last_offset);
                    let offsets = Tensor::f_arange(n, (input.f_kind()?, input.device()))?
                        .f_mul_scalar(*width)?;
                    (input.f_reshape([-1])?, offsets)
                }
                _ => return Err(RthError::Shape(
                    "embedding bag expects 1D indices with offsets or 2D indices without offsets"
                        .into(),
                )),
            };
        if let Some(max_norm) = self.config.max_norm {
            let _guard = crate::no_grad_guard();
            let _ = self.ws.shallow_clone().f_embedding_renorm_(
                &indices,
                max_norm,
                self.config.norm_type,
            )?;
        }
        let weights = per_sample_weights.map(|weights| weights.f_reshape([-1])).transpose()?;
        let (output, _, _, _) = Tensor::f_embedding_bag_padding_idx(
            &self.ws,
            &indices,
            &offsets,
            self.config.scale_grad_by_freq,
            mode,
            self.config.sparse,
            weights.as_ref(),
            self.config.include_last_offset,
            self.config.padding_idx,
        )?;
        Ok(output)
    }
}
