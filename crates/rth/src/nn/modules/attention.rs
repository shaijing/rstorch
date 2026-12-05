//! Multi-head attention with PyTorch-compatible projection parameter names.

use super::{Linear, LinearConfig, ModuleT, linear};
use crate::nn::functional::{ScaledDotProductAttentionOptions, scaled_dot_product_attention};
use crate::{
    Kind, Result, RthError, Tensor,
    nn::{Init, Path},
};
use std::borrow::Borrow;

#[derive(Debug, Clone, Copy)]
pub struct MultiheadAttentionConfig {
    pub dropout: f64,
    pub bias: bool,
    pub add_bias_kv: bool,
    pub add_zero_attn: bool,
    pub batch_first: bool,
    pub kdim: Option<i64>,
    pub vdim: Option<i64>,
}

impl Default for MultiheadAttentionConfig {
    fn default() -> Self {
        Self {
            dropout: 0.,
            bias: true,
            add_bias_kv: false,
            add_zero_attn: false,
            batch_first: false,
            kdim: None,
            vdim: None,
        }
    }
}

/// A boolean attention mask uses true for positions that must be blocked.
/// Floating masks are added to the attention logits.
#[derive(Debug, Clone, Copy)]
pub struct AttentionOptions<'a> {
    pub attn_mask: Option<&'a Tensor>,
    pub key_padding_mask: Option<&'a Tensor>,
    pub need_weights: bool,
    pub average_attn_weights: bool,
    pub is_causal: bool,
}

impl Default for AttentionOptions<'_> {
    fn default() -> Self {
        Self {
            attn_mask: None,
            key_padding_mask: None,
            need_weights: true,
            average_attn_weights: true,
            is_causal: false,
        }
    }
}

#[derive(Debug)]
pub enum AttentionProjection {
    Packed(Tensor),
    Separate { query: Tensor, key: Tensor, value: Tensor },
}

#[derive(Debug)]
pub struct MultiheadAttention {
    pub projection: AttentionProjection,
    pub in_proj_bias: Option<Tensor>,
    pub out_proj: Linear,
    pub bias_k: Option<Tensor>,
    pub bias_v: Option<Tensor>,
    config: MultiheadAttentionConfig,
    embed_dim: i64,
    num_heads: i64,
}

fn xavier_uniform(rows: i64, columns: i64) -> Init {
    let bound = (6. / (rows + columns) as f64).sqrt();
    Init::Uniform { lo: -bound, up: bound }
}

pub fn multi_head_attention<'a>(
    vs: impl Borrow<Path<'a>>,
    embed_dim: i64,
    num_heads: i64,
    config: MultiheadAttentionConfig,
) -> MultiheadAttention {
    assert!(
        embed_dim > 0 && num_heads > 0 && embed_dim % num_heads == 0,
        "embed_dim must be positive and divisible by num_heads"
    );
    assert!((0. ..=1.).contains(&config.dropout), "invalid attention dropout");
    let vs = vs.borrow();
    let kdim = config.kdim.unwrap_or(embed_dim);
    let vdim = config.vdim.unwrap_or(embed_dim);
    assert!(kdim > 0 && vdim > 0, "key and value dimensions must be positive");
    let projection = if kdim == embed_dim && vdim == embed_dim {
        AttentionProjection::Packed(vs.var(
            "in_proj_weight",
            &[3 * embed_dim, embed_dim],
            xavier_uniform(3 * embed_dim, embed_dim),
        ))
    } else {
        let weight = |name, dim| vs.var(name, &[embed_dim, dim], xavier_uniform(embed_dim, dim));
        AttentionProjection::Separate {
            query: weight("q_proj_weight", embed_dim),
            key: weight("k_proj_weight", kdim),
            value: weight("v_proj_weight", vdim),
        }
    };
    let bound = (embed_dim as f64).sqrt().recip();
    let out_proj = linear(
        vs / "out_proj",
        embed_dim,
        embed_dim,
        LinearConfig {
            bias: config.bias,
            ws_init: Init::Uniform { lo: -bound, up: bound },
            bs_init: Some(Init::Const(0.)),
        },
    );
    let bias = |name| {
        config
            .add_bias_kv
            .then(|| vs.var(name, &[1, 1, embed_dim], Init::Randn { mean: 0., stdev: bound }))
    };
    MultiheadAttention {
        projection,
        out_proj,
        config,
        embed_dim,
        num_heads,
        bias_k: bias("bias_k"),
        bias_v: bias("bias_v"),
        in_proj_bias: config.bias.then(|| vs.zeros("in_proj_bias", &[3 * embed_dim])),
    }
}

impl MultiheadAttention {
    /// Inputs can be unbatched matrices or three-dimensional batched tensors.
    /// Returned weights are absent when `need_weights` is false.
    pub fn try_forward(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        options: AttentionOptions<'_>,
        train: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let unbatched = query.dim() == 2;
        if !(unbatched || query.dim() == 3)
            || key.dim() != query.dim()
            || value.dim() != query.dim()
        {
            return Err(RthError::Shape(
                "attention inputs must have matching ranks of two or three".into(),
            ));
        }
        let to_batch_first = |input: &Tensor| {
            if unbatched {
                input.f_unsqueeze(0)
            } else if self.config.batch_first {
                Ok(input.shallow_clone())
            } else {
                input.f_transpose(0, 1)
            }
        };
        let query = to_batch_first(query)?;
        let key = to_batch_first(key)?;
        let value = to_batch_first(value)?;
        let (batch, target, embed) = query.size3()?;
        let (key_batch, source, kdim) = key.size3()?;
        let (value_batch, value_source, vdim) = value.size3()?;
        if batch != key_batch
            || batch != value_batch
            || source != value_source
            || embed != self.embed_dim
            || kdim != self.config.kdim.unwrap_or(self.embed_dim)
            || vdim != self.config.vdim.unwrap_or(self.embed_dim)
        {
            return Err(RthError::Shape(
                "attention input shapes do not match the configured dimensions".into(),
            ));
        }
        let (query, mut key, mut value) = self.project(&query, &key, &value)?;
        let mut appended = 0;
        if let (Some(bias_k), Some(bias_v)) = (&self.bias_k, &self.bias_v) {
            key = Tensor::f_cat(&[key, bias_k.f_expand([batch, 1, self.embed_dim], true)?], 1)?;
            value = Tensor::f_cat(&[value, bias_v.f_expand([batch, 1, self.embed_dim], true)?], 1)?;
            appended += 1;
        }
        if self.config.add_zero_attn {
            let zero = Tensor::f_zeros([batch, 1, self.embed_dim], (key.f_kind()?, key.device()))?;
            key = Tensor::f_cat(&[key, zero.shallow_clone()], 1)?;
            value = Tensor::f_cat(&[value, zero], 1)?;
            appended += 1;
        }

        let head_dim = self.embed_dim / self.num_heads;
        let to_heads = |tensor: &Tensor, length| {
            tensor.f_reshape([batch, length, self.num_heads, head_dim])?.f_transpose(1, 2)
        };
        let query = to_heads(&query, target)?;
        let key = to_heads(&key, source + appended)?;
        let value = to_heads(&value, source + appended)?;
        let causal_in_kernel = options.is_causal
            && !options.need_weights
            && appended == 0
            && options.attn_mask.is_none()
            && options.key_padding_mask.is_none();
        let mask = self.attention_mask(
            &query,
            AttentionOptions { is_causal: options.is_causal && !causal_in_kernel, ..options },
            [batch, target, source],
            appended,
            unbatched,
        )?;
        let dropout = if train { self.config.dropout } else { 0. };
        let (output, weights) = if options.need_weights {
            let mut scores = query
                .f_mul_scalar((head_dim as f64).sqrt().recip())?
                .f_matmul(&key.f_transpose(-2, -1)?)?;
            if let Some(mask) = &mask {
                scores = scores.f_add(mask)?;
            }
            let weights = scores.f_softmax(-1, Some(query.f_kind()?))?.f_dropout(dropout, train)?;
            let output = weights.f_matmul(&value)?;
            let weights = if options.average_attn_weights {
                weights.f_mean_dim(&[1i64][..], false, None)?
            } else {
                weights
            };
            let weights = if unbatched { weights.f_squeeze_dim(0)? } else { weights };
            (output, Some(weights))
        } else {
            let output = scaled_dot_product_attention(
                &query,
                &key,
                &value,
                mask.as_ref(),
                ScaledDotProductAttentionOptions {
                    dropout_p: dropout,
                    is_causal: causal_in_kernel,
                    ..Default::default()
                },
            )?;
            (output, None)
        };
        let output = output
            .f_transpose(1, 2)?
            .f_reshape([batch, target, self.embed_dim])?
            .f_linear(&self.out_proj.ws, self.out_proj.bs.as_ref())?;
        let output = if unbatched {
            output.f_squeeze_dim(0)?
        } else if self.config.batch_first {
            output
        } else {
            output.f_transpose(0, 1)?
        };
        Ok((output, weights))
    }

    fn project(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let project = |input: &Tensor, weight: &Tensor, index: i64| {
            let bias = self
                .in_proj_bias
                .as_ref()
                .map(|bias| bias.f_narrow(0, index * self.embed_dim, self.embed_dim))
                .transpose()?;
            input.f_linear(weight, bias.as_ref())
        };
        match &self.projection {
            AttentionProjection::Packed(weight) => {
                let slice = |i| weight.f_narrow(0, i * self.embed_dim, self.embed_dim);
                Ok((
                    project(query, &slice(0)?, 0)?,
                    project(key, &slice(1)?, 1)?,
                    project(value, &slice(2)?, 2)?,
                ))
            }
            AttentionProjection::Separate { query: q, key: k, value: v } => {
                Ok((project(query, q, 0)?, project(key, k, 1)?, project(value, v, 2)?))
            }
        }
    }

    fn attention_mask(
        &self,
        query: &Tensor,
        options: AttentionOptions<'_>,
        [batch, target, source]: [i64; 3],
        appended: i64,
        unbatched: bool,
    ) -> Result<Option<Tensor>> {
        let kind = query.f_kind()?;
        let additive = |mask: &Tensor| -> Result<Tensor> {
            if mask.device() != query.device() {
                return Err(RthError::Shape("attention masks must be on the query device".into()));
            }
            match mask.f_kind()? {
                Kind::Bool => Tensor::f_zeros(mask.size(), (kind, mask.device()))?
                    .f_masked_fill(mask, f64::NEG_INFINITY),
                Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double => mask.f_to_kind(kind),
                _ => {
                    Err(RthError::Kind("attention masks must be boolean or floating-point".into()))
                }
            }
        };
        let mut result = None;
        if let Some(mask) = options.attn_mask {
            result = Some(match mask.size().as_slice() {
                [l, s] if *l == target && *s == source => {
                    additive(mask)?.f_reshape([1, 1, target, source])?
                }
                [h, l, s] if *h == batch * self.num_heads && *l == target && *s == source => {
                    additive(mask)?.f_reshape([batch, self.num_heads, target, source])?
                }
                _ => {
                    return Err(RthError::Shape(
                        "attention mask must have shape (L, S) or (N*heads, L, S)".into(),
                    ));
                }
            });
        }
        if let Some(mask) = options.key_padding_mask {
            let expected = if unbatched { vec![source] } else { vec![batch, source] };
            if mask.size() != expected {
                return Err(RthError::Shape(
                    "key padding mask shape must match the key sequence".into(),
                ));
            }
            let padding = additive(mask)?.f_reshape([batch, 1, 1, source])?;
            result = Some(match result {
                Some(mask) => mask.f_add(&padding)?,
                None => padding,
            });
        }
        if options.is_causal {
            let causal =
                Tensor::f_ones([target, source], (Kind::Bool, query.device()))?.f_triu(1)?;
            let causal = additive(&causal)?;
            result = Some(match result {
                Some(mask) => mask.f_add(&causal)?,
                None => causal,
            });
        }
        if appended == 0 {
            Ok(result)
        } else {
            result.map(|mask| mask.f_constant_pad_nd([0, appended])).transpose()
        }
    }
}

impl ModuleT for MultiheadAttention {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.try_forward(
            xs,
            xs,
            xs,
            AttentionOptions { need_weights: false, ..Default::default() },
            train,
        )
        .unwrap()
        .0
    }
}
