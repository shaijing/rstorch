//! Transformer encoder and decoder layers built from multi-head attention.

use super::{
    AttentionOptions, AttentionProjection, LayerNorm, LayerNormConfig, Linear, LinearConfig,
    Module, ModuleT, MultiheadAttention, MultiheadAttentionConfig, layer_norm_with_bias, linear,
    multi_head_attention,
};
use crate::{
    Device, Kind, Result, Tensor,
    nn::{Init, Path, init::NormalOrUniform},
};
use std::borrow::Borrow;

#[derive(Debug, Clone, Copy, Default)]
pub enum TransformerActivation {
    #[default]
    ReLU,
    GELU,
}

#[derive(Debug, Clone, Copy)]
pub struct TransformerLayerConfig {
    pub d_model: i64,
    pub nhead: i64,
    pub dim_feedforward: i64,
    pub dropout: f64,
    pub activation: TransformerActivation,
    pub layer_norm_eps: f64,
    pub batch_first: bool,
    pub norm_first: bool,
    pub bias: bool,
}

impl Default for TransformerLayerConfig {
    fn default() -> Self {
        Self {
            d_model: 512,
            nhead: 8,
            dim_feedforward: 2048,
            dropout: 0.1,
            activation: TransformerActivation::ReLU,
            layer_norm_eps: 1e-5,
            batch_first: false,
            norm_first: false,
            bias: true,
        }
    }
}

impl TransformerLayerConfig {
    fn attention(self, vs: Path<'_>) -> MultiheadAttention {
        assert!(self.dim_feedforward > 0, "dim_feedforward must be positive");
        multi_head_attention(
            vs,
            self.d_model,
            self.nhead,
            MultiheadAttentionConfig {
                dropout: self.dropout,
                bias: self.bias,
                batch_first: self.batch_first,
                ..Default::default()
            },
        )
    }

    fn norm(self, vs: Path<'_>) -> LayerNorm {
        layer_norm_with_bias(
            vs,
            vec![self.d_model],
            LayerNormConfig { eps: self.layer_norm_eps, ..Default::default() },
            self.bias,
        )
    }

    fn linear(self, vs: Path<'_>, input: i64, output: i64) -> Linear {
        let bound = (input as f64).sqrt().recip();
        linear(
            vs,
            input,
            output,
            LinearConfig {
                bias: self.bias,
                ws_init: Init::Uniform { lo: -bound, up: bound },
                ..Default::default()
            },
        )
    }

    fn feed_forward(self, input: &Tensor, first: &Linear, second: &Linear, train: bool) -> Tensor {
        let input = first.forward(input);
        let input = match self.activation {
            TransformerActivation::ReLU => input.relu(),
            TransformerActivation::GELU => input.gelu("none"),
        };
        second.forward(&input.dropout(self.dropout, train)).dropout(self.dropout, train)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerMask<'a> {
    pub attention: Option<&'a Tensor>,
    pub key_padding: Option<&'a Tensor>,
    pub is_causal: bool,
}

impl<'a> From<TransformerMask<'a>> for AttentionOptions<'a> {
    fn from(mask: TransformerMask<'a>) -> Self {
        Self {
            attn_mask: mask.attention,
            key_padding_mask: mask.key_padding,
            is_causal: mask.is_causal,
            need_weights: false,
            ..Default::default()
        }
    }
}

#[derive(Debug)]
pub struct TransformerEncoderLayer {
    pub self_attn: MultiheadAttention,
    pub linear1: Linear,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    config: TransformerLayerConfig,
}

pub fn transformer_encoder_layer<'a>(
    vs: impl Borrow<Path<'a>>,
    config: TransformerLayerConfig,
) -> TransformerEncoderLayer {
    let vs = vs.borrow();
    TransformerEncoderLayer {
        self_attn: config.attention(vs / "self_attn"),
        linear1: config.linear(vs / "linear1", config.d_model, config.dim_feedforward),
        linear2: config.linear(vs / "linear2", config.dim_feedforward, config.d_model),
        norm1: config.norm(vs / "norm1"),
        norm2: config.norm(vs / "norm2"),
        config,
    }
}

impl TransformerEncoderLayer {
    pub fn try_forward_t(
        &self,
        input: &Tensor,
        mask: TransformerMask<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let attention = |input: &Tensor| -> Result<Tensor> {
            let (output, _) =
                self.self_attn.try_forward(input, input, input, mask.into(), train)?;
            Ok(output.dropout(self.config.dropout, train))
        };
        let ff = |input| self.config.feed_forward(input, &self.linear1, &self.linear2, train);
        if self.config.norm_first {
            let x = input.f_add(&attention(&self.norm1.forward(input))?)?;
            x.f_add(&ff(&self.norm2.forward(&x)))
        } else {
            let x = self.norm1.forward(&input.f_add(&attention(input)?)?);
            Ok(self.norm2.forward(&x.f_add(&ff(&x))?))
        }
    }
}

impl ModuleT for TransformerEncoderLayer {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.try_forward_t(xs, TransformerMask::default(), train).unwrap()
    }
}

#[derive(Debug)]
pub struct TransformerDecoderLayer {
    pub self_attn: MultiheadAttention,
    pub multihead_attn: MultiheadAttention,
    pub linear1: Linear,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub norm3: LayerNorm,
    config: TransformerLayerConfig,
}

pub fn transformer_decoder_layer<'a>(
    vs: impl Borrow<Path<'a>>,
    config: TransformerLayerConfig,
) -> TransformerDecoderLayer {
    let vs = vs.borrow();
    TransformerDecoderLayer {
        self_attn: config.attention(vs / "self_attn"),
        multihead_attn: config.attention(vs / "multihead_attn"),
        linear1: config.linear(vs / "linear1", config.d_model, config.dim_feedforward),
        linear2: config.linear(vs / "linear2", config.dim_feedforward, config.d_model),
        norm1: config.norm(vs / "norm1"),
        norm2: config.norm(vs / "norm2"),
        norm3: config.norm(vs / "norm3"),
        config,
    }
}

impl TransformerDecoderLayer {
    pub fn try_forward_t(
        &self,
        target: &Tensor,
        memory: &Tensor,
        target_mask: TransformerMask<'_>,
        memory_mask: TransformerMask<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let sa = |x: &Tensor| -> Result<Tensor> {
            let (output, _) = self.self_attn.try_forward(x, x, x, target_mask.into(), train)?;
            Ok(output.dropout(self.config.dropout, train))
        };
        let ca = |x: &Tensor| -> Result<Tensor> {
            let (output, _) =
                self.multihead_attn.try_forward(x, memory, memory, memory_mask.into(), train)?;
            Ok(output.dropout(self.config.dropout, train))
        };
        let ff = |x| self.config.feed_forward(x, &self.linear1, &self.linear2, train);
        if self.config.norm_first {
            let x = target.f_add(&sa(&self.norm1.forward(target))?)?;
            let x = x.f_add(&ca(&self.norm2.forward(&x))?)?;
            x.f_add(&ff(&self.norm3.forward(&x)))
        } else {
            let x = self.norm1.forward(&target.f_add(&sa(target)?)?);
            let x = self.norm2.forward(&x.f_add(&ca(&x)?)?);
            Ok(self.norm3.forward(&x.f_add(&ff(&x))?))
        }
    }
}

#[derive(Debug)]
pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
    pub norm: Option<LayerNorm>,
}

pub fn transformer_encoder<'a>(
    vs: impl Borrow<Path<'a>>,
    num_layers: usize,
    config: TransformerLayerConfig,
    final_norm: bool,
) -> TransformerEncoder {
    let vs = vs.borrow();
    let layers = (0..num_layers)
        .map(|index| transformer_encoder_layer((vs / "layers").sub(index), config))
        .collect();
    let norm = final_norm.then(|| config.norm(vs / "norm"));
    TransformerEncoder { layers, norm }
}

impl TransformerEncoder {
    pub fn try_forward_t(
        &self,
        source: &Tensor,
        mask: TransformerMask<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let mut output = source.shallow_clone();
        for layer in &self.layers {
            output = layer.try_forward_t(&output, mask, train)?;
        }
        Ok(output.apply_opt(&self.norm))
    }
}

impl ModuleT for TransformerEncoder {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.try_forward_t(xs, TransformerMask::default(), train).unwrap()
    }
}

#[derive(Debug)]
pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    pub norm: Option<LayerNorm>,
}

pub fn transformer_decoder<'a>(
    vs: impl Borrow<Path<'a>>,
    num_layers: usize,
    config: TransformerLayerConfig,
    final_norm: bool,
) -> TransformerDecoder {
    let vs = vs.borrow();
    let layers = (0..num_layers)
        .map(|index| transformer_decoder_layer((vs / "layers").sub(index), config))
        .collect();
    let norm = final_norm.then(|| config.norm(vs / "norm"));
    TransformerDecoder { layers, norm }
}

impl TransformerDecoder {
    pub fn try_forward_t(
        &self,
        target: &Tensor,
        memory: &Tensor,
        target_mask: TransformerMask<'_>,
        memory_mask: TransformerMask<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let mut output = target.shallow_clone();
        for layer in &self.layers {
            output = layer.try_forward_t(&output, memory, target_mask, memory_mask, train)?;
        }
        Ok(output.apply_opt(&self.norm))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TransformerConfig {
    pub layer: TransformerLayerConfig,
    pub num_encoder_layers: usize,
    pub num_decoder_layers: usize,
}

impl Default for TransformerConfig {
    fn default() -> Self {
        Self {
            layer: TransformerLayerConfig::default(),
            num_encoder_layers: 6,
            num_decoder_layers: 6,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct TransformerMasks<'a> {
    pub source: TransformerMask<'a>,
    pub target: TransformerMask<'a>,
    pub memory: TransformerMask<'a>,
}

#[derive(Debug)]
pub struct Transformer {
    pub encoder: TransformerEncoder,
    pub decoder: TransformerDecoder,
}

pub fn transformer<'a>(vs: impl Borrow<Path<'a>>, config: TransformerConfig) -> Transformer {
    let vs = vs.borrow();
    let module = Transformer {
        encoder: transformer_encoder(vs / "encoder", config.num_encoder_layers, config.layer, true),
        decoder: transformer_decoder(vs / "decoder", config.num_decoder_layers, config.layer, true),
    };
    for layer in &module.encoder.layers {
        reset_attention(&layer.self_attn);
        reset_matrix(&layer.linear1.ws);
        reset_matrix(&layer.linear2.ws);
    }
    for layer in &module.decoder.layers {
        reset_attention(&layer.self_attn);
        reset_attention(&layer.multihead_attn);
        reset_matrix(&layer.linear1.ws);
        reset_matrix(&layer.linear2.ws);
    }
    module
}

fn reset_matrix(weight: &Tensor) {
    Init::Xavier { dist: NormalOrUniform::Uniform, gain: 1. }.set(&mut weight.shallow_clone());
}

fn reset_attention(layer: &MultiheadAttention) {
    match &layer.projection {
        AttentionProjection::Packed(weight) => reset_matrix(weight),
        AttentionProjection::Separate { query, key, value } => {
            for weight in [query, key, value] {
                reset_matrix(weight);
            }
        }
    }
    reset_matrix(&layer.out_proj.ws);
}

impl Transformer {
    /// Creates an additive causal mask with negative infinity above the diagonal.
    pub fn generate_square_subsequent_mask(size: i64, device: Device, kind: Kind) -> Tensor {
        let blocked = Tensor::ones([size, size], (Kind::Bool, device)).triu(1);
        Tensor::zeros([size, size], (kind, device)).masked_fill(&blocked, f64::NEG_INFINITY)
    }

    pub fn try_forward_t(
        &self,
        source: &Tensor,
        target: &Tensor,
        masks: TransformerMasks<'_>,
        train: bool,
    ) -> Result<Tensor> {
        let memory = self.encoder.try_forward_t(source, masks.source, train)?;
        self.decoder.try_forward_t(target, &memory, masks.target, masks.memory, train)
    }
}
