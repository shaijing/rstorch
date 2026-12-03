//! Multiscale video vision transformers.

use crate::ops::{stochastic_depth, StochasticDepthMode};
use rth::{
    nn::{self, Module, ModuleT},
    Kind, Tensor,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MvitVariant {
    V1B,
    V2S,
}

fn linear(path: nn::Path<'_>, input: i64, output: i64) -> nn::Linear {
    nn::linear(
        path,
        input,
        output,
        nn::LinearConfig {
            ws_init: nn::Init::Randn { mean: 0.0, stdev: 0.02 },
            bs_init: Some(nn::Init::Const(0.0)),
            bias: true,
        },
    )
}

fn layer_norm(path: nn::Path<'_>, dim: i64) -> nn::LayerNorm {
    nn::layer_norm(path, vec![dim], nn::LayerNormConfig { eps: 1e-6, ..Default::default() })
}

type Thw = [i64; 3];

#[derive(Debug)]
enum Pool {
    Conv { conv: nn::Conv3D, norm: nn::LayerNorm },
    Max { stride: Thw },
}

impl Pool {
    fn conv(path: nn::Path<'_>, dim: i64, stride: Thw) -> Self {
        let bound = (27.0f64).sqrt().recip();
        Self::Conv {
            conv: nn::conv(
                &path / "pool",
                dim,
                dim,
                [3; 3],
                nn::ConvConfigND {
                    stride,
                    padding: [1; 3],
                    dilation: [1; 3],
                    groups: dim,
                    bias: false,
                    ws_init: nn::Init::Uniform { lo: -bound, up: bound },
                    bs_init: nn::Init::Const(0.0),
                    padding_mode: nn::PaddingMode::Zeros,
                },
            ),
            norm: layer_norm(&path / "norm_act" / "0", dim),
        }
    }

    fn apply(&self, x: &Tensor, [t, h, w]: Thw) -> (Tensor, Thw) {
        let expand = x.dim() == 3;
        let x = if expand { x.unsqueeze(1) } else { x.shallow_clone() };
        let shape = x.size();
        let (b, heads, count, dim) = (shape[0], shape[1], shape[2], shape[3]);
        let cls = x.narrow(2, 0, 1);
        let rest = x
            .narrow(2, 1, count - 1)
            .transpose(2, 3)
            .reshape([b * heads, dim, t, h, w])
            .contiguous();
        let rest = match self {
            Self::Conv { conv, .. } => conv.forward(&rest),
            Self::Max { stride } => {
                let kernel = stride.map(|s| if s > 1 { s + 1 } else { s });
                rest.max_pool3d(kernel, stride.as_slice(), kernel.map(|k| k / 2), [1; 3], false)
            }
        };
        let shape = rest.size();
        let thw = [shape[2], shape[3], shape[4]];
        let mut x = Tensor::cat(&[cls, rest.reshape([b, heads, dim, -1]).transpose(2, 3)], 2);
        if let Self::Conv { norm, .. } = self {
            x = norm.forward(&x);
        }
        if expand {
            x = x.squeeze_dim(1);
        }
        (x, thw)
    }
}

fn positions(weights: &Tensor, query: i64, key: i64) -> Tensor {
    let size = 2 * query.max(key) - 1;
    let weights = if weights.size()[0] == size {
        weights.shallow_clone()
    } else {
        weights
            .transpose(0, 1)
            .unsqueeze(0)
            .upsample_linear1d([size], false, None)
            .squeeze_dim(0)
            .transpose(0, 1)
    };
    let q_rate = (key as f64 / query as f64).max(1.0);
    let k_rate = (query as f64 / key as f64).max(1.0);
    let opt = (Kind::Float, weights.device());
    let indices = (Tensor::arange(query, opt).unsqueeze(1) * q_rate
        - (Tensor::arange(key, opt).unsqueeze(0) + (1 - key)) * k_rate)
        .to_kind(Kind::Int64);
    weights.index_select(0, &indices.flatten(0, -1)).view([query, key, -1])
}

#[derive(Debug)]
struct RelPos {
    h: Tensor,
    w: Tensor,
    t: Tensor,
}

impl RelPos {
    fn new(path: &nn::Path<'_>, size: Thw, stride_q: Thw, stride_k: Thw, dim: i64) -> Self {
        let side = size[1].max(size[2]);
        let out = (side / stride_q[1]).max(side / stride_k[1]);
        Self {
            h: path.randn("rel_pos_h", &[2 * out - 1, dim], 0.0, 0.02),
            w: path.randn("rel_pos_w", &[2 * out - 1, dim], 0.0, 0.02),
            t: path.randn("rel_pos_t", &[2 * size[0] - 1, dim], 0.0, 0.02),
        }
    }

    fn add(&self, logits: Tensor, query: &Tensor, q: Thw, k: Thw) -> Tensor {
        let s = query.size();
        let (b, heads, dim) = (s[0], s[1], s[3]);
        let [qt, qh, qw] = q;
        let [kt, kh, kw] = k;
        let content = query.narrow(2, 1, qt * qh * qw).reshape([b, heads, qt, qh, qw, dim]);
        let t = positions(&self.t, qt, kt);
        let h = positions(&self.h, qh, kh);
        let w = positions(&self.w, qw, kw);
        let tp = Tensor::einsum("bythwc,tkc->bythwk", &[&content, &t], None::<&[i64]>);
        let hp = Tensor::einsum("bythwc,hkc->bythwk", &[&content, &h], None::<&[i64]>);
        let wp = Tensor::einsum("bythwc,wkc->bythwk", &[&content, &w], None::<&[i64]>);
        let bias = (tp.unsqueeze(-1).unsqueeze(-1)
            + hp.unsqueeze(-1).unsqueeze(-3)
            + wp.unsqueeze(-2).unsqueeze(-2))
        .reshape([b, heads, qt * qh * qw, kt * kh * kw]);
        logits + bias.constant_pad_nd([1, 0, 1, 0])
    }
}

#[derive(Debug)]
struct Block {
    norm1: nn::LayerNorm,
    norm2: nn::LayerNorm,
    qkv: nn::Linear,
    output: nn::Linear,
    mlp1: nn::Linear,
    mlp2: nn::Linear,
    map: Option<nn::Linear>,
    q: Option<Pool>,
    k: Pool,
    v: Pool,
    skip: Option<Pool>,
    rel: Option<RelPos>,
    heads: i64,
    dim: i64,
    depth: f64,
    v2: bool,
}

impl Block {
    fn new(
        path: nn::Path<'_>,
        input: i64,
        output: i64,
        heads: i64,
        size: Thw,
        stride_q: Thw,
        stride_k: Thw,
        depth: f64,
        v2: bool,
    ) -> Self {
        let attn_width = if v2 { output } else { input };
        let dim = attn_width / heads;
        let attn = &path / "attn";
        let down = stride_q != [1; 3];
        Self {
            norm1: layer_norm(&path / "norm1", input),
            norm2: layer_norm(&path / "norm2", attn_width),
            qkv: linear(&attn / "qkv", input, attn_width * 3),
            output: linear(&attn / "project" / "0", attn_width, attn_width),
            mlp1: linear(&path / "mlp" / "0", attn_width, attn_width * 4),
            mlp2: linear(&path / "mlp" / "3", attn_width * 4, output),
            map: (input != output).then(|| linear(&path / "project", input, output)),
            q: (v2 || down).then(|| Pool::conv(&attn / "pool_q", dim, stride_q)),
            k: Pool::conv(&attn / "pool_k", dim, stride_k),
            v: Pool::conv(&attn / "pool_v", dim, stride_k),
            skip: down.then_some(Pool::Max { stride: stride_q }),
            rel: v2.then(|| RelPos::new(&attn, size, stride_q, stride_k, dim)),
            heads,
            dim,
            depth,
            v2,
        }
    }

    fn apply(&self, x: &Tensor, size: Thw, train: bool) -> (Tensor, Thw) {
        let s = x.size();
        let b = s[0];
        let normalized = self.norm1.forward(x);
        let qkv = self
            .qkv
            .forward(&normalized)
            .view([b, s[1], 3, self.heads, self.dim])
            .permute([2, 0, 3, 1, 4]);
        let q = qkv.get(0);
        let (q, qsize) = match &self.q {
            Some(pool) => pool.apply(&q, size),
            None => (q, size),
        };
        let (k, ksize) = self.k.apply(&qkv.get(1), size);
        let (v, _) = self.v.apply(&qkv.get(2), size);
        let logits = (&q * (self.dim as f64).sqrt().recip()).matmul(&k.transpose(2, 3));
        let logits = match &self.rel {
            Some(rel) => rel.add(logits, &q, qsize, ksize),
            None => logits,
        };
        let mixed = logits.softmax(-1, None).matmul(&v);
        let mixed = if self.v2 {
            let residual = q.narrow(2, 1, q.size()[2] - 1).constant_pad_nd([0, 0, 1, 0]);
            mixed + residual
        } else {
            mixed
        };
        let x_attn =
            self.output.forward(&mixed.transpose(1, 2).reshape([b, -1, self.heads * self.dim]));
        let residual = if self.v2 {
            self.map.as_ref().map_or_else(|| x.shallow_clone(), |map| map.forward(&normalized))
        } else {
            x.shallow_clone()
        };
        let skip = match &self.skip {
            Some(pool) => pool.apply(&residual, size).0,
            None => residual,
        };
        let x =
            skip + stochastic_depth(&x_attn, self.depth, StochasticDepthMode::Row, train).unwrap();
        let normalized = self.norm2.forward(&x);
        let mlp = normalized.apply(&self.mlp1).gelu("none").apply(&self.mlp2);
        let residual = if !self.v2 {
            self.map.as_ref().map_or_else(|| x.shallow_clone(), |map| map.forward(&normalized))
        } else {
            x
        };
        (
            residual + stochastic_depth(&mlp, self.depth, StochasticDepthMode::Row, train).unwrap(),
            qsize,
        )
    }
}

#[derive(Debug)]
pub struct Mvit {
    patch: nn::Conv3D,
    input_size: Thw,
    class: Tensor,
    pos: Option<(Tensor, Tensor, Tensor)>,
    blocks: Vec<Block>,
    norm: nn::LayerNorm,
    head: nn::Linear,
}

impl Mvit {
    /// Builds a standard MViT block schedule for the given clip dimensions.
    /// The pretrained checkpoint configurations use `[16, 224, 224]`.
    pub fn new(path: &nn::Path<'_>, classes: i64, variant: MvitVariant, input_size: Thw) -> Self {
        assert!(classes > 0 && input_size[0] >= 2 && input_size[0] % 2 == 0);
        assert!(input_size[1..].iter().all(|&n| n >= 32 && n % 32 == 0));
        let v2 = variant == MvitVariant::V2S;
        let kernel = [3, 7, 7];
        let bound = (441.0f64).sqrt().recip();
        let init = nn::Init::Uniform { lo: -bound, up: bound };
        let patch = nn::conv(
            path / "conv_proj",
            3,
            96,
            kernel,
            nn::ConvConfigND {
                stride: [2, 4, 4],
                padding: [1, 3, 3],
                dilation: [1; 3],
                groups: 1,
                bias: true,
                ws_init: init,
                bs_init: init,
                padding_mode: nn::PaddingMode::Zeros,
            },
        );
        let [t, h, w] = input_size;
        let mut size = [t / 2, h / 4, w / 4];
        let [t, h, w] = size;
        let p = path / "pos_encoding";
        let class = p.randn("class_token", &[96], 0.0, 0.02);
        let pos = (!v2).then(|| {
            (
                p.randn("spatial_pos", &[h * w, 96], 0.0, 0.02),
                p.randn("temporal_pos", &[t, 96], 0.0, 0.02),
                p.randn("class_pos", &[96], 0.0, 0.02),
            )
        });
        let heads = [1, 2, 2, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8];
        let base = [96, 192, 192, 384, 384, 384, 384, 384, 384, 384, 384, 384, 384, 384, 768, 768];
        let mut input = 96;
        let mut blocks = Vec::with_capacity(16);
        for i in 0..16 {
            let output = if v2 { base[i] } else { base[(i + 1).min(15)] };
            let q = if matches!(i, 1 | 3 | 14) { 2 } else { 1 };
            let kv = match i {
                0 => 8,
                1 | 2 => 4,
                14 | 15 => 1,
                _ => 2,
            };
            let stride_q = [1, q, q];
            let stride_k = [1, kv, kv];
            blocks.push(Block::new(
                path / "blocks" / i,
                input,
                output,
                heads[i],
                size,
                stride_q,
                stride_k,
                0.2 * i as f64 / 15.0,
                v2,
            ));
            size = [size[0], size[1] / q, size[2] / q];
            input = output;
        }
        Self {
            patch,
            input_size,
            class,
            pos,
            blocks,
            norm: layer_norm(path / "norm", 768),
            head: linear(path / "head" / "1", 768, classes),
        }
    }

    /// Returns normalized class and spatial tokens.
    pub fn features_t(&self, input: &Tensor, train: bool) -> Tensor {
        let s = input.size();
        assert!(
            s.len() == 5 && s[1] == 3 && s[2..] == self.input_size,
            "MViT clip dimensions do not match its configured input"
        );
        let b = s[0];
        let x = self.patch.forward(input);
        let s = x.size();
        let mut size = [s[2], s[3], s[4]];
        let mut x = Tensor::cat(
            &[
                self.class.reshape([1, 1, -1]).expand([b, 1, -1], true),
                x.flatten(2, -1).transpose(1, 2),
            ],
            1,
        );
        if let Some((spatial, temporal, class)) = &self.pos {
            let pos = spatial.unsqueeze(0) + temporal.unsqueeze(1);
            let pos = Tensor::cat(&[class.unsqueeze(0), pos.flatten(0, 1)], 0).unsqueeze(0);
            x = x + pos;
        }
        for block in &self.blocks {
            (x, size) = block.apply(&x, size, train);
        }
        self.norm.forward(&x)
    }
}

impl ModuleT for Mvit {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.features_t(input, train).select(1, 0).dropout(0.5, train).apply(&self.head)
    }
}

pub fn mvit_v1_b(path: &nn::Path<'_>, classes: i64) -> Mvit {
    Mvit::new(path, classes, MvitVariant::V1B, [16, 224, 224])
}
pub fn mvit_v2_s(path: &nn::Path<'_>, classes: i64) -> Mvit {
    Mvit::new(path, classes, MvitVariant::V2S, [16, 224, 224])
}
