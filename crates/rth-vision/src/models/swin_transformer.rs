//! Swin and Swin V2 image classifiers.

use crate::ops::{StochasticDepth, StochasticDepthMode};
use rth::nn::{Init, ModuleT};
use rth::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct SwinConfig {
    pub widths: i64,
    pub depths: [i64; 4],
    pub heads: [i64; 4],
    pub patch: i64,
    pub window: i64,
    pub stochastic_depth: f64,
    pub dropout: f64,
    pub attention_dropout: f64,
    pub v2: bool,
}

fn norm(p: nn::Path<'_>, channels: i64) -> nn::LayerNorm {
    nn::layer_norm(p, vec![channels], Default::default())
}

fn linear(p: nn::Path<'_>, input: i64, out: i64, bias: bool) -> nn::Linear {
    nn::linear(
        p,
        input,
        out,
        nn::LinearConfig {
            ws_init: Init::Randn { mean: 0.0, stdev: 0.02 },
            bs_init: Some(Init::Const(0.0)),
            bias,
        },
    )
}

fn partition(x: &Tensor, window: i64) -> Tensor {
    let (batch, height, width, channels) = x.size4().unwrap();
    x.reshape([batch, height / window, window, width / window, window, channels])
        .permute([0, 1, 3, 2, 4, 5])
        .reshape([batch * (height / window) * (width / window), window * window, channels])
}

fn shift_mask(x: &Tensor, h: i64, w: i64, m: i64, sh: i64, sw: i64) -> Tensor {
    let band = |index, len, shift| {
        if shift == 0 {
            2
        } else if index < len - m {
            0
        } else if index < len - sh {
            1
        } else {
            2
        }
    };
    let ids: Vec<i64> =
        (0..h).flat_map(|y| (0..w).map(move |x| 3 * band(y, h, sh) + band(x, w, sw))).collect();
    let labels = partition(&Tensor::from_slice(&ids).to_device(x.device()).view([1, h, w, 1]), m)
        .squeeze_dim(-1);
    labels.unsqueeze(1).ne_tensor(&labels.unsqueeze(2)).to_kind(x.kind()) * -100.0
}

#[derive(Debug)]
enum Bias {
    Discrete(Tensor),
    Continuous { table: Tensor, mlp: nn::Sequential, logit_scale: Tensor },
}

#[derive(Debug)]
struct Attention {
    qkv: nn::Linear,
    proj: nn::Linear,
    index: Tensor,
    bias: Bias,
    heads: i64,
    window: i64,
    shift: i64,
    dropout: f64,
    attention_dropout: f64,
}

impl Attention {
    fn new(p: nn::Path<'_>, dim: i64, heads: i64, shift: bool, cfg: SwinConfig) -> Self {
        let m = cfg.window;
        let d = 2 * m - 1;
        let tokens = m * m;
        let indices: Vec<_> = (0..tokens)
            .flat_map(|i| {
                (0..tokens).map(move |j| (i / m - j / m + m - 1) * d + i % m - j % m + m - 1)
            })
            .collect();
        let index = p.add(
            "relative_position_index",
            Tensor::from_slice(&indices).to_device(p.device()),
            false,
        );
        let bias = if cfg.v2 {
            let coords: Vec<f32> = (-(m - 1)..m)
                .flat_map(|y| {
                    (-(m - 1)..m).flat_map(move |x| {
                        [y, x].map(|v| {
                            let n = if m > 1 { v as f64 * 8.0 / (m - 1) as f64 } else { 0.0 };
                            (n.signum() * (1.0 + n.abs()).log2() / 3.0) as f32
                        })
                    })
                })
                .collect();
            let table = p.add(
                "relative_coords_table",
                Tensor::from_slice(&coords)
                    .to_device(p.device())
                    .to_kind(p.kind())
                    .view([1, d, d, 2]),
                false,
            );
            Bias::Continuous {
                table,
                mlp: nn::seq()
                    .add(linear(&p / "cpb_mlp" / 0, 2, 512, true))
                    .add_fn(Tensor::relu)
                    .add(linear(&p / "cpb_mlp" / 2, 512, heads, false)),
                logit_scale: p.var("logit_scale", &[heads, 1, 1], Init::Const(10.0_f64.ln())),
            }
        } else {
            Bias::Discrete(p.var(
                "relative_position_bias_table",
                &[d * d, heads],
                Init::Randn { mean: 0.0, stdev: 0.02 },
            ))
        };
        Self {
            qkv: linear(&p / "qkv", dim, 3 * dim, true),
            proj: linear(&p / "proj", dim, dim, true),
            index,
            bias,
            heads,
            window: m,
            shift: if shift { m / 2 } else { 0 },
            dropout: cfg.dropout,
            attention_dropout: cfg.attention_dropout,
        }
    }

    fn forward(&self, x: &Tensor, train: bool) -> Tensor {
        let (b, h, w, c) = x.size4().unwrap();
        let m = self.window;
        let t = m * m;
        let dh = (m - h % m) % m;
        let dw = (m - w % m) % m;
        let (ph, pw) = (h + dh, w + dw);
        let sh = if ph > m { self.shift } else { 0 };
        let sw = if pw > m { self.shift } else { 0 };
        let mut padded = x.constant_pad_nd([0, 0, 0, dw, 0, dh]);
        if sh + sw > 0 {
            padded = padded.roll([-sh, -sw], [1, 2]);
        }
        let windows = partition(&padded, m);
        let qkv = match &self.bias {
            Bias::Discrete(_) => windows.apply(&self.qkv),
            Bias::Continuous { .. } => {
                let bias = self.qkv.bs.as_ref().unwrap();
                let bias = Tensor::cat(
                    &[
                        bias.narrow(0, 0, c),
                        bias.narrow(0, c, c).zeros_like(),
                        bias.narrow(0, 2 * c, c),
                    ],
                    0,
                );
                windows.linear(&self.qkv.ws, Some(&bias))
            }
        }
        .reshape([-1, t, 3, self.heads, c / self.heads])
        .permute([2, 0, 3, 1, 4]);
        let (q, k, v) = (qkv.get(0), qkv.get(1), qkv.get(2));
        let (mut attn, table, continuous) = match &self.bias {
            Bias::Discrete(table) => (
                (q * ((c / self.heads) as f64).powf(-0.5)).matmul(&k.transpose(-1, -2)),
                table.shallow_clone(),
                false,
            ),
            Bias::Continuous { table, mlp, logit_scale } => {
                let normalize =
                    |x: Tensor| &x / x.norm_scalaropt_dim(2, [-1], true).clamp_min(1e-12);
                (
                    normalize(q).matmul(&normalize(k).transpose(-1, -2))
                        * logit_scale.clamp_max(100.0_f64.ln()).exp(),
                    table.apply(mlp).reshape([-1, self.heads]),
                    true,
                )
            }
        };
        let rel = table
            .index_select(0, &self.index.to_kind(rth::Kind::Int64))
            .view([t, t, self.heads])
            .permute([2, 0, 1])
            .unsqueeze(0);
        attn = attn + if continuous { rel.sigmoid() * 16 } else { rel };
        if sh + sw > 0 {
            let mask = shift_mask(x, ph, pw, m, sh, sw).unsqueeze(1).unsqueeze(0);
            attn = (attn.view([b, (ph / m) * (pw / m), self.heads, t, t]) + mask)
                .reshape([-1, self.heads, t, t]);
        }
        let mut y = attn
            .softmax(-1, None)
            .dropout(self.attention_dropout, train)
            .matmul(&v)
            .transpose(1, 2)
            .reshape([-1, t, c])
            .apply(&self.proj)
            .dropout(self.dropout, train)
            .reshape([b, ph / m, pw / m, m, m, c])
            .permute([0, 1, 3, 2, 4, 5])
            .reshape([b, ph, pw, c]);
        if sh + sw > 0 {
            y = y.roll([sh, sw], [1, 2]);
        }
        y.narrow(1, 0, h).narrow(2, 0, w).contiguous()
    }
}

fn block(
    p: nn::Path<'_>,
    dim: i64,
    heads: i64,
    shift: bool,
    drop_path: f64,
    cfg: SwinConfig,
) -> impl ModuleT + use<> {
    let attention = Attention::new(&p / "attn", dim, heads, shift, cfg);
    let n1 = norm(&p / "norm1", dim);
    let n2 = norm(&p / "norm2", dim);
    let l1 = linear(&p / "mlp" / 0, dim, 4 * dim, true);
    let l2 = linear(&p / "mlp" / 3, 4 * dim, dim, true);
    let drop = StochasticDepth::new(drop_path, StochasticDepthMode::Row).unwrap();
    let mlp = move |x: &Tensor, t| {
        x.apply(&l1).gelu("none").dropout(cfg.dropout, t).apply(&l2).dropout(cfg.dropout, t)
    };
    nn::func_t(move |x, t| {
        if cfg.v2 {
            let x = x + drop.forward_t(&attention.forward(x, t).apply(&n1), t);
            &x + drop.forward_t(&mlp(&x, t).apply(&n2), t)
        } else {
            let x = x + drop.forward_t(&attention.forward(&x.apply(&n1), t), t);
            &x + drop.forward_t(&mlp(&x.apply(&n2), t), t)
        }
    })
}

fn merge(p: nn::Path<'_>, dim: i64, v2: bool) -> impl ModuleT + use<> {
    let norm = norm(&p / "norm", if v2 { 2 * dim } else { 4 * dim });
    let reduction = linear(&p / "reduction", 4 * dim, 2 * dim, false);
    nn::func_t(move |x, _| {
        let (_, h, w, _) = x.size4().unwrap();
        let x = x.constant_pad_nd([0, 0, 0, w % 2, 0, h % 2]);
        let merged = Tensor::cat(
            &[(0, 0), (1, 0), (0, 1), (1, 1)]
                .map(|(y, x0)| x.slice(1, y, None, 2).slice(2, x0, None, 2)),
            3,
        );
        if v2 {
            merged.apply(&reduction).apply(&norm)
        } else {
            merged.apply(&norm).apply(&reduction)
        }
    })
}

pub fn swin_transformer(
    p: &nn::Path<'_>,
    cfg: SwinConfig,
    num_classes: i64,
) -> impl ModuleT + use<> {
    assert!(cfg.window > 0 && cfg.patch > 0 && cfg.depths.iter().all(|&d| d > 0));
    let f = p / "features";
    let entry = nn::conv2d(
        &f / 0 / 0,
        3,
        cfg.widths,
        cfg.patch,
        nn::ConvConfig { stride: cfg.patch, ..Default::default() },
    );
    let mut seq = nn::seq_t()
        .add(entry)
        .add_fn(|x| x.permute([0, 2, 3, 1]))
        .add(norm(&f / 0 / 2, cfg.widths));
    let mut step = 0;
    let count = cfg.depths.iter().sum::<i64>() - 1;
    for i in 0..4 {
        let dim = cfg.widths << i;
        assert!(cfg.heads[i] > 0 && dim % cfg.heads[i] == 0);
        let mut blocks = nn::seq_t();
        for j in 0..cfg.depths[i] {
            blocks = blocks.add(block(
                &f / (2 * i + 1) / j,
                dim,
                cfg.heads[i],
                j % 2 != 0,
                cfg.stochastic_depth * step as f64 / count as f64,
                cfg,
            ));
            step += 1;
        }
        seq = seq.add(blocks);
        if i < 3 {
            seq = seq.add(merge(&f / (2 * i + 2), dim, cfg.v2));
        }
    }
    seq.add(norm(p / "norm", cfg.widths * 8))
        .add_fn(|x| x.permute([0, 3, 1, 2]).adaptive_avg_pool2d([1, 1]).flat_view())
        .add(linear(p / "head", cfg.widths * 8, num_classes, true))
}

macro_rules! variants {
    ($name:ident,$dim:literal,$depths:expr,$heads:expr,$window:literal,$drop:literal,$v2:literal) => {
        pub fn $name(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
            swin_transformer(
                p,
                SwinConfig {
                    widths: $dim,
                    depths: $depths,
                    heads: $heads,
                    patch: 4,
                    window: $window,
                    stochastic_depth: $drop,
                    dropout: 0.0,
                    attention_dropout: 0.0,
                    v2: $v2,
                },
                num_classes,
            )
        }
    };
}
variants!(swin_t, 96, [2, 2, 6, 2], [3, 6, 12, 24], 7, 0.2, false);
variants!(swin_s, 96, [2, 2, 18, 2], [3, 6, 12, 24], 7, 0.3, false);
variants!(swin_b, 128, [2, 2, 18, 2], [4, 8, 16, 32], 7, 0.5, false);
variants!(swin_v2_t, 96, [2, 2, 6, 2], [3, 6, 12, 24], 8, 0.2, true);
variants!(swin_v2_s, 96, [2, 2, 18, 2], [3, 6, 12, 24], 8, 0.3, true);
variants!(swin_v2_b, 128, [2, 2, 18, 2], [4, 8, 16, 32], 8, 0.5, true);
