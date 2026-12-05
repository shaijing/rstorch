//! MaxViT image classifier with alternating local-window and grid attention.

use crate::ops::{SqueezeExcitation, StochasticDepth, StochasticDepthMode};
use rth::nn::{Init, ModuleT};
use rth::{Tensor, nn};

#[derive(Debug, Clone, Copy)]
pub struct MaxVitConfig {
    pub stem_channels: i64,
    pub block_channels: [i64; 4],
    pub block_layers: [i64; 4],
    pub partition_size: i64,
    pub head_dim: i64,
    pub stochastic_depth: f64,
    pub attention_dropout: f64,
    pub mlp_dropout: f64,
}

impl Default for MaxVitConfig {
    fn default() -> Self {
        Self {
            stem_channels: 64,
            block_channels: [64, 128, 256, 512],
            block_layers: [2, 2, 5, 2],
            partition_size: 7,
            head_dim: 32,
            stochastic_depth: 0.2,
            attention_dropout: 0.0,
            mlp_dropout: 0.0,
        }
    }
}

fn conv(
    p: nn::Path<'_>,
    input: i64,
    output: i64,
    k: i64,
    stride: i64,
    groups: i64,
    bias: bool,
) -> nn::Conv2D {
    nn::conv2d(
        p,
        input,
        output,
        k,
        nn::ConvConfig {
            stride,
            padding: k / 2,
            groups,
            bias,
            ws_init: Init::Randn { mean: 0.0, stdev: 0.02 },
            ..Default::default()
        },
    )
}

fn norm(p: nn::Path<'_>, dim: i64) -> nn::BatchNorm {
    nn::batch_norm2d(
        p,
        dim,
        nn::BatchNormConfig {
            eps: 1e-3,
            momentum: 0.01,
            ws_init: Init::Const(1.0),
            ..Default::default()
        },
    )
}

fn cna(
    p: nn::Path<'_>,
    input: i64,
    output: i64,
    k: i64,
    stride: i64,
    groups: i64,
) -> nn::SequentialT {
    nn::seq_t()
        .add(conv(&p / 0, input, output, k, stride, groups, false))
        .add(norm(&p / 1, output))
        .add_fn(|x| x.gelu("none"))
}

fn mbconv(p: nn::Path<'_>, input: i64, dim: i64, stride: i64, pdrop: f64) -> impl ModuleT + use<> {
    let mid = dim * 4;
    let proj = if stride == 2 {
        Some(
            nn::seq_t()
                .add_fn(|x| x.avg_pool2d([3; 2], [2; 2], [1; 2], false, true, None))
                .add(conv(&p / "proj" / 1, input, dim, 1, 1, 1, true)),
        )
    } else if input != dim {
        Some(nn::seq_t().add(conv(&p / "proj" / 0, input, dim, 1, 1, 1, true)))
    } else {
        None
    };
    let p = p / "layers";
    let seq = nn::seq_t()
        .add(norm(&p / "pre_norm", input))
        .add(cna(&p / "conv_a", input, mid, 1, 1, 1))
        .add(cna(&p / "conv_b", mid, mid, 3, stride, mid))
        .add(
            SqueezeExcitation::with_activations(
                &(&p / "squeeze_excitation"),
                mid,
                dim / 4,
                Tensor::silu,
                Tensor::sigmoid,
            )
            .unwrap(),
        )
        .add(conv(&p / "conv_c", mid, dim, 1, 1, 1, true));
    let drop = StochasticDepth::new(pdrop, StochasticDepthMode::Row).unwrap();
    nn::func_t(move |x, t| {
        let res =
            proj.as_ref().map(|layer| x.apply_t(layer, t)).unwrap_or_else(|| x.shallow_clone());
        res + drop.forward_t(&x.apply_t(&seq, t), t)
    })
}

fn linear(p: nn::Path<'_>, input: i64, dim: i64, bias: bool) -> nn::Linear {
    nn::linear(
        p,
        input,
        dim,
        nn::LinearConfig {
            ws_init: Init::Randn { mean: 0.0, stdev: 0.02 },
            bs_init: Some(Init::Const(0.0)),
            bias,
        },
    )
}

fn partition_layer(
    p: nn::Path<'_>,
    dim: i64,
    cfg: MaxVitConfig,
    grid: bool,
    pdrop: f64,
) -> impl ModuleT + use<> {
    let part = cfg.partition_size;
    let tokens = part * part;
    let hd = cfg.head_dim;
    let heads = dim / hd;
    let norm = nn::layer_norm(&p / "attn_layer" / 0, vec![dim], Default::default());
    let a = &p / "attn_layer" / 1;
    let qkv = linear(&a / "to_qkv", dim, 3 * dim, true);
    let merge = linear(&a / "merge", dim, dim, true);
    let table = a.var(
        "relative_position_bias_table",
        &[(2 * part - 1).pow(2), heads],
        Init::Randn { mean: 0.0, stdev: 0.02 },
    );
    let indices: Vec<_> = (0..tokens)
        .flat_map(|i| {
            (0..tokens).map(move |j| {
                (i / part - j / part + part - 1) * (2 * part - 1) + (i % part - j % part + part - 1)
            })
        })
        .collect();
    let indices = a.add(
        "relative_position_index",
        Tensor::from_slice(&indices).to_device(a.device()).view([tokens, tokens]),
        false,
    );
    let mlp = nn::seq_t()
        .add(nn::layer_norm(&p / "mlp_layer" / 0, vec![dim], Default::default()))
        .add(linear(&p / "mlp_layer" / 1, dim, 4 * dim, true))
        .add_fn(|x| x.gelu("none"))
        .add(linear(&p / "mlp_layer" / 3, 4 * dim, dim, true))
        .add_fn_t(move |x, t| x.dropout(cfg.mlp_dropout, t));
    let drop = StochasticDepth::new(pdrop, StochasticDepthMode::Row).unwrap();
    nn::func_t(move |x, t| {
        let (b, c, h, w) = x.size4().unwrap();
        assert!(
            h % part == 0 && w % part == 0,
            "MaxViT needs feature sizes divisible by the partition size"
        );
        let (ph, pw) = if grid { (h / part, w / part) } else { (part, part) };
        let (gh, gw) = (h / ph, w / pw);
        let windows = x.reshape([b, c, gh, ph, gw, pw]).permute([0, 2, 4, 3, 5, 1]).reshape([
            b,
            gh * gw,
            ph * pw,
            c,
        ]);
        let windows = if grid { windows.transpose(1, 2) } else { windows };
        let groups = windows.size()[1];
        let proj = windows
            .apply(&norm)
            .apply(&qkv)
            .reshape([b, groups, tokens, 3, heads, hd])
            .permute([3, 0, 1, 4, 2, 5]);
        let (q, k, v) = (proj.get(0), proj.get(1), proj.get(2));
        let bias = table
            .index_select(0, &indices.reshape([-1]).to_kind(rth::Kind::Int64))
            .view([tokens, tokens, heads])
            .permute([2, 0, 1]);
        let weights =
            (q.matmul(&(k * (dim as f64).powf(-0.5)).transpose(-1, -2)) + bias).softmax(-1, None);
        let attn = weights
            .matmul(&v)
            .transpose(2, 3)
            .reshape([b, groups, tokens, c])
            .apply(&merge)
            .dropout(cfg.attention_dropout, t);
        let windows = windows + drop.forward_t(&attn, t);
        let windows = &windows + drop.forward_t(&windows.apply_t(&mlp, t), t);
        let windows = if grid { windows.transpose(1, 2) } else { windows };
        windows.reshape([b, gh, gw, ph, pw, c]).permute([0, 5, 1, 3, 2, 4]).reshape([b, c, h, w])
    })
}

pub fn maxvit(p: &nn::Path<'_>, cfg: MaxVitConfig, classes: i64) -> impl ModuleT + use<> {
    assert!(cfg.partition_size > 0 && cfg.head_dim > 0 && cfg.block_layers.iter().all(|&v| v > 0));
    let mut channels = cfg.stem_channels;
    let mut seq = cna(p / "stem" / 0, 3, channels, 3, 2, 1).add(conv(
        p / "stem" / 1 / 0,
        channels,
        channels,
        3,
        1,
        1,
        true,
    ));
    let mut step = 0;
    let count = cfg.block_layers.iter().sum::<i64>() - 1;
    for (i, (dim, layers)) in cfg.block_channels.into_iter().zip(cfg.block_layers).enumerate() {
        assert!(dim >= 4 && dim % cfg.head_dim == 0);
        for j in 0..layers {
            let base = p / "blocks" / i / "layers" / j / "layers";
            let drop = cfg.stochastic_depth * step as f64 / count as f64;
            seq = seq
                .add(mbconv(&base / "MBconv", channels, dim, if j == 0 { 2 } else { 1 }, drop))
                .add(partition_layer(&base / "window_attention", dim, cfg, false, drop))
                .add(partition_layer(&base / "grid_attention", dim, cfg, true, drop));
            channels = dim;
            step += 1;
        }
    }
    seq.add_fn(|x| x.adaptive_avg_pool2d([1, 1]).flat_view())
        .add(nn::layer_norm(p / "classifier" / 2, vec![channels], Default::default()))
        .add(linear(p / "classifier" / 3, channels, channels, true))
        .add_fn(Tensor::tanh)
        .add(linear(p / "classifier" / 5, channels, classes, false))
}

pub fn maxvit_t(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
    maxvit(p, MaxVitConfig::default(), num_classes)
}
