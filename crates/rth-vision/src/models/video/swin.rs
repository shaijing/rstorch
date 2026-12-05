//! Video Swin with shifted three-dimensional attention windows.

use crate::ops::{StochasticDepthMode, stochastic_depth};
use rth::{
    Kind, Tensor,
    nn::{self, Module, ModuleT},
};

#[derive(Clone, Copy, Debug)]
pub struct VideoSwinConfig {
    pub patch_size: [i64; 3],
    pub embed_dim: i64,
    pub depths: [usize; 4],
    pub heads: [i64; 4],
    pub window_size: [i64; 3],
    pub stochastic_depth: f64,
    pub dropout: f64,
    pub attention_dropout: f64,
}

impl Default for VideoSwinConfig {
    fn default() -> Self {
        Self {
            patch_size: [2, 4, 4],
            embed_dim: 96,
            depths: [2, 2, 6, 2],
            heads: [3, 6, 12, 24],
            window_size: [8, 7, 7],
            stochastic_depth: 0.1,
            dropout: 0.0,
            attention_dropout: 0.0,
        }
    }
}

fn layer_norm(path: nn::Path<'_>, dim: i64) -> nn::LayerNorm {
    nn::layer_norm(path, vec![dim], Default::default())
}

fn linear(path: nn::Path<'_>, input: i64, output: i64, bias: bool) -> nn::Linear {
    nn::linear(
        path,
        input,
        output,
        nn::LinearConfig {
            ws_init: nn::Init::Randn { mean: 0.0, stdev: 0.02 },
            bs_init: Some(nn::Init::Const(0.0)),
            bias,
        },
    )
}

fn spatial(x: &Tensor) -> [i64; 3] {
    let s = x.size();
    [s[1], s[2], s[3]]
}

fn pad_sizes(size: [i64; 3], window: [i64; 3]) -> [i64; 3] {
    std::array::from_fn(|i| (window[i] - size[i] % window[i]) % window[i])
}

fn partition(x: &Tensor, [d, h, w]: [i64; 3]) -> Tensor {
    let s = x.size();
    x.reshape(&[s[0], s[1] / d, d, s[2] / h, h, s[3] / w, w, s[4]][..])
        .permute([0, 1, 3, 5, 2, 4, 6, 7])
        .reshape([-1, d * h * w, s[4]])
}

#[derive(Debug)]
struct Attention {
    qkv: nn::Linear,
    proj: nn::Linear,
    table: Tensor,
    index: Tensor,
    window: [i64; 3],
    shift: [i64; 3],
    heads: i64,
    dropout: f64,
    attention_dropout: f64,
}

impl Attention {
    fn new(
        path: nn::Path<'_>,
        dim: i64,
        heads: i64,
        config: VideoSwinConfig,
        shifted: bool,
    ) -> Self {
        let window = config.window_size;
        let [d, h, w] = window;
        let count = d * h * w;
        let coords: Vec<_> =
            (0..d).flat_map(|i| (0..h).flat_map(move |j| (0..w).map(move |k| (i, j, k)))).collect();
        let indices: Vec<_> = coords
            .iter()
            .flat_map(|&(i, j, k)| {
                coords.iter().map(move |&(a, b, c)| {
                    (((i - a + d - 1) * (2 * h - 1)) + j - b + h - 1) * (2 * w - 1) + k - c + w - 1
                })
            })
            .collect();
        Self {
            qkv: linear(&path / "qkv", dim, dim * 3, true),
            proj: linear(&path / "proj", dim, dim, true),
            table: path.randn(
                "relative_position_bias_table",
                &[(2 * d - 1) * (2 * h - 1) * (2 * w - 1), heads],
                0.0,
                0.02,
            ),
            index: path.add(
                "relative_position_index",
                Tensor::from_slice(&indices).view([count, count]).to_device(path.device()),
                false,
            ),
            window,
            shift: if shifted { window.map(|s| s / 2) } else { [0; 3] },
            heads,
            dropout: config.dropout,
            attention_dropout: config.attention_dropout,
        }
    }

    fn apply(&self, input: &Tensor, train: bool) -> Tensor {
        let size = spatial(input);
        let s = input.size();
        let (batch, channels) = (s[0], s[4]);
        let window = std::array::from_fn(|i| self.window[i].min(size[i]));
        let shift: [i64; 3] =
            std::array::from_fn(|i| if size[i] <= self.window[i] { 0 } else { self.shift[i] });
        let [pd, ph, pw] = pad_sizes(size, window);
        let mut x = input.constant_pad_nd([0, 0, 0, pw, 0, ph, 0, pd]);
        let [d, h, w] = spatial(&x);
        let [wd, wh, ww] = window;
        let windows = (d / wd) * (h / wh) * (w / ww);
        let tokens = wd * wh * ww;
        let head_dim = channels / self.heads;
        let shifted = shift != [0; 3];
        if shifted {
            x = x.roll(shift.map(|s| -s), [1, 2, 3]);
        }
        let x = partition(&x, window);
        let qkv = self
            .qkv
            .forward(&x)
            .view([batch * windows, tokens, 3, self.heads, head_dim])
            .permute([2, 0, 3, 1, 4]);
        let v = qkv.get(2);
        let query = qkv.get(0) * (head_dim as f64).sqrt().recip();
        let index =
            self.index.narrow(0, 0, tokens).narrow(1, 0, tokens).reshape([-1]).to_kind(Kind::Int64);
        let rel = self
            .table
            .index_select(0, &index)
            .view([tokens, tokens, self.heads])
            .permute([2, 0, 1])
            .unsqueeze(0);
        let mut logits = query.matmul(&qkv.get(1).transpose(-2, -1)) + rel;
        if shifted {
            let regions = |count, win, s| {
                let p = Tensor::arange(count, (Kind::Int64, input.device()));
                if s == 0 {
                    p.zeros_like()
                } else {
                    p.ge(count - win).to_kind(Kind::Int64) + p.ge(count - s).to_kind(Kind::Int64)
                }
            };
            let mask = regions(d, wd, shift[0]).view([d, 1, 1]) * 9
                + regions(h, wh, shift[1]).view([1, h, 1]) * 3
                + regions(w, ww, shift[2]).view([1, 1, w]);
            let mask = partition(&mask.view([1, d, h, w, 1]), window).squeeze_dim(-1);
            let mask =
                mask.unsqueeze(-1).ne_tensor(&mask.unsqueeze(-2)).to_kind(logits.kind()) * -100.0;
            logits = (logits.view([batch, windows, self.heads, tokens, tokens])
                + mask.unsqueeze(0).unsqueeze(2))
            .view([-1, self.heads, tokens, tokens]);
        }
        let x = logits
            .softmax(-1, None)
            .dropout(self.attention_dropout, train)
            .matmul(&v)
            .transpose(1, 2)
            .reshape([-1, tokens, channels]);
        let mut x = self
            .proj
            .forward(&x)
            .dropout(self.dropout, train)
            .view(&[batch, d / wd, h / wh, w / ww, wd, wh, ww, channels][..])
            .permute([0, 1, 4, 2, 5, 3, 6, 7])
            .reshape([batch, d, h, w, channels]);
        if shifted {
            x = x.roll(shift, [1, 2, 3]);
        }
        x.narrow(1, 0, size[0]).narrow(2, 0, size[1]).narrow(3, 0, size[2]).contiguous()
    }
}

fn block(
    path: nn::Path<'_>,
    dim: i64,
    heads: i64,
    config: VideoSwinConfig,
    shifted: bool,
    depth: f64,
) -> impl ModuleT + use<> {
    let trans = Attention::new(&path / "attn", dim, heads, config, shifted);
    let n1 = layer_norm(&path / "norm1", dim);
    let n2 = layer_norm(&path / "norm2", dim);
    let a = linear(&path / "mlp" / "0", dim, 4 * dim, true);
    let b = linear(&path / "mlp" / "3", 4 * dim, dim, true);
    nn::func_t(move |xs, train| {
        let attn = trans.apply(&n1.forward(xs), train);
        let x = xs + stochastic_depth(&attn, depth, StochasticDepthMode::Row, train).unwrap();
        let f = n2
            .forward(&x)
            .apply(&a)
            .gelu("none")
            .dropout(config.dropout, train)
            .apply(&b)
            .dropout(config.dropout, train);
        x + stochastic_depth(&f, depth, StochasticDepthMode::Row, train).unwrap()
    })
}

fn merge(path: nn::Path<'_>, dim: i64) -> impl ModuleT + use<> {
    let n = layer_norm(&path / "norm", 4 * dim);
    let l = linear(&path / "reduction", 4 * dim, 2 * dim, false);
    nn::func_t(move |xs, _| {
        let [_, h, w] = spatial(xs);
        let x = xs.constant_pad_nd([0, 0, 0, w % 2, 0, h % 2]);
        let pieces = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .map(|(i, j)| x.slice(2, i, None::<i64>, 2).slice(3, j, None::<i64>, 2));
        Tensor::cat(&pieces, -1).apply(&n).apply(&l)
    })
}

#[derive(Debug)]
pub struct VideoSwin {
    patch_size: [i64; 3],
    patch: nn::Conv3D,
    patch_norm: nn::LayerNorm,
    features: nn::SequentialT,
    norm: nn::LayerNorm,
    head: nn::Linear,
    dropout: f64,
}

impl VideoSwin {
    pub fn new(path: &nn::Path<'_>, classes: i64, config: VideoSwinConfig) -> Self {
        assert!(config.depths.iter().all(|&d| d > 0));
        assert!(config.patch_size.iter().chain(&config.window_size).all(|&v| v > 0));
        assert!(config.embed_dim > 0 && classes > 0);
        assert!(
            config
                .heads
                .iter()
                .enumerate()
                .all(|(i, &h)| h > 0 && (config.embed_dim << i) % h == 0)
        );
        let fan_in = 3 * config.patch_size.iter().product::<i64>();
        let bound = (fan_in as f64).sqrt().recip();
        let init = nn::Init::Uniform { lo: -bound, up: bound };
        let patch = nn::conv(
            path / "patch_embed" / "proj",
            3,
            config.embed_dim,
            config.patch_size,
            nn::ConvConfigND {
                stride: config.patch_size,
                padding: [0; 3],
                dilation: [1; 3],
                groups: 1,
                bias: true,
                ws_init: init,
                bs_init: init,
                padding_mode: nn::PaddingMode::Zeros,
            },
        );
        let patch_norm = layer_norm(path / "patch_embed" / "norm", config.embed_dim);
        let mut features = nn::seq_t();
        let total = config.depths.iter().sum::<usize>();
        let mut offset = 0;
        for i in 0..4 {
            let dim = config.embed_dim << i;
            let p = path / "features" / (2 * i);
            let mut stage = nn::seq_t();
            for j in 0..config.depths[i] {
                let depth = config.stochastic_depth * (offset + j) as f64 / (total - 1) as f64;
                stage = stage.add(block(&p / j, dim, config.heads[i], config, j % 2 == 1, depth));
            }
            features = features.add(stage);
            if i < 3 {
                features = features.add(merge(path / "features" / (2 * i + 1), dim));
            }
            offset += config.depths[i];
        }
        let dim = config.embed_dim * 8;
        Self {
            patch_size: config.patch_size,
            patch,
            patch_norm,
            features,
            norm: layer_norm(path / "norm", dim),
            head: linear(path / "head", dim, classes, true),
            dropout: config.dropout,
        }
    }

    pub fn features_t(&self, input: &Tensor, train: bool) -> Tensor {
        let s = input.size();
        assert!(
            s.len() == 5 && s[1] == 3 && s[2..].iter().all(|&v| v > 0),
            "Video Swin expects BCTHW RGB clips"
        );
        let [d, h, w] = pad_sizes([s[2], s[3], s[4]], self.patch_size);
        let x = input
            .constant_pad_nd([0, w, 0, h, 0, d])
            .apply(&self.patch)
            .permute([0, 2, 3, 4, 1])
            .apply(&self.patch_norm)
            .dropout(self.dropout, train);
        self.features.forward_t(&x, train).apply(&self.norm).permute([0, 4, 1, 2, 3])
    }
}

impl ModuleT for VideoSwin {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.features_t(input, train).adaptive_avg_pool3d([1; 3]).flatten(1, -1).apply(&self.head)
    }
}

pub fn swin3d_t(path: &nn::Path<'_>, classes: i64) -> VideoSwin {
    VideoSwin::new(path, classes, Default::default())
}
pub fn swin3d_s(path: &nn::Path<'_>, classes: i64) -> VideoSwin {
    VideoSwin::new(path, classes, VideoSwinConfig { depths: [2, 2, 18, 2], ..Default::default() })
}
pub fn swin3d_b(path: &nn::Path<'_>, classes: i64) -> VideoSwin {
    VideoSwin::new(
        path,
        classes,
        VideoSwinConfig {
            depths: [2, 2, 18, 2],
            embed_dim: 128,
            heads: [4, 8, 16, 32],
            ..Default::default()
        },
    )
}
