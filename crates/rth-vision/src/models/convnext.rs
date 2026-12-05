//! ConvNeXt image classifiers.

use crate::ops::{StochasticDepth, StochasticDepthMode};
use rth::nn::{Init, ModuleT};
use rth::{Tensor, nn};

fn spatial_norm(p: nn::Path<'_>, channels: i64) -> impl ModuleT + use<> {
    let norm =
        nn::layer_norm(p, vec![channels], nn::LayerNormConfig { eps: 1e-6, ..Default::default() });
    nn::func_t(move |x, _| x.permute([0, 2, 3, 1]).apply(&norm).permute([0, 3, 1, 2]))
}

fn conv(
    p: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: i64,
    stride: i64,
    padding: i64,
    groups: i64,
) -> nn::Conv2D {
    nn::conv2d(
        p,
        input,
        output,
        kernel,
        nn::ConvConfig {
            stride,
            padding,
            groups,
            ws_init: Init::Randn { mean: 0.0, stdev: 0.02 },
            ..Default::default()
        },
    )
}

fn linear(p: nn::Path<'_>, input: i64, output: i64) -> nn::Linear {
    nn::linear(
        p,
        input,
        output,
        nn::LinearConfig {
            ws_init: Init::Randn { mean: 0.0, stdev: 0.02 },
            bs_init: Some(Init::Const(0.0)),
            ..Default::default()
        },
    )
}

fn block(p: nn::Path<'_>, dim: i64, p_drop: f64) -> impl ModuleT + use<> {
    let scale = p.var("layer_scale", &[dim, 1, 1], Init::Const(1e-6));
    let p = p / "block";
    let depthwise = conv(&p / 0, dim, dim, 7, 1, 3, dim);
    let norm =
        nn::layer_norm(&p / 2, vec![dim], nn::LayerNormConfig { eps: 1e-6, ..Default::default() });
    let expand = linear(&p / 3, dim, 4 * dim);
    let contract = linear(&p / 5, 4 * dim, dim);
    let depth = StochasticDepth::new(p_drop, StochasticDepthMode::Row).unwrap();
    nn::func_t(move |x, train| {
        let residual = x
            .apply(&depthwise)
            .permute([0, 2, 3, 1])
            .apply(&norm)
            .apply(&expand)
            .gelu("none")
            .apply(&contract)
            .permute([0, 3, 1, 2]);
        x + depth.forward_t(&(residual * &scale), train)
    })
}

/// Constructs a ConvNeXt classifier using per-stage widths and depths.
pub fn convnext(
    p: &nn::Path<'_>,
    dims: [i64; 4],
    depths: [i64; 4],
    drop: f64,
    num_classes: i64,
) -> impl ModuleT + use<> {
    assert!(depths.iter().all(|&n| n > 0) && dims.iter().all(|&d| d > 0));
    let f = p / "features";
    let mut features = nn::seq_t().add(
        nn::seq_t()
            .add(conv(&f / 0 / 0, 3, dims[0], 4, 4, 0, 1))
            .add(spatial_norm(&f / 0 / 1, dims[0])),
    );
    let last = depths.iter().sum::<i64>() - 1;
    let mut step = 0;
    for (stage, (&dim, &depth)) in dims.iter().zip(depths.iter()).enumerate() {
        let index = 2 * stage + 1;
        let mut blocks = nn::seq_t();
        for i in 0..depth {
            blocks = blocks.add(block(&f / index / i, dim, drop * step as f64 / last as f64));
            step += 1;
        }
        features = features.add(blocks);
        if stage + 1 < dims.len() {
            features =
                features.add(nn::seq_t().add(spatial_norm(&f / (index + 1) / 0, dim)).add(conv(
                    &f / (index + 1) / 1,
                    dim,
                    dims[stage + 1],
                    2,
                    2,
                    0,
                    1,
                )));
        }
    }
    features
        .add_fn(|x| x.adaptive_avg_pool2d([1, 1]))
        .add(spatial_norm(p / "classifier" / 0, dims[3]))
        .add_fn(Tensor::flat_view)
        .add(linear(p / "classifier" / 2, dims[3], num_classes))
}

macro_rules! variants {
    ($name:ident, $dims:expr, $depths:expr, $drop:expr) => {
        pub fn $name(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
            convnext(p, $dims, $depths, $drop, num_classes)
        }
    };
}

variants!(convnext_tiny, [96, 192, 384, 768], [3, 3, 9, 3], 0.1);
variants!(convnext_small, [96, 192, 384, 768], [3, 3, 27, 3], 0.4);
variants!(convnext_base, [128, 256, 512, 1024], [3, 3, 27, 3], 0.5);
variants!(convnext_large, [192, 384, 768, 1536], [3, 3, 27, 3], 0.5);
