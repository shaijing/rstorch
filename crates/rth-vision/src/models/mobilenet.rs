//! MobileNet V2 implementation.
//! <https://ai.googleblog.com/2018/04/mobilenetv2-next-generation-of-on.htmla>
use rth::nn::{self, ModuleT};

#[allow(clippy::identity_op)]
// Conv2D + BatchNorm2D + ReLU6
fn cbr(p: nn::Path, c_in: i64, c_out: i64, ks: i64, stride: i64, g: i64) -> impl ModuleT + use<> {
    let conv2d = nn::ConvConfig {
        stride,
        padding: (ks - 1) / 2,
        groups: g,
        bias: false,
        ..Default::default()
    };
    nn::seq_t()
        .add(nn::conv2d(&p / 0, c_in, c_out, ks, conv2d))
        .add(nn::batch_norm2d(&p / 1, c_out, Default::default()))
        .add_fn(|xs| xs.relu().clamp_max(6.))
}

// Inverted Residual block.
fn inv(p: nn::Path, c_in: i64, c_out: i64, stride: i64, er: i64) -> impl ModuleT + use<> {
    let c_hidden = er * c_in;
    let mut conv = nn::seq_t();
    let mut id = 0;
    if er != 1 {
        conv = conv.add(cbr(&p / id, c_in, c_hidden, 1, 1, 1));
        id += 1;
    }
    conv = conv
        .add(cbr(&p / id, c_hidden, c_hidden, 3, stride, c_hidden))
        .add(nn::conv2d(&p / (id + 1), c_hidden, c_out, 1, nn::no_bias()))
        .add(nn::batch_norm2d(&p / (id + 2), c_out, Default::default()));
    nn::func_t(move |xs, train| {
        let ys = xs.apply_t(&conv, train);
        if stride == 1 && c_in == c_out {
            xs + ys
        } else {
            ys
        }
    })
}

const INVERTED_RESIDUAL_SETTINGS: [(i64, i64, i64, i64); 7] = [
    (1, 16, 1, 1),
    (6, 24, 2, 2),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1),
];

#[allow(clippy::identity_op)]
pub fn v2(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    let f_p = p / "features";
    let c_p = p / "classifier";
    let mut c_in = 32;
    let mut features = nn::seq_t().add(cbr(&f_p / "0", 3, c_in, 3, 2, 1));
    let mut layer_id = 1;
    for &(er, c_out, n, stride) in INVERTED_RESIDUAL_SETTINGS.iter() {
        for i in 0..n {
            let stride = if i == 0 { stride } else { 1 };
            let f_p = &f_p / layer_id;
            features = features.add(inv(&f_p / "conv", c_in, c_out, stride, er));
            c_in = c_out;
            layer_id += 1;
        }
    }
    features = features.add(cbr(&f_p / layer_id, c_in, 1280, 1, 1, 1));
    let classifier = nn::seq_t().add_fn_t(|xs, train| xs.dropout(0.2, train)).add(nn::linear(
        &c_p / 1,
        1280,
        nclasses,
        Default::default(),
    ));
    nn::func_t(move |xs, train| {
        xs.apply_t(&features, train)
            .adaptive_avg_pool2d([1, 1])
            .flat_view()
            .apply_t(&classifier, train)
    })
}

type V3Block = (i64, i64, i64, bool, bool, i64);
const V3_LARGE: [V3Block; 15] = [
    (3, 16, 16, false, false, 1),
    (3, 64, 24, false, false, 2),
    (3, 72, 24, false, false, 1),
    (5, 72, 40, true, false, 2),
    (5, 120, 40, true, false, 1),
    (5, 120, 40, true, false, 1),
    (3, 240, 80, false, true, 2),
    (3, 200, 80, false, true, 1),
    (3, 184, 80, false, true, 1),
    (3, 184, 80, false, true, 1),
    (3, 480, 112, true, true, 1),
    (3, 672, 112, true, true, 1),
    (5, 672, 160, true, true, 2),
    (5, 960, 160, true, true, 1),
    (5, 960, 160, true, true, 1),
];
const V3_SMALL: [V3Block; 11] = [
    (3, 16, 16, true, false, 2),
    (3, 72, 24, false, false, 2),
    (3, 88, 24, false, false, 1),
    (5, 96, 40, true, true, 2),
    (5, 240, 40, true, true, 1),
    (5, 240, 40, true, true, 1),
    (5, 120, 48, true, true, 1),
    (5, 144, 48, true, true, 1),
    (5, 288, 96, true, true, 2),
    (5, 576, 96, true, true, 1),
    (5, 576, 96, true, true, 1),
];

fn v3_conv(
    p: nn::Path<'_>,
    input: i64,
    out: i64,
    kernel: i64,
    stride: i64,
    dilation: i64,
    groups: i64,
    activate: Option<fn(&rth::Tensor) -> rth::Tensor>,
) -> nn::SequentialT {
    let conv = nn::conv2d(
        &p / 0,
        input,
        out,
        kernel,
        nn::ConvConfig {
            stride,
            dilation,
            groups,
            padding: ((kernel - 1) / 2) * dilation,
            bias: false,
            ws_init: nn::Init::Kaiming {
                dist: nn::init::NormalOrUniform::Normal,
                fan: nn::init::FanInOut::FanOut,
                non_linearity: nn::init::NonLinearity::ReLU,
            },
            ..Default::default()
        },
    );
    let norm = nn::batch_norm2d(
        &p / 1,
        out,
        nn::BatchNormConfig {
            eps: 0.001,
            momentum: 0.01,
            ws_init: nn::Init::Const(1.0),
            ..Default::default()
        },
    );
    let layers = nn::seq_t().add(conv).add(norm);
    match activate {
        Some(func) => layers.add_fn(func),
        None => layers,
    }
}

fn v3_block_layers(
    p: nn::Path<'_>,
    input: i64,
    cfg: V3Block,
    dilation: i64,
    first: i64,
) -> nn::SequentialT {
    let (k, expanded, out, se, hs, stride) = cfg;
    let activation: fn(&rth::Tensor) -> rth::Tensor =
        if hs { rth::Tensor::hardswish } else { rth::Tensor::relu };
    let mut layers = nn::seq_t();
    if input != expanded && first == 0 {
        layers = layers.add(v3_conv(&p / 0, input, expanded, 1, 1, 1, 1, Some(activation)));
    }
    let index = first + layers.len();
    layers = layers.add(v3_conv(
        &p / index,
        expanded,
        expanded,
        k,
        if dilation > 1 { 1 } else { stride },
        dilation,
        expanded,
        Some(activation),
    ));
    if se {
        let value = expanded / 4;
        let rounded = ((value + 4) / 8 * 8).max(8);
        let squeeze = if 10 * rounded < value * 9 { rounded + 8 } else { rounded };
        let index = first + layers.len();
        layers = layers.add(
            crate::ops::SqueezeExcitation::with_activations(
                &(&p / index),
                expanded,
                squeeze,
                rth::Tensor::relu,
                rth::Tensor::hardsigmoid,
            )
            .unwrap(),
        );
    }
    let index = first + layers.len();
    layers = layers.add(v3_conv(&p / index, expanded, out, 1, 1, 1, 1, None));
    layers
}

fn v3_block(p: nn::Path<'_>, input: i64, cfg: V3Block, dilation: i64) -> impl ModuleT + use<> {
    let layers = v3_block_layers(p / "block", input, cfg, dilation, 0);
    nn::func_t(move |x, train| {
        let y = x.apply_t(&layers, train);
        if cfg.5 == 1 && input == cfg.2 {
            x + y
        } else {
            y
        }
    })
}

/// The SSDLite C4 split is at the expansion inside the stride-two block.
pub(crate) fn v3_ssdlite_features(vs: &nn::Path<'_>) -> (nn::SequentialT, nn::SequentialT) {
    let mut c = 16;
    let path = vs / 0;
    let mut low =
        nn::seq_t().add(v3_conv(&path / 0, 3, c, 3, 2, 1, 1, Some(rth::Tensor::hardswish)));
    for (i, &cfg) in V3_LARGE[..12].iter().enumerate() {
        low = low.add(v3_block(&path / (i + 1), c, cfg, 1));
        c = cfg.2;
    }
    low = low.add(v3_conv(&path / 13, c, 672, 1, 1, 1, 1, Some(rth::Tensor::hardswish)));
    let path = vs / 1;
    let mut first = V3_LARGE[12];
    first.2 /= 2;
    let mut high = nn::seq_t().add(v3_block_layers(&path / 0, c, first, 1, 1));
    c = first.2;
    for (i, &cfg) in V3_LARGE[13..].iter().enumerate() {
        let mut cfg = cfg;
        cfg.1 /= 2;
        cfg.2 /= 2;
        high = high.add(v3_block(&path / (i + 1), c, cfg, 1));
        c = cfg.2;
    }
    high = high.add(v3_conv(&path / 3, c, 6 * c, 1, 1, 1, 1, Some(rth::Tensor::hardswish)));
    (low, high)
}

fn v3_features(vs: &nn::Path<'_>, blocks: &[V3Block], dilated: bool) -> nn::SequentialT {
    let mut c = 16;
    let mut features =
        nn::seq_t().add(v3_conv(vs / 0, 3, c, 3, 2, 1, 1, Some(rth::Tensor::hardswish)));
    for (index, &cfg) in blocks.iter().enumerate() {
        let dilation = if dilated && index >= blocks.len() - 3 { 2 } else { 1 };
        features = features.add(v3_block(vs / (index + 1), c, cfg, dilation));
        c = cfg.2;
    }
    features.add(v3_conv(
        vs / (blocks.len() + 1),
        c,
        6 * c,
        1,
        1,
        1,
        1,
        Some(rth::Tensor::hardswish),
    ))
}

/// Builds the large classifier's features for use by detection and segmentation models.
/// Supply the `features` weight path.
pub fn v3_large_features(vs: &nn::Path<'_>, dilated: bool) -> nn::SequentialT {
    v3_features(vs, &V3_LARGE, dilated)
}

/// Builds the small classifier's features under the supplied `features` path.
pub fn v3_small_features(vs: &nn::Path<'_>, dilated: bool) -> nn::SequentialT {
    v3_features(vs, &V3_SMALL, dilated)
}

fn v3_model(
    p: &nn::Path<'_>,
    features: nn::SequentialT,
    input: i64,
    hidden: i64,
    classes: i64,
) -> impl ModuleT + use<> {
    let config = nn::LinearConfig {
        ws_init: nn::Init::Randn { mean: 0.0, stdev: 0.01 },
        bs_init: Some(nn::Init::Const(0.0)),
        bias: true,
    };
    features
        .add_fn(|x| x.adaptive_avg_pool2d([1, 1]).flat_view())
        .add(nn::linear(p / "classifier" / 0, input, hidden, config))
        .add_fn(rth::Tensor::hardswish)
        .add_fn_t(|x, train| x.dropout(0.2, train))
        .add(nn::linear(p / "classifier" / 3, hidden, classes, config))
}

pub fn mobilenet_v3_large(p: &nn::Path<'_>, classes: i64) -> impl ModuleT + use<> {
    v3_model(p, v3_large_features(&(p / "features"), false), 960, 1280, classes)
}

pub fn mobilenet_v3_small(p: &nn::Path<'_>, classes: i64) -> impl ModuleT + use<> {
    v3_model(p, v3_small_features(&(p / "features"), false), 576, 1024, classes)
}
