//! EfficientNet implementation.
use rth::nn::{self, ConvConfig, Module, ModuleT};
use rth::Tensor;

const BATCH_NORM_MOMENTUM: f64 = 0.99;
const BATCH_NORM_EPSILON: f64 = 1e-3;

// Based on the Python version from torchvision.
// https://github.com/pytorch/vision/blob/0d75d9e5516f446c9c0ef93bd4ed9fea13992d06/torchvision/models/efficientnet.py#L47
#[derive(Debug, Clone, Copy)]
pub struct MBConvConfig {
    expand_ratio: f64,
    kernel: i64,
    stride: i64,
    input_channels: i64,
    out_channels: i64,
    num_layers: usize,
}

fn make_divisible(v: f64, divisor: i64) -> i64 {
    let min_value = divisor;
    let new_v = i64::max(min_value, (v + divisor as f64 * 0.5) as i64 / divisor * divisor);
    if (new_v as f64) < 0.9 * v {
        new_v + divisor
    } else {
        new_v
    }
}

fn bneck_confs(width_mult: f64, depth_mult: f64) -> Vec<MBConvConfig> {
    let bneck_conf = |e, k, s, i, o, n| {
        let input_channels = make_divisible(i as f64 * width_mult, 8);
        let out_channels = make_divisible(o as f64 * width_mult, 8);
        let num_layers = (n as f64 * depth_mult).ceil() as usize;
        MBConvConfig {
            expand_ratio: e,
            kernel: k,
            stride: s,
            input_channels,
            out_channels,
            num_layers,
        }
    };
    vec![
        bneck_conf(1., 3, 1, 32, 16, 1),
        bneck_conf(6., 3, 2, 16, 24, 2),
        bneck_conf(6., 5, 2, 24, 40, 2),
        bneck_conf(6., 3, 2, 40, 80, 3),
        bneck_conf(6., 5, 1, 80, 112, 3),
        bneck_conf(6., 5, 2, 112, 192, 4),
        bneck_conf(6., 3, 1, 192, 320, 1),
    ]
}

impl MBConvConfig {
    fn b0() -> Vec<Self> {
        bneck_confs(1.0, 1.0)
    }
    fn b1() -> Vec<Self> {
        bneck_confs(1.0, 1.1)
    }
    fn b2() -> Vec<Self> {
        bneck_confs(1.1, 1.2)
    }
    fn b3() -> Vec<Self> {
        bneck_confs(1.2, 1.4)
    }
    fn b4() -> Vec<Self> {
        bneck_confs(1.4, 1.8)
    }
    fn b5() -> Vec<Self> {
        bneck_confs(1.6, 2.2)
    }
    fn b6() -> Vec<Self> {
        bneck_confs(1.8, 2.6)
    }
    fn b7() -> Vec<Self> {
        bneck_confs(2.0, 3.1)
    }
}

/// Conv2D with same padding.
#[derive(Debug)]
struct Conv2DSame {
    conv2d: nn::Conv2D,
    s: i64,
    k: i64,
}

impl Conv2DSame {
    fn new(vs: nn::Path, i: i64, o: i64, k: i64, stride: i64, groups: i64, b: bool) -> Self {
        let conv_config = nn::ConvConfig { stride, groups, bias: b, ..Default::default() };
        let conv2d = nn::conv2d(vs, i, o, k, conv_config);
        Self { conv2d, s: stride, k }
    }
}

impl Module for Conv2DSame {
    fn forward(&self, xs: &Tensor) -> Tensor {
        let s = self.s;
        let k = self.k;
        let size = xs.size();
        let ih = size[2];
        let iw = size[3];
        let oh = (ih + s - 1) / s;
        let ow = (iw + s - 1) / s;
        let pad_h = i64::max((oh - 1) * s + k - ih, 0);
        let pad_w = i64::max((ow - 1) * s + k - iw, 0);
        if pad_h > 0 || pad_w > 0 {
            xs.zero_pad2d(pad_w / 2, pad_w - pad_w / 2, pad_h / 2, pad_h - pad_h / 2)
                .apply(&self.conv2d)
        } else {
            xs.apply(&self.conv2d)
        }
    }
}

#[derive(Debug)]
struct ConvNormActivation {
    conv2d: Conv2DSame,
    bn2d: nn::BatchNorm,
    activation: bool,
}

impl ConvNormActivation {
    fn new(vs: nn::Path, i: i64, o: i64, k: i64, stride: i64, groups: i64) -> Self {
        let conv2d = Conv2DSame::new(&vs / 0, i, o, k, stride, groups, false);
        let bn_config = nn::BatchNormConfig {
            momentum: 1.0 - BATCH_NORM_MOMENTUM,
            eps: BATCH_NORM_EPSILON,
            ..Default::default()
        };
        let bn2d = nn::batch_norm2d(&vs / 1, o, bn_config);
        Self { conv2d, bn2d, activation: true }
    }

    fn no_activation(self) -> Self {
        Self { activation: false, ..self }
    }
}

impl ModuleT for ConvNormActivation {
    fn forward_t(&self, xs: &Tensor, t: bool) -> Tensor {
        let xs = xs.apply(&self.conv2d).apply_t(&self.bn2d, t);
        if self.activation {
            swish(&xs)
        } else {
            xs
        }
    }
}

#[derive(Debug)]
struct SqueezeExcitation {
    fc1: Conv2DSame,
    fc2: Conv2DSame,
}

impl SqueezeExcitation {
    fn new(vs: nn::Path, input_channels: i64, squeeze_channels: i64) -> Self {
        let fc1 = Conv2DSame::new(&vs / "fc1", input_channels, squeeze_channels, 1, 1, 1, true);
        let fc2 = Conv2DSame::new(&vs / "fc2", squeeze_channels, input_channels, 1, 1, 1, true);
        Self { fc1, fc2 }
    }
}

impl ModuleT for SqueezeExcitation {
    fn forward_t(&self, xs: &Tensor, t: bool) -> Tensor {
        let pooled = xs.adaptive_avg_pool2d([1, 1]).apply_t(&self.fc1, t);
        let scale = swish(&pooled).apply_t(&self.fc2, t).sigmoid();
        scale * xs
    }
}

#[derive(Debug)]
struct MBConv {
    expand_cna: Option<ConvNormActivation>,
    depthwise_cna: ConvNormActivation,
    squeeze_excitation: SqueezeExcitation,
    project_cna: ConvNormActivation,
    config: MBConvConfig,
}

impl MBConv {
    fn new(vs: nn::Path, c: MBConvConfig) -> Self {
        let vs = &vs / "block";
        let exp = make_divisible(c.input_channels as f64 * c.expand_ratio, 8);
        let expand_cna = if exp != c.input_channels {
            Some(ConvNormActivation::new(&vs / 0, c.input_channels, exp, 1, 1, 1))
        } else {
            None
        };
        let start_index = if expand_cna.is_some() { 1 } else { 0 };
        let depthwise_cna =
            ConvNormActivation::new(&vs / start_index, exp, exp, c.kernel, c.stride, exp);
        let squeeze_channels = i64::max(1, c.input_channels / 4);
        let squeeze_excitation =
            SqueezeExcitation::new(&vs / (start_index + 1), exp, squeeze_channels);
        let project_cna =
            ConvNormActivation::new(&vs / (start_index + 2), exp, c.out_channels, 1, 1, 1)
                .no_activation();
        Self { expand_cna, depthwise_cna, squeeze_excitation, project_cna, config: c }
    }
}

impl ModuleT for MBConv {
    fn forward_t(&self, xs: &Tensor, t: bool) -> Tensor {
        let use_res_connect =
            self.config.stride == 1 && self.config.input_channels == self.config.out_channels;
        let ys = match &self.expand_cna {
            Some(expand_cna) => xs.apply_t(expand_cna, t),
            None => xs.shallow_clone(),
        };
        let ys = ys
            .apply_t(&self.depthwise_cna, t)
            .apply_t(&self.squeeze_excitation, t)
            .apply_t(&self.project_cna, t);
        if use_res_connect {
            ys + xs
        } else {
            ys
        }
    }
}

fn swish(xs: &Tensor) -> Tensor {
    xs * xs.sigmoid()
}

#[derive(Debug)]
struct EfficientNet {
    init_cna: ConvNormActivation,
    blocks: Vec<MBConv>,
    final_cna: ConvNormActivation,
    classifier: nn::Linear,
}

impl EfficientNet {
    fn new(p: &nn::Path, configs: Vec<MBConvConfig>, nclasses: i64) -> Self {
        let f_p = p / "features";
        let first_in_c = configs[0].input_channels;
        let last_out_c = configs.last().unwrap().out_channels;
        let final_out_c = 4 * last_out_c;
        let init_cna = ConvNormActivation::new(&f_p / 0, 3, first_in_c, 3, 2, 1);
        let nconfigs = configs.len();
        let mut blocks = vec![];
        for (index, cnf) in configs.into_iter().enumerate() {
            let f_p = &f_p / (index + 1);
            for r_index in 0..cnf.num_layers {
                let cnf = if r_index == 0 {
                    cnf
                } else {
                    MBConvConfig { input_channels: cnf.out_channels, stride: 1, ..cnf }
                };
                blocks.push(MBConv::new(&f_p / r_index, cnf))
            }
        }
        let final_cna =
            ConvNormActivation::new(&f_p / (nconfigs + 1), last_out_c, final_out_c, 1, 1, 1);
        let classifier =
            nn::linear(p / "classifier" / 1, final_out_c, nclasses, Default::default());
        Self { init_cna, blocks, final_cna, classifier }
    }
}

impl ModuleT for EfficientNet {
    fn forward_t(&self, xs: &Tensor, t: bool) -> Tensor {
        let mut xs = xs.apply_t(&self.init_cna, t);
        for block in self.blocks.iter() {
            xs = xs.apply_t(block, t)
        }
        xs.apply_t(&self.final_cna, t)
            .adaptive_avg_pool2d([1, 1])
            .squeeze_dim(-1)
            .squeeze_dim(-1)
            .apply(&self.classifier)
    }
}

pub fn b0(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b0(), nclasses)
}
pub fn b1(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b1(), nclasses)
}
pub fn b2(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b2(), nclasses)
}
pub fn b3(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b3(), nclasses)
}
pub fn b4(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b4(), nclasses)
}
pub fn b5(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b5(), nclasses)
}
pub fn b6(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b6(), nclasses)
}
pub fn b7(p: &nn::Path, nclasses: i64) -> impl ModuleT + use<> {
    EfficientNet::new(p, MBConvConfig::b7(), nclasses)
}

#[allow(clippy::many_single_char_names)]
pub fn conv2d_same(vs: nn::Path, i: i64, o: i64, k: i64, c: ConvConfig) -> impl Module + use<> {
    let conv2d = nn::conv2d(vs, i, o, k, c);
    let s = c.stride;
    nn::func(move |xs| {
        let size = xs.size();
        let ih = size[2];
        let iw = size[3];
        let oh = (ih + s - 1) / s;
        let ow = (iw + s - 1) / s;
        let pad_h = i64::max((oh - 1) * s + k - ih, 0);
        let pad_w = i64::max((ow - 1) * s + k - iw, 0);
        if pad_h > 0 || pad_w > 0 {
            xs.zero_pad2d(pad_w / 2, pad_w - pad_w / 2, pad_h / 2, pad_h - pad_h / 2).apply(&conv2d)
        } else {
            xs.apply(&conv2d)
        }
    })
}

type V2Stage = (bool, i64, i64, i64, i64); // fused, expansion, stride, output, repeats

fn torchvision_conv(
    p: nn::Path<'_>,
    input: i64,
    out: i64,
    kernel: i64,
    stride: i64,
    groups: i64,
    norm: nn::BatchNormConfig,
    activate: bool,
) -> nn::SequentialT {
    let conv = nn::conv2d(
        &p / 0,
        input,
        out,
        kernel,
        nn::ConvConfig {
            stride,
            padding: kernel / 2,
            groups,
            bias: false,
            ws_init: nn::Init::Kaiming {
                dist: nn::init::NormalOrUniform::Normal,
                fan: nn::init::FanInOut::FanOut,
                non_linearity: nn::init::NonLinearity::ReLU,
            },
            ..Default::default()
        },
    );
    let seq = nn::seq_t().add(conv).add(nn::batch_norm2d(p / 1, out, norm));
    if activate {
        seq.add_fn(Tensor::silu)
    } else {
        seq
    }
}

fn torchvision_block(
    p: nn::Path<'_>,
    spec: MBConvConfig,
    fused: bool,
    norm: nn::BatchNormConfig,
    drop: f64,
) -> impl ModuleT + use<> {
    use crate::ops::{StochasticDepth, StochasticDepthMode};
    let (input, out, stride, kernel) =
        (spec.input_channels, spec.out_channels, spec.stride, spec.kernel);
    let expanded = make_divisible(input as f64 * spec.expand_ratio, 8);
    let p = p / "block";
    let mut layers = nn::seq_t();
    if fused && expanded == input {
        layers = layers.add(torchvision_conv(&p / 0, input, out, kernel, stride, 1, norm, true));
    } else if fused {
        layers = layers
            .add(torchvision_conv(&p / 0, input, expanded, kernel, stride, 1, norm, true))
            .add(torchvision_conv(&p / 1, expanded, out, 1, 1, 1, norm, false));
    } else {
        if expanded != input {
            layers = layers.add(torchvision_conv(&p / 0, input, expanded, 1, 1, 1, norm, true));
        }
        let i = layers.len();
        layers = layers
            .add(torchvision_conv(&p / i, expanded, expanded, kernel, stride, expanded, norm, true))
            .add(SqueezeExcitation::new(&p / (i + 1), expanded, (input / 4).max(1)))
            .add(torchvision_conv(&p / (i + 2), expanded, out, 1, 1, 1, norm, false));
    }
    let depth = StochasticDepth::new(drop, StochasticDepthMode::Row).unwrap();
    nn::func_t(move |x, train| {
        let y = x.apply_t(&layers, train);
        if stride == 1 && input == out {
            x + depth.forward_t(&y, train)
        } else {
            y
        }
    })
}

fn torchvision_model(
    p: &nn::Path<'_>,
    stages: &[(MBConvConfig, bool)],
    final_channels: i64,
    norm: nn::BatchNormConfig,
    dropout: f64,
    classes: i64,
) -> impl ModuleT + use<> {
    let features = p / "features";
    let mut channels = stages[0].0.input_channels;
    let mut layers =
        nn::seq_t().add(torchvision_conv(&features / 0, 3, channels, 3, 2, 1, norm, true));
    let count: usize = stages.iter().map(|(spec, _)| spec.num_layers).sum();
    let mut index = 0;
    for (stage, &(spec, fused)) in stages.iter().enumerate() {
        let mut stage_layers = nn::seq_t();
        for block in 0..spec.num_layers {
            let config = if block == 0 {
                spec
            } else {
                MBConvConfig { input_channels: spec.out_channels, stride: 1, ..spec }
            };
            stage_layers = stage_layers.add(torchvision_block(
                &features / (stage + 1) / block,
                config,
                fused,
                norm,
                0.2 * index as f64 / count as f64,
            ));
            channels = spec.out_channels;
            index += 1;
        }
        layers = layers.add(stage_layers);
    }
    let bound = 1.0 / (classes as f64).sqrt();
    layers
        .add(torchvision_conv(
            &features / (stages.len() + 1),
            channels,
            final_channels,
            1,
            1,
            1,
            norm,
            true,
        ))
        .add_fn(|x| x.adaptive_avg_pool2d([1, 1]).flat_view())
        .add_fn_t(move |x, train| x.dropout(dropout, train))
        .add(nn::linear(
            p / "classifier" / 1,
            final_channels,
            classes,
            nn::LinearConfig {
                ws_init: nn::Init::Uniform { lo: -bound, up: bound },
                bs_init: Some(nn::Init::Const(0.0)),
                bias: true,
            },
        ))
}

fn efficientnet_v2(
    p: &nn::Path<'_>,
    mut input: i64,
    stages: &[V2Stage],
    dropout: f64,
    classes: i64,
) -> impl ModuleT + use<> {
    let stages: Vec<_> = stages
        .iter()
        .map(|&(fused, expansion, stride, out, repeats)| {
            let cfg = MBConvConfig {
                expand_ratio: expansion as f64,
                kernel: 3,
                stride,
                input_channels: input,
                out_channels: out,
                num_layers: repeats as usize,
            };
            input = out;
            (cfg, fused)
        })
        .collect();
    let norm =
        nn::BatchNormConfig { eps: 1e-3, ws_init: nn::Init::Const(1.0), ..Default::default() };
    torchvision_model(p, &stages, 1280, norm, dropout, classes)
}

macro_rules! torchvision_v1 {
    ($name:ident, $cfg:ident, $dropout:literal, $small:literal) => {
        /// Constructs the torchvision variant with symmetric convolution padding.
        pub fn $name(p: &nn::Path<'_>, classes: i64) -> impl ModuleT + use<> {
            let stages: Vec<_> =
                MBConvConfig::$cfg().into_iter().map(|stage| (stage, false)).collect();
            let out = 4 * stages.last().unwrap().0.out_channels;
            let norm = nn::BatchNormConfig {
                eps: if $small { 1e-5 } else { 1e-3 },
                momentum: if $small { 0.1 } else { 0.01 },
                ws_init: nn::Init::Const(1.0),
                ..Default::default()
            };
            torchvision_model(p, &stages, out, norm, $dropout, classes)
        }
    };
}

torchvision_v1!(efficientnet_b0, b0, 0.2, true);
torchvision_v1!(efficientnet_b1, b1, 0.2, true);
torchvision_v1!(efficientnet_b2, b2, 0.3, true);
torchvision_v1!(efficientnet_b3, b3, 0.3, true);
torchvision_v1!(efficientnet_b4, b4, 0.4, true);
torchvision_v1!(efficientnet_b5, b5, 0.4, false);
torchvision_v1!(efficientnet_b6, b6, 0.5, false);
torchvision_v1!(efficientnet_b7, b7, 0.5, false);

pub fn efficientnet_v2_s(p: &nn::Path<'_>, classes: i64) -> impl ModuleT + use<> {
    efficientnet_v2(
        p,
        24,
        &[
            (true, 1, 1, 24, 2),
            (true, 4, 2, 48, 4),
            (true, 4, 2, 64, 4),
            (false, 4, 2, 128, 6),
            (false, 6, 1, 160, 9),
            (false, 6, 2, 256, 15),
        ],
        0.2,
        classes,
    )
}
pub fn efficientnet_v2_m(p: &nn::Path<'_>, classes: i64) -> impl ModuleT + use<> {
    efficientnet_v2(
        p,
        24,
        &[
            (true, 1, 1, 24, 3),
            (true, 4, 2, 48, 5),
            (true, 4, 2, 80, 5),
            (false, 4, 2, 160, 7),
            (false, 6, 1, 176, 14),
            (false, 6, 2, 304, 18),
            (false, 6, 1, 512, 5),
        ],
        0.3,
        classes,
    )
}
pub fn efficientnet_v2_l(p: &nn::Path<'_>, classes: i64) -> impl ModuleT + use<> {
    efficientnet_v2(
        p,
        32,
        &[
            (true, 1, 1, 32, 4),
            (true, 4, 2, 64, 7),
            (true, 4, 2, 96, 7),
            (false, 4, 2, 192, 10),
            (false, 6, 1, 224, 19),
            (false, 6, 2, 384, 25),
            (false, 6, 1, 640, 7),
        ],
        0.4,
        classes,
    )
}
