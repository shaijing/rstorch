//! RegNet X/Y image classifiers.

use rth::nn::ModuleT;
use rth::{nn, Tensor};

fn conv(
    p: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: i64,
    stride: i64,
    groups: i64,
    activate: bool,
) -> nn::SequentialT {
    let layers = nn::seq_t()
        .add(nn::conv2d(
            &p / 0,
            input,
            output,
            kernel,
            nn::ConvConfig {
                stride,
                padding: kernel / 2,
                groups,
                bias: false,
                ws_init: nn::Init::Randn {
                    mean: 0.0,
                    stdev: (2.0 / (kernel * kernel * output) as f64).sqrt(),
                },
                ..Default::default()
            },
        ))
        .add(nn::batch_norm2d(
            &p / 1,
            output,
            nn::BatchNormConfig { ws_init: nn::Init::Const(1.0), ..Default::default() },
        ));
    if activate {
        layers.add_fn(Tensor::relu)
    } else {
        layers
    }
}

fn block(
    p: nn::Path<'_>,
    input: i64,
    output: i64,
    stride: i64,
    group_width: i64,
    se: bool,
) -> impl ModuleT + use<> {
    let proj = if stride != 1 || input != output {
        Some(conv(&p / "proj", input, output, 1, stride, 1, false))
    } else {
        None
    };
    let p = p / "f";
    let mut layers = conv(&p / "a", input, output, 1, 1, 1, true).add(conv(
        &p / "b",
        output,
        output,
        3,
        stride,
        output / group_width,
        true,
    ));
    if se {
        let reduce = (input as f64 / 4.0).round_ties_even() as i64;
        layers =
            layers.add(crate::ops::SqueezeExcitation::new(&(&p / "se"), output, reduce).unwrap());
    }
    layers = layers.add(conv(&p / "c", output, output, 1, 1, 1, false));
    nn::func_t(move |x, t| {
        let residual = match &proj {
            Some(m) => x.apply_t(m, t),
            None => x.shallow_clone(),
        };
        (x.apply_t(&layers, t) + residual).relu()
    })
}

/// Builds one of the RegNet families from stage triples (width, depth, group width).
pub fn regnet(
    p: &nn::Path<'_>,
    stages: &[(i64, i64, i64)],
    squeeze_excitation: bool,
    num_classes: i64,
) -> impl ModuleT + use<> {
    let mut layers = conv(p / "stem", 3, 32, 3, 2, 1, true);
    let mut c = 32;
    for (stage, (width, depth, group)) in stages.iter().copied().enumerate() {
        assert!(width > 0 && depth > 0 && group > 0 && width % group == 0);
        let stage_id = stage + 1;
        let path = p / "trunk_output" / format!("block{stage_id}");
        let mut stage = nn::seq_t();
        for i in 0..depth {
            stage = stage.add(block(
                &path / format!("block{stage_id}-{i}"),
                c,
                width,
                if i == 0 { 2 } else { 1 },
                group,
                squeeze_excitation,
            ));
            c = width;
        }
        layers = layers.add(stage);
    }
    layers.add_fn(|x| x.adaptive_avg_pool2d([1, 1]).flat_view()).add(nn::linear(
        p / "fc",
        c,
        num_classes,
        Default::default(),
    ))
}

macro_rules! variant {
    ($name:ident,$se:expr,$stages:expr) => {
        pub fn $name(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
            regnet(p, &$stages, $se, num_classes)
        }
    };
}
variant!(regnet_y_400mf, true, [(48, 1, 8), (104, 3, 8), (208, 6, 8), (440, 6, 8)]);
variant!(regnet_y_800mf, true, [(64, 1, 16), (144, 3, 16), (320, 8, 16), (784, 2, 16)]);
variant!(regnet_y_1_6gf, true, [(48, 2, 24), (120, 6, 24), (336, 17, 24), (888, 2, 24)]);
variant!(regnet_y_3_2gf, true, [(72, 2, 24), (216, 5, 24), (576, 13, 24), (1512, 1, 24)]);
variant!(regnet_y_8gf, true, [(224, 2, 56), (448, 4, 56), (896, 10, 56), (2016, 1, 56)]);
variant!(regnet_y_16gf, true, [(224, 2, 112), (448, 4, 112), (1232, 11, 112), (3024, 1, 112)]);
variant!(regnet_y_32gf, true, [(232, 2, 232), (696, 5, 232), (1392, 12, 232), (3712, 1, 232)]);
variant!(regnet_y_128gf, true, [(528, 2, 264), (1056, 7, 264), (2904, 17, 264), (7392, 1, 264)]);
variant!(regnet_x_400mf, false, [(32, 1, 16), (64, 2, 16), (160, 7, 16), (400, 12, 16)]);
variant!(regnet_x_800mf, false, [(64, 1, 16), (128, 3, 16), (288, 7, 16), (672, 5, 16)]);
variant!(regnet_x_1_6gf, false, [(72, 2, 24), (168, 4, 24), (408, 10, 24), (912, 2, 24)]);
variant!(regnet_x_3_2gf, false, [(96, 2, 48), (192, 6, 48), (432, 15, 48), (1008, 2, 48)]);
variant!(regnet_x_8gf, false, [(80, 2, 80), (240, 5, 120), (720, 15, 120), (1920, 1, 120)]);
variant!(regnet_x_16gf, false, [(256, 2, 128), (512, 6, 128), (896, 13, 128), (2048, 1, 128)]);
variant!(regnet_x_32gf, false, [(336, 2, 168), (672, 7, 168), (1344, 13, 168), (2520, 1, 168)]);
