//! MNASNet image classifiers.

use rth::nn::ModuleT;
use rth::{nn, Tensor};

fn conv(
    p: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: i64,
    stride: i64,
    groups: i64,
) -> nn::Conv2D {
    nn::conv2d(
        p,
        input,
        output,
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
    )
}

fn norm(p: nn::Path<'_>, channels: i64) -> nn::BatchNorm {
    nn::batch_norm2d(
        p,
        channels,
        nn::BatchNormConfig {
            momentum: 1.0 - 0.9997,
            ws_init: nn::Init::Const(1.0),
            ..Default::default()
        },
    )
}

fn block(
    p: nn::Path<'_>,
    input: i64,
    out: i64,
    kernel: i64,
    stride: i64,
    factor: i64,
) -> impl ModuleT + use<> {
    let p = p / "layers";
    let dim = input * factor;
    let seq = nn::seq_t()
        .add(conv(&p / 0, input, dim, 1, 1, 1))
        .add(norm(&p / 1, dim))
        .add_fn(Tensor::relu)
        .add(conv(&p / 3, dim, dim, kernel, stride, dim))
        .add(norm(&p / 4, dim))
        .add_fn(Tensor::relu)
        .add(conv(&p / 6, dim, out, 1, 1, 1))
        .add(norm(&p / 7, out));
    nn::func_t(move |x, train| {
        let y = x.apply_t(&seq, train);
        if input == out && stride == 1 {
            x + y
        } else {
            y
        }
    })
}

/// The legacy stem option loads version-1 checkpoint widths for scaled models.
pub fn mnasnet(
    p: &nn::Path<'_>,
    alpha: f64,
    num_classes: i64,
    legacy_stem: bool,
) -> impl ModuleT + use<> {
    assert!(alpha.is_finite() && alpha > 0.0);
    let mut widths = [32, 16, 24, 40, 80, 96, 192, 320].map(|c| {
        let w = c as f64 * alpha;
        let rounded = ((w + 4.0) as i64 / 8 * 8).max(8);
        if (rounded as f64) < 0.9 * w {
            rounded + 8
        } else {
            rounded
        }
    });
    if legacy_stem {
        widths[..2].copy_from_slice(&[32, 16]);
    }
    let l = p / "layers";
    let mut sequence = nn::seq_t()
        .add(conv(&l / 0, 3, widths[0], 3, 2, 1))
        .add(norm(&l / 1, widths[0]))
        .add_fn(Tensor::relu)
        .add(conv(&l / 3, widths[0], widths[0], 3, 1, widths[0]))
        .add(norm(&l / 4, widths[0]))
        .add_fn(Tensor::relu)
        .add(conv(&l / 6, widths[0], widths[1], 1, 1, 1))
        .add(norm(&l / 7, widths[1]));
    for (stage, (k, stride, factor, depth)) in
        [(3, 2, 3, 3), (5, 2, 3, 3), (5, 2, 6, 3), (3, 1, 6, 2), (5, 2, 6, 4), (3, 1, 6, 1)]
            .into_iter()
            .enumerate()
    {
        let mut stack = nn::seq_t();
        for i in 0..depth {
            let output = widths[stage + 2];
            let input = if i == 0 { widths[stage + 1] } else { output };
            stack = stack.add(block(
                &l / (stage + 8) / i,
                input,
                output,
                k,
                if i == 0 { stride } else { 1 },
                factor,
            ));
        }
        sequence = sequence.add(stack);
    }
    sequence
        .add(conv(&l / 14, widths[7], 1280, 1, 1, 1))
        .add(norm(&l / 15, 1280))
        .add_fn(|x| x.relu().mean_dim([2i64, 3].as_slice(), false, None))
        .add_fn_t(|x, t| x.dropout(0.2, t))
        .add(nn::linear(p / "classifier" / 1, 1280, num_classes, Default::default()))
}

macro_rules! variant {
    ($name:ident,$width:expr) => {
        pub fn $name(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
            mnasnet(p, $width, num_classes, false)
        }
    };
}
variant!(mnasnet0_5, 0.5);
variant!(mnasnet0_75, 0.75);
variant!(mnasnet1_0, 1.0);
variant!(mnasnet1_3, 1.3);
