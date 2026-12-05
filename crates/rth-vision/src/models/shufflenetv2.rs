//! ShuffleNetV2 image classifiers.

use rth::nn::ModuleT;
use rth::{Tensor, nn};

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
        nn::ConvConfig { stride, padding: kernel / 2, groups, bias: false, ..Default::default() },
    )
}

fn norm(p: nn::Path<'_>, channels: i64) -> nn::BatchNorm {
    nn::batch_norm2d(
        p,
        channels,
        nn::BatchNormConfig { ws_init: nn::Init::Const(1.0), ..Default::default() },
    )
}

fn block(p: nn::Path<'_>, input: i64, output: i64, stride: i64) -> impl ModuleT + use<> {
    let split = output / 2;
    let left = if stride > 1 {
        let p = &p / "branch1";
        Some(
            nn::seq_t()
                .add(conv(&p / 0, input, input, 3, stride, input))
                .add(norm(&p / 1, input))
                .add(conv(&p / 2, input, split, 1, 1, 1))
                .add(norm(&p / 3, split))
                .add_fn(Tensor::relu),
        )
    } else {
        None
    };
    let p = p / "branch2";
    let right = nn::seq_t()
        .add(conv(&p / 0, if stride > 1 { input } else { split }, split, 1, 1, 1))
        .add(norm(&p / 1, split))
        .add_fn(Tensor::relu)
        .add(conv(&p / 3, split, split, 3, stride, split))
        .add(norm(&p / 4, split))
        .add(conv(&p / 5, split, split, 1, 1, 1))
        .add(norm(&p / 6, split))
        .add_fn(Tensor::relu);
    nn::func_t(move |x, train| {
        let x = if let Some(left) = &left {
            Tensor::cat(&[x.apply_t(left, train), x.apply_t(&right, train)], 1)
        } else {
            Tensor::cat(
                &[x.narrow(1, 0, split), x.narrow(1, split, split).apply_t(&right, train)],
                1,
            )
        };
        let (n, c, h, w) = x.size4().unwrap();
        x.reshape([n, 2, c / 2, h, w]).transpose(1, 2).reshape([n, c, h, w])
    })
}

fn shufflenet(p: &nn::Path<'_>, dims: [i64; 5], num_classes: i64) -> impl ModuleT + use<> {
    let mut seq = nn::seq_t()
        .add(conv(p / "conv1" / 0, 3, dims[0], 3, 2, 1))
        .add(norm(p / "conv1" / 1, dims[0]))
        .add_fn(Tensor::relu)
        .add_fn(|x| x.max_pool2d([3, 3], [2, 2], [1, 1], [1, 1], false));
    for (stage, depth) in [4, 8, 4].into_iter().enumerate() {
        let path = p / format!("stage{}", stage + 2);
        for i in 0..depth {
            let out = dims[stage + 1];
            seq = seq.add(block(
                &path / i,
                if i == 0 { dims[stage] } else { out },
                out,
                if i == 0 { 2 } else { 1 },
            ));
        }
    }
    seq.add(conv(p / "conv5" / 0, dims[3], dims[4], 1, 1, 1))
        .add(norm(p / "conv5" / 1, dims[4]))
        .add_fn(Tensor::relu)
        .add_fn(|x| x.adaptive_avg_pool2d([1, 1]).flat_view())
        .add(nn::linear(p / "fc", dims[4], num_classes, Default::default()))
}

macro_rules! variants {
    ($name:ident, $dims:expr) => {
        pub fn $name(p: &nn::Path<'_>, num_classes: i64) -> impl ModuleT + use<> {
            shufflenet(p, $dims, num_classes)
        }
    };
}
variants!(shufflenet_v2_x0_5, [24, 48, 96, 192, 1024]);
variants!(shufflenet_v2_x1_0, [24, 116, 232, 464, 1024]);
variants!(shufflenet_v2_x1_5, [24, 176, 352, 704, 1024]);
variants!(shufflenet_v2_x2_0, [24, 244, 488, 976, 2048]);
