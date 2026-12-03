use rth::{
    nn::{self, Module, ModuleT},
    Tensor,
};

#[derive(Debug, Clone, Copy)]
enum Kernel {
    Full,
    Spatial,
    Separated,
}

fn norm(path: nn::Path<'_>, chans: i64) -> nn::BatchNorm {
    nn::batch_norm3d(
        path,
        chans,
        nn::BatchNormConfig { ws_init: nn::Init::Const(1.0), ..Default::default() },
    )
}

fn conv(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: [i64; 3],
    stride: [i64; 3],
    padding: [i64; 3],
) -> nn::Conv3D {
    nn::conv(
        path,
        input,
        output,
        kernel,
        nn::ConvConfigND {
            stride,
            padding,
            dilation: [1; 3],
            groups: 1,
            bias: false,
            ws_init: nn::Init::Kaiming {
                dist: nn::init::NormalOrUniform::Normal,
                fan: nn::init::FanInOut::FanOut,
                non_linearity: nn::init::NonLinearity::ReLU,
            },
            bs_init: nn::Init::Const(0.0),
            padding_mode: nn::PaddingMode::Zeros,
        },
    )
}

impl Kernel {
    fn conv(
        self,
        path: nn::Path<'_>,
        input: i64,
        output: i64,
        mid: i64,
        stride: i64,
    ) -> nn::SequentialT {
        match self {
            Self::Full => nn::seq_t().add(conv(path, input, output, [3; 3], [stride; 3], [1; 3])),
            Self::Spatial => nn::seq_t().add(conv(
                path,
                input,
                output,
                [1, 3, 3],
                [1, stride, stride],
                [0, 1, 1],
            )),
            Self::Separated => nn::seq_t()
                .add(conv(&path / "0", input, mid, [1, 3, 3], [1, stride, stride], [0, 1, 1]))
                .add(norm(&path / "1", mid))
                .add_fn(Tensor::relu)
                .add(conv(&path / "3", mid, output, [3, 1, 1], [stride, 1, 1], [1, 0, 0])),
        }
    }
}

fn basic_block(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    stride: i64,
    kernel: Kernel,
) -> impl ModuleT + use<> {
    let mid = input * output * 27 / (input * 9 + output * 3);
    let one = kernel
        .conv(&path / "conv1" / "0", input, output, mid, stride)
        .add(norm(&path / "conv1" / "1", output))
        .add_fn(Tensor::relu);
    let two = kernel
        .conv(&path / "conv2" / "0", output, output, mid, 1)
        .add(norm(&path / "conv2" / "1", output));
    let down = (input != output || stride != 1).then(|| {
        let temporal = if matches!(kernel, Kernel::Spatial) { 1 } else { stride };
        nn::seq_t()
            .add(conv(
                &path / "downsample" / "0",
                input,
                output,
                [1; 3],
                [temporal, stride, stride],
                [0; 3],
            ))
            .add(norm(&path / "downsample" / "1", output))
    });
    nn::func_t(move |xs, train| {
        let residual =
            down.as_ref().map_or_else(|| xs.shallow_clone(), |down| down.forward_t(xs, train));
        (xs.apply_t(&one, train).apply_t(&two, train) + residual).relu()
    })
}

/// Residual video classifier with a 3D, mixed or factorized convolution stem.
#[derive(Debug)]
pub struct VideoResNet {
    stem: nn::SequentialT,
    layers: [nn::SequentialT; 4],
    fc: nn::Linear,
}

impl VideoResNet {
    fn new(path: &nn::Path<'_>, classes: i64, kernels: [Kernel; 4]) -> Self {
        let stem = path / "stem";
        let stem = if matches!(kernels[0], Kernel::Separated) {
            nn::seq_t()
                .add(conv(&stem / "0", 3, 45, [1, 7, 7], [1, 2, 2], [0, 3, 3]))
                .add(norm(&stem / "1", 45))
                .add_fn(Tensor::relu)
                .add(conv(&stem / "3", 45, 64, [3, 1, 1], [1; 3], [1, 0, 0]))
                .add(norm(&stem / "4", 64))
                .add_fn(Tensor::relu)
        } else {
            nn::seq_t()
                .add(conv(&stem / "0", 3, 64, [3, 7, 7], [1, 2, 2], [1, 3, 3]))
                .add(norm(&stem / "1", 64))
                .add_fn(Tensor::relu)
        };
        let layers = std::array::from_fn(|index| {
            let stage = path / format!("layer{}", index + 1);
            let output = 64 * (1 << index);
            let (input, stride) = if index == 0 { (64, 1) } else { (output / 2, 2) };
            nn::seq_t()
                .add(basic_block(&stage / "0", input, output, stride, kernels[index]))
                .add(basic_block(&stage / "1", output, output, 1, kernels[index]))
        });
        Self {
            stem,
            layers,
            fc: nn::linear(
                path / "fc",
                512,
                classes,
                nn::LinearConfig {
                    ws_init: nn::Init::Randn { mean: 0.0, stdev: 0.01 },
                    bs_init: Some(nn::Init::Const(0.0)),
                    bias: true,
                },
            ),
        }
    }

    /// Returns the four unpooled residual stages, ordered from shallow to deep.
    pub fn features_t(&self, xs: &Tensor, train: bool) -> [Tensor; 4] {
        let mut x = self.stem.forward_t(xs, train);
        std::array::from_fn(|index| {
            x = self.layers[index].forward_t(&x, train);
            x.shallow_clone()
        })
    }
}

impl ModuleT for VideoResNet {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        let mut x = self.stem.forward_t(xs, train);
        for layer in &self.layers {
            x = layer.forward_t(&x, train);
        }
        self.fc.forward(&x.adaptive_avg_pool3d([1; 3]).flatten(1, -1))
    }
}

pub fn r3d_18(path: &nn::Path<'_>, classes: i64) -> VideoResNet {
    VideoResNet::new(path, classes, [Kernel::Full; 4])
}
pub fn mc3_18(path: &nn::Path<'_>, classes: i64) -> VideoResNet {
    VideoResNet::new(
        path,
        classes,
        [Kernel::Full, Kernel::Spatial, Kernel::Spatial, Kernel::Spatial],
    )
}
pub fn r2plus1d_18(path: &nn::Path<'_>, classes: i64) -> VideoResNet {
    VideoResNet::new(path, classes, [Kernel::Separated; 4])
}
