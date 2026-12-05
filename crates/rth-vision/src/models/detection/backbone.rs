use crate::ops::FrozenBatchNorm2d;
use rth::{
    Result, Tensor,
    nn::{self, ModuleT},
};

fn conv(
    p: nn::Path,
    input: i64,
    output: i64,
    kernel: i64,
    stride: i64,
    dilation: i64,
    pad: i64,
) -> nn::Conv2D {
    nn::conv2d(
        p,
        input,
        output,
        kernel,
        nn::ConvConfig {
            stride,
            dilation,
            padding: pad,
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

fn norm(path: nn::Path, channels: i64, frozen: bool) -> Result<Box<dyn ModuleT>> {
    if frozen {
        Ok(Box::new(FrozenBatchNorm2d::new(&path, channels, 1e-5)?))
    } else {
        Ok(Box::new(nn::batch_norm2d(
            path,
            channels,
            nn::BatchNormConfig { ws_init: nn::Init::Const(1.0), ..Default::default() },
        )))
    }
}

#[derive(Debug)]
struct Bottleneck {
    conv1: nn::Conv2D,
    norm1: Box<dyn ModuleT>,
    conv2: nn::Conv2D,
    norm2: Box<dyn ModuleT>,
    conv3: nn::Conv2D,
    norm3: Box<dyn ModuleT>,
    downsample: nn::SequentialT,
}

impl Bottleneck {
    fn new(
        vs: &nn::Path,
        input: i64,
        planes: i64,
        stride: i64,
        dilation: i64,
        frozen: bool,
    ) -> Result<Self> {
        let output = planes * 4;
        let downsample = if stride != 1 || input != output {
            let subnet = vs / "downsample";
            let layer = norm(&subnet / "1", output, frozen)?;
            nn::seq_t()
                .add(conv(&subnet / "0", input, output, 1, stride, 1, 0))
                .add_fn_t(move |x, train| layer.forward_t(x, train))
        } else {
            nn::seq_t()
        };
        Ok(Self {
            conv1: conv(vs / "conv1", input, planes, 1, 1, 1, 0),
            norm1: norm(vs / "bn1", planes, frozen)?,
            conv2: conv(vs / "conv2", planes, planes, 3, stride, dilation, dilation),
            norm2: norm(vs / "bn2", planes, frozen)?,
            conv3: conv(vs / "conv3", planes, output, 1, 1, 1, 0),
            norm3: norm(vs / "bn3", output, frozen)?,
            downsample,
        })
    }
}

impl ModuleT for Bottleneck {
    fn forward_t(&self, x: &Tensor, train: bool) -> Tensor {
        let out = self.norm1.forward_t(&x.apply(&self.conv1), train).relu();
        let out = self.norm2.forward_t(&out.apply(&self.conv2), train).relu();
        let out = self.norm3.forward_t(&out.apply(&self.conv3), train);
        (out + self.downsample.forward_t(x, train)).relu()
    }
}

#[derive(Debug)]
pub(crate) struct ResNetTrunk {
    conv1: nn::Conv2D,
    norm1: Box<dyn ModuleT>,
    stages: [nn::SequentialT; 4],
}

impl ResNetTrunk {
    pub(crate) fn build(
        path: &nn::Path,
        counts: [i64; 4],
        dilated: [bool; 3],
        frozen: bool,
    ) -> Result<Self> {
        let conv1 = conv(path / "conv1", 3, 64, 7, 2, 1, 3);
        let norm1 = norm(path / "bn1", 64, frozen)?;
        let mut stages = std::array::from_fn(|_| nn::seq_t());
        let mut dilation = 1;
        let mut input = 64;
        for (i, ((stage, planes), count)) in
            stages.iter_mut().zip([64, 128, 256, 512]).zip(counts).enumerate()
        {
            let mut stride = if i == 0 { 1 } else { 2 };
            let previous_dilation = dilation;
            if i != 0 && dilated[i - 1] {
                dilation *= stride;
                stride = 1;
            }
            let stage_path = path / format!("layer{}", i + 1);
            let mut layers = nn::seq_t().add(Bottleneck::new(
                &(&stage_path / 0),
                input,
                planes,
                stride,
                previous_dilation,
                frozen,
            )?);
            input = 4 * planes;
            for j in 1..count {
                layers = layers.add(Bottleneck::new(
                    &(&stage_path / j),
                    input,
                    planes,
                    1,
                    dilation,
                    frozen,
                )?);
            }
            *stage = layers;
        }
        Ok(Self { conv1, norm1, stages })
    }

    pub(crate) fn features(&self, input: &Tensor, train: bool) -> [Tensor; 4] {
        let mut x = self.norm1.forward_t(&input.apply(&self.conv1), train).relu().max_pool2d(
            [3, 3],
            [2, 2],
            [1, 1],
            [1, 1],
            false,
        );
        std::array::from_fn(|index| {
            x = self.stages[index].forward_t(&x, train);
            x.shallow_clone()
        })
    }
}
