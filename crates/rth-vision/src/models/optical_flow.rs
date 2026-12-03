//! RAFT optical flow estimators.

use rth::{
    nn::{self, ModuleT},
    Kind, RthError, Tensor,
};

#[derive(Clone, Copy)]
enum Norm {
    Batch,
    Instance,
    None,
}

fn conv(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: [i64; 2],
    stride: i64,
    fan_out_init: bool,
) -> nn::Conv2D {
    let bound = 1.0 / ((input * kernel.iter().product::<i64>()) as f64).sqrt();
    let default = nn::Init::Uniform { lo: -bound, up: bound };
    let ws_init = if fan_out_init {
        nn::Init::Kaiming {
            dist: nn::init::NormalOrUniform::Normal,
            fan: nn::init::FanInOut::FanOut,
            non_linearity: nn::init::NonLinearity::ReLU,
        }
    } else {
        default
    };
    nn::conv(
        path,
        input,
        output,
        kernel,
        nn::ConvConfigND {
            stride: [stride; 2],
            padding: kernel.map(|k| k / 2),
            dilation: [1; 2],
            groups: 1,
            bias: true,
            ws_init,
            bs_init: default,
            padding_mode: nn::PaddingMode::Zeros,
        },
    )
}

fn normalized_conv(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    kernel: i64,
    stride: i64,
    norm: Norm,
    relu: bool,
    fan_out_init: bool,
) -> nn::SequentialT {
    let mut result =
        nn::seq_t().add(conv(&path / "0", input, output, [kernel; 2], stride, fan_out_init));
    result = match norm {
        Norm::Batch => result.add(nn::batch_norm2d(
            &path / "1",
            output,
            nn::BatchNormConfig { ws_init: nn::Init::Const(1.0), ..Default::default() },
        )),
        Norm::Instance => result.add(nn::instance_norm2d(&path / "1", output, Default::default())),
        Norm::None => result,
    };
    if relu {
        result.add_fn(Tensor::relu)
    } else {
        result
    }
}

fn residual(
    path: nn::Path<'_>,
    input: i64,
    output: i64,
    stride: i64,
    norm: Norm,
    bottleneck: bool,
) -> impl ModuleT + use<> {
    let layer = |name, i, o, k, s| normalized_conv(&path / name, i, o, k, s, norm, true, true);
    let body = if bottleneck {
        nn::seq_t()
            .add(layer("convnormrelu1", input, output / 4, 1, 1))
            .add(layer("convnormrelu2", output / 4, output / 4, 3, stride))
            .add(layer("convnormrelu3", output / 4, output, 1, 1))
    } else {
        nn::seq_t().add(layer("convnormrelu1", input, output, 3, stride)).add(layer(
            "convnormrelu2",
            output,
            output,
            3,
            1,
        ))
    };
    let downsample = (stride != 1).then(|| {
        normalized_conv(&path / "downsample", input, output, 1, stride, norm, false, true)
    });
    nn::func_t(move |xs, train| {
        let residual =
            downsample.as_ref().map_or_else(|| xs.shallow_clone(), |l| l.forward_t(xs, train));
        (body.forward_t(xs, train) + residual).relu()
    })
}

fn encoder(path: nn::Path<'_>, dims: [i64; 5], norm: Norm, bottleneck: bool) -> nn::SequentialT {
    let mut seq = nn::seq_t().add(normalized_conv(
        &path / "convnormrelu",
        3,
        dims[0],
        7,
        2,
        norm,
        true,
        true,
    ));
    for index in 0..3 {
        let stage = &path / format!("layer{}", index + 1);
        let stride = if index == 0 { 1 } else { 2 };
        seq =
            seq.add(residual(&stage / "0", dims[index], dims[index + 1], stride, norm, bottleneck));
        seq =
            seq.add(residual(&stage / "1", dims[index + 1], dims[index + 1], 1, norm, bottleneck));
    }
    seq.add(conv(&path / "conv", dims[3], dims[4], [1; 2], 1, true))
}

#[derive(Debug)]
struct MotionEncoder {
    correlation: nn::SequentialT,
    flow: nn::SequentialT,
    fusion: nn::SequentialT,
}

impl MotionEncoder {
    fn new(path: nn::Path<'_>, corr_inputs: i64, small: bool) -> (Self, i64) {
        let (first_corr, last_corr, first_flow, last_flow, output) =
            if small { (96, 96, 64, 32, 82) } else { (256, 192, 128, 64, 128) };
        let layer =
            |name, i, o, k| normalized_conv(&path / name, i, o, k, 1, Norm::None, true, false);
        let mut correlation = nn::seq_t().add(layer("convcorr1", corr_inputs, first_corr, 1));
        if !small {
            correlation = correlation.add(layer("convcorr2", first_corr, last_corr, 3));
        }
        let flow = nn::seq_t().add(layer("convflow1", 2, first_flow, 7)).add(layer(
            "convflow2",
            first_flow,
            last_flow,
            3,
        ));
        let fusion = layer("conv", last_corr + last_flow, output - 2, 3);
        (Self { correlation, flow, fusion }, output)
    }

    fn forward_t(&self, flow: &Tensor, corr: &Tensor, train: bool) -> Tensor {
        let features = Tensor::cat(
            &[self.correlation.forward_t(corr, train), self.flow.forward_t(flow, train)],
            1,
        );
        Tensor::cat(&[self.fusion.forward_t(&features, train), flow.shallow_clone()], 1)
    }
}

#[derive(Debug)]
struct Gru {
    z: nn::Conv2D,
    r: nn::Conv2D,
    q: nn::Conv2D,
}

impl Gru {
    fn new(path: nn::Path<'_>, input: i64, hidden: i64, kernel: [i64; 2]) -> Self {
        let gate = |name| conv(&path / name, hidden + input, hidden, kernel, 1, false);
        Self { z: gate("convz"), r: gate("convr"), q: gate("convq") }
    }

    fn step(&self, hidden: &Tensor, context: &Tensor) -> Tensor {
        let joined = Tensor::cat(&[hidden, context], 1);
        let update = joined.apply(&self.z).sigmoid();
        let reset = joined.apply(&self.r).sigmoid();
        let proposal = Tensor::cat(&[&(hidden * reset), context], 1).apply(&self.q).tanh();
        (1.0 - &update) * hidden + update * proposal
    }
}

/// Recurrent estimator returning a full-resolution XY flow for every iteration.
///
/// Apply [`crate::transforms::presets::OpticalFlow`] before forwarding
/// an unsigned-byte frame pair. Image sizes must be multiples of 8 and
/// at least 128 pixels on each axis.
#[derive(Debug)]
pub struct Raft {
    feature: nn::SequentialT,
    context: nn::SequentialT,
    motion: MotionEncoder,
    gru1: Gru,
    gru2: Option<Gru>,
    head: nn::SequentialT,
    mask: Option<nn::SequentialT>,
    hidden: i64,
    radius: i64,
}

impl Raft {
    fn new(path: &nn::Path<'_>, small: bool) -> Self {
        let (feature_dims, context_dims, hidden, radius, head_width) = if small {
            ([32, 32, 64, 96, 128], [32, 32, 64, 96, 160], 96, 3i64, 128)
        } else {
            ([64, 64, 96, 128, 256], [64, 64, 96, 128, 256], 128, 4, 256)
        };
        let feature = encoder(path / "feature_encoder", feature_dims, Norm::Instance, small);
        let context = encoder(
            path / "context_encoder",
            context_dims,
            if small { Norm::None } else { Norm::Batch },
            small,
        );
        let update = path / "update_block";
        let (motion, width) =
            MotionEncoder::new(&update / "motion_encoder", 4 * (2 * radius + 1).pow(2u32), small);
        let recurrent = &update / "recurrent_block";
        let recurrent_input = width + context_dims[4] - hidden;
        let gru1 = Gru::new(
            &recurrent / "convgru1",
            recurrent_input,
            hidden,
            if small { [3, 3] } else { [1, 5] },
        );
        let gru2 =
            (!small).then(|| Gru::new(&recurrent / "convgru2", recurrent_input, hidden, [5, 1]));
        let flow = &update / "flow_head";
        let head = nn::seq_t()
            .add(conv(&flow / "conv1", hidden, head_width, [3; 2], 1, false))
            .add_fn(Tensor::relu)
            .add(conv(&flow / "conv2", head_width, 2, [3; 2], 1, false));
        let mask =
            (!small).then(|| {
                let m = path / "mask_predictor";
                normalized_conv(&m / "convrelu", hidden, 256, 3, 1, Norm::None, true, false)
                    .add(conv(&m / "conv", 256, 8 * 8 * 9, [1; 2], 1, false))
            });
        Self { feature, context, motion, gru1, gru2, head, mask, hidden, radius }
    }

    /// Returns one NCHW flow tensor for each recurrent update. Each flow
    /// uses pixel units and channels ordered as horizontal and vertical.
    pub fn forward_t(
        &self,
        first: &Tensor,
        second: &Tensor,
        updates: usize,
        train: bool,
    ) -> rth::Result<Vec<Tensor>> {
        let dims = first.size();
        let [n, 3, h, w] = dims.as_slice() else {
            return Err(RthError::Shape("RAFT expects NCHW RGB image tensors".into()));
        };
        if *n <= 0
            || first.size() != second.size()
            || first.device() != second.device()
            || first.kind() != second.kind()
        {
            return Err(RthError::Shape(
                "RAFT frame pairs must have matching nonempty shapes, devices and kinds".into(),
            ));
        }
        if *h < 128 || *w < 128 || h % 8 != 0 || w % 8 != 0 {
            return Err(RthError::Shape(
                "RAFT image height and width need at least 128 pixels and divisibility by eight"
                    .into(),
            ));
        }
        if !matches!(first.kind(), Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16) {
            return Err(RthError::Kind("RAFT requires floating-point images".into()));
        }
        if first.kind() != self.gru1.z.ws.kind() || first.device() != self.gru1.z.ws.device() {
            return Err(RthError::Kind("RAFT frames must use the model's device and dtype".into()));
        }
        let (n, h, w) = (*n, h / 8, w / 8);
        let features = self.feature.forward_t(&Tensor::cat(&[first, second], 0), train);
        let chunks = features.chunk(2, 0);
        let pyramid = correlation(&chunks[0], &chunks[1]);
        let context = self.context.forward_t(first, train);
        let mut hidden = context.narrow(1, 0, self.hidden).tanh();
        let context = context.narrow(1, self.hidden, context.size()[1] - self.hidden).relu();
        let center = xy_grid(h, w, (features.kind(), features.device()))
            .permute([2, 0, 1])
            .unsqueeze(0)
            .expand([n, 2, h, w], true);
        let mut coords = center.shallow_clone();
        let mut outputs = Vec::with_capacity(updates);
        for _ in 0..updates {
            coords = coords.detach();
            let corr = lookup(&pyramid, &coords, self.radius);
            let motion = self.motion.forward_t(&(&coords - &center), &corr, train);
            let joined = Tensor::cat(&[&context, &motion], 1);
            hidden = self.gru1.step(&hidden, &joined);
            if let Some(gru) = &self.gru2 {
                hidden = gru.step(&hidden, &joined);
            }
            coords = coords + self.head.forward_t(&hidden, train);
            let mask = self.mask.as_ref().map(|model| model.forward_t(&hidden, train) * 0.25);
            outputs.push(upsample(&(&coords - &center), mask.as_ref(), n, h, w));
        }
        Ok(outputs)
    }
}

fn xy_grid(h: i64, w: i64, options: (Kind, rth::Device)) -> Tensor {
    let xs = Tensor::arange(w, options).unsqueeze(0).expand([h, w], true);
    let ys = Tensor::arange(h, options).unsqueeze(1).expand([h, w], true);
    Tensor::stack(&[xs, ys], -1)
}

fn correlation(first: &Tensor, second: &Tensor) -> Vec<Tensor> {
    let dims = first.size();
    let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    let mut corr = first
        .view([n, c, h * w])
        .transpose(1, 2)
        .bmm(&second.view([n, c, h * w]))
        .view([n * h * w, 1, h, w])
        / (c as f64).sqrt();
    let mut pyramid = vec![corr.shallow_clone()];
    for _ in 1..4 {
        corr = corr.avg_pool2d([2; 2], [2; 2], [0; 2], false, true, None);
        pyramid.push(corr.shallow_clone());
    }
    pyramid
}

fn lookup(pyramid: &[Tensor], position: &Tensor, radius: i64) -> Tensor {
    let dims = position.size();
    let (n, h, w) = (dims[0], dims[2], dims[3]);
    let side = 2 * radius + 1;
    // torchvision's row-major meshgrid enumerates x before y.
    let delta =
        xy_grid(side, side, (position.kind(), position.device())).flip([-1]).unsqueeze(0) - radius;
    let mut centroids = position.permute([0, 2, 3, 1]).reshape([n * h * w, 1, 1, 2]);
    let mut levels = Vec::with_capacity(pyramid.len());
    for corr in pyramid {
        let positions = &centroids + &delta;
        let shape = corr.size();
        let grid_x = positions.narrow(-1, 0, 1) * 2.0 / (shape[3] - 1) - 1.0;
        let grid_y = positions.narrow(-1, 1, 1) * 2.0 / (shape[2] - 1) - 1.0;
        let grid = Tensor::cat(&[grid_x, grid_y], -1);
        levels.push(corr.grid_sampler(&grid, 0, 0, true).view([n, h, w, -1]));
        centroids = centroids / 2;
    }
    Tensor::cat(&levels, -1).permute([0, 3, 1, 2]).contiguous()
}

fn upsample(flow: &Tensor, mask: Option<&Tensor>, n: i64, h: i64, w: i64) -> Tensor {
    let Some(mask) = mask else {
        return flow.upsample_bilinear2d([h * 8, w * 8], true, None, None) * 8.0;
    };
    let mask = mask.reshape(&[n, 1, 9, 8, 8, h, w][..]).softmax(2, None);
    let local =
        (flow * 8.0).im2col([3; 2], [1; 2], [1; 2], [1; 2]).reshape(&[n, 2, 9, 1, 1, h, w][..]);
    (mask * local)
        .sum_dim_intlist([2i64].as_slice(), false, None)
        .permute([0, 1, 4, 2, 5, 3])
        .reshape([n, 2, h * 8, w * 8])
}

/// RAFT with a residual encoder and learned convex flow upsampling.
pub fn raft_large(path: &nn::Path<'_>) -> Raft {
    Raft::new(path, false)
}

/// Compact RAFT with a bottleneck encoder and bilinear flow upsampling.
pub fn raft_small(path: &nn::Path<'_>) -> Raft {
    Raft::new(path, true)
}
