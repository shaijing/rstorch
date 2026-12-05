//! GoogLeNet classifier and its optional training-time auxiliary heads.

use rth::nn::ModuleT;
use rth::{Tensor, nn};

fn conv(
    p: nn::Path<'_>,
    cin: i64,
    cout: i64,
    k: i64,
    stride: i64,
    padding: i64,
) -> nn::SequentialT {
    nn::seq_t()
        .add(nn::conv2d(
            &p / "conv",
            cin,
            cout,
            k,
            nn::ConvConfig {
                stride,
                padding,
                bias: false,
                ws_init: nn::Init::Randn { mean: 0.0, stdev: 0.01 },
                ..Default::default()
            },
        ))
        .add(nn::batch_norm2d(
            &p / "bn",
            cout,
            nn::BatchNormConfig { eps: 0.001, ws_init: nn::Init::Const(1.0), ..Default::default() },
        ))
        .add_fn(Tensor::relu)
}

fn inception(p: nn::Path<'_>, cin: i64, channels: [i64; 6]) -> nn::FuncT<'static> {
    let [a, b, c, d, e, f] = channels;
    let a = conv(&p / "branch1", cin, a, 1, 1, 0);
    let b = conv(&p / "branch2" / 0, cin, b, 1, 1, 0).add(conv(&p / "branch2" / 1, b, c, 3, 1, 1));
    let c = conv(&p / "branch3" / 0, cin, d, 1, 1, 0).add(conv(&p / "branch3" / 1, d, e, 3, 1, 1));
    let d = nn::seq_t().add_fn(|x| x.max_pool2d([3, 3], [1, 1], [1, 1], [1, 1], true)).add(conv(
        &p / "branch4" / 1,
        cin,
        f,
        1,
        1,
        0,
    ));
    nn::func_t(move |x, train| {
        Tensor::cat(
            &[
                x.apply_t(&a, train),
                x.apply_t(&b, train),
                x.apply_t(&c, train),
                x.apply_t(&d, train),
            ],
            1,
        )
    })
}

fn pool(x: &Tensor, kernel: i64) -> Tensor {
    x.max_pool2d([kernel; 2], [2; 2], [0; 2], [1; 2], true)
}

fn head(p: nn::Path<'_>, cin: i64, cout: i64) -> nn::Linear {
    nn::linear(
        p,
        cin,
        cout,
        nn::LinearConfig {
            ws_init: nn::Init::Randn { mean: 0.0, stdev: 0.01 },
            ..Default::default()
        },
    )
}

fn aux(p: nn::Path<'_>, input: i64, num_classes: i64) -> nn::SequentialT {
    nn::seq_t()
        .add_fn(|x| x.adaptive_avg_pool2d([4, 4]))
        .add(conv(&p / "conv", input, 128, 1, 1, 0))
        .add_fn(Tensor::flat_view)
        .add(head(&p / "fc1", 2048, 1024))
        .add_fn(Tensor::relu)
        .add_fn_t(|x, t| x.dropout(0.7, t))
        .add(head(&p / "fc2", 1024, num_classes))
}

#[derive(Debug)]
pub struct GoogLeNet {
    transform_input: bool,
    stem: nn::SequentialT,
    blocks: Vec<nn::FuncT<'static>>,
    aux1: Option<nn::SequentialT>,
    aux2: Option<nn::SequentialT>,
    head: nn::Linear,
}

pub struct GoogLeNetOutput {
    pub logits: Tensor,
    pub aux_logits1: Option<Tensor>,
    pub aux_logits2: Option<Tensor>,
}

impl GoogLeNet {
    pub fn new(
        p: &nn::Path<'_>,
        num_classes: i64,
        aux_logits: bool,
        transform_input: bool,
    ) -> Self {
        let specs = [
            ("inception3a", 192, [64, 96, 128, 16, 32, 32]),
            ("inception3b", 256, [128, 128, 192, 32, 96, 64]),
            ("inception4a", 480, [192, 96, 208, 16, 48, 64]),
            ("inception4b", 512, [160, 112, 224, 24, 64, 64]),
            ("inception4c", 512, [128, 128, 256, 24, 64, 64]),
            ("inception4d", 512, [112, 144, 288, 32, 64, 64]),
            ("inception4e", 528, [256, 160, 320, 32, 128, 128]),
            ("inception5a", 832, [256, 160, 320, 32, 128, 128]),
            ("inception5b", 832, [384, 192, 384, 48, 128, 128]),
        ];
        let stem = conv(p / "conv1", 3, 64, 7, 2, 3)
            .add_fn(|x| pool(x, 3))
            .add(conv(p / "conv2", 64, 64, 1, 1, 0))
            .add(conv(p / "conv3", 64, 192, 3, 1, 1))
            .add_fn(|x| pool(x, 3));
        Self {
            transform_input,
            stem,
            blocks: specs
                .into_iter()
                .map(|(name, input, channels)| inception(p / name, input, channels))
                .collect(),
            aux1: aux_logits.then(|| aux(p / "aux1", 512, num_classes)),
            aux2: aux_logits.then(|| aux(p / "aux2", 528, num_classes)),
            head: head(p / "fc", 1024, num_classes),
        }
    }

    pub fn forward_with_aux(&self, x: &Tensor, train: bool) -> GoogLeNetOutput {
        let mut x = if self.transform_input {
            let channels = [(0.485_f64, 0.229_f64), (0.456, 0.224), (0.406, 0.225)]
                .into_iter()
                .enumerate()
                .map(|(i, (mean, std))| {
                    x.narrow(1, i as i64, 1) * (std / 0.5) + ((mean - 0.5) / 0.5)
                })
                .collect::<Vec<_>>();
            Tensor::cat(&channels, 1)
        } else {
            x.shallow_clone()
        };
        x = x.apply_t(&self.stem, train);
        let (mut aux_logits1, mut aux_logits2) = (None, None);
        for (index, block) in self.blocks.iter().enumerate() {
            x = x.apply_t(block, train);
            if train && index == 2 {
                aux_logits1 = self.aux1.as_ref().map(|m| x.apply_t(m, train));
            }
            if train && index == 5 {
                aux_logits2 = self.aux2.as_ref().map(|m| x.apply_t(m, train));
            }
            if index == 1 {
                x = pool(&x, 3);
            }
            if index == 6 {
                x = pool(&x, 2);
            }
        }
        let logits =
            x.adaptive_avg_pool2d([1, 1]).flat_view().dropout(0.2, train).apply(&self.head);
        GoogLeNetOutput { logits, aux_logits1, aux_logits2 }
    }
}

impl ModuleT for GoogLeNet {
    fn forward_t(&self, x: &Tensor, train: bool) -> Tensor {
        self.forward_with_aux(x, train).logits
    }
}

/// Constructs the inference graph matching the public pretrained checkpoint.
pub fn googlenet(p: &nn::Path<'_>, num_classes: i64) -> GoogLeNet {
    GoogLeNet::new(p, num_classes, false, true)
}
