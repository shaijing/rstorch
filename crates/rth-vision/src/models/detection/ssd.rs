use super::{
    anchors::{decode_boxes, encode_boxes},
    transform::resize_boxes,
};
use super::{invalid, Detection, DetectionTransform};
use crate::{
    ops::{batched_nms, box_iou, clip_boxes_to_image},
    tv_tensors::Sample,
};
use rth::{nn, nn::ModuleT, Kind, Reduction, Result, Tensor};

#[derive(Clone, Debug)]
pub struct SsdConfig {
    pub num_classes: i64,
    pub score_threshold: f64,
    pub nms_threshold: f64,
    pub topk_per_class: i64,
    pub detections_per_image: i64,
}

impl SsdConfig {
    pub fn new(classes: i64) -> Self {
        Self {
            num_classes: classes,
            score_threshold: 0.01,
            nms_threshold: 0.45,
            topk_per_class: 400,
            detections_per_image: 200,
        }
    }
}

#[derive(Debug)]
pub struct SsdLosses {
    pub bbox_regression: Tensor,
    pub classification: Tensor,
}
impl SsdLosses {
    pub fn total(&self) -> Tensor {
        &self.bbox_regression + &self.classification
    }
}

#[derive(Debug, Clone, Copy)]
pub enum SsdArchitecture {
    Ssd300,
    SsdLite320,
}

#[derive(Debug)]
pub struct Ssd {
    low: nn::SequentialT,
    high: nn::SequentialT,
    extra: Vec<nn::SequentialT>,
    scale_weight: Option<Tensor>,
    cls: Vec<nn::SequentialT>,
    boxes: Vec<nn::SequentialT>,
    transform: DetectionTransform,
    pub config: SsdConfig,
    architecture: SsdArchitecture,
}

fn xavier(
    path: nn::Path,
    cin: i64,
    cout: i64,
    k: i64,
    stride: i64,
    padding: i64,
    dilation: i64,
) -> nn::Conv2D {
    nn::conv2d(
        path,
        cin,
        cout,
        k,
        nn::ConvConfig {
            stride,
            padding,
            dilation,
            ws_init: nn::Init::Xavier { dist: nn::init::NormalOrUniform::Uniform, gain: 1. },
            ..Default::default()
        },
    )
}

fn vgg(path: &nn::Path) -> (nn::SequentialT, nn::SequentialT) {
    let mut low = nn::seq_t();
    let mut input = 3;
    for (i, (channels, repeats)) in [(64, 2), (128, 2), (256, 3), (512, 3)].into_iter().enumerate()
    {
        for _ in 0..repeats {
            let slot = low.len();
            low = low
                .add(xavier(path / "features" / slot, input, channels, 3, 1, 1, 1))
                .add_fn(Tensor::relu);
            input = channels;
        }
        if i != 3 {
            low = low.add_fn(move |x| x.max_pool2d([2, 2], [2, 2], [0, 0], [1, 1], i == 2));
        }
    }
    let mut high = nn::seq_t().add_fn(|x| x.max_pool2d([2, 2], [2, 2], [0, 0], [1, 1], false));
    for _ in 0..3 {
        let slot = high.len();
        high =
            high.add(xavier(path / "extra" / 0 / slot, 512, 512, 3, 1, 1, 1)).add_fn(Tensor::relu);
    }
    let fc = path / "extra" / 0 / 7;
    high = high
        .add_fn(|x| x.max_pool2d([3, 3], [1, 1], [1, 1], [1, 1], false))
        .add(xavier(&fc / 1, 512, 1024, 3, 1, 6, 6))
        .add_fn(Tensor::relu)
        .add(xavier(&fc / 3, 1024, 1024, 1, 1, 0, 1))
        .add_fn(Tensor::relu);
    (low, high)
}

fn normal(
    path: nn::Path,
    cin: i64,
    cout: i64,
    k: i64,
    stride: i64,
    groups: i64,
    bias: bool,
) -> nn::Conv2D {
    nn::conv2d(
        path,
        cin,
        cout,
        k,
        nn::ConvConfig {
            padding: k / 2,
            stride,
            groups,
            bias,
            ws_init: nn::Init::Randn { mean: 0., stdev: 0.03 },
            ..Default::default()
        },
    )
}

fn cbr(path: &nn::Path, cin: i64, cout: i64, k: i64, stride: i64, groups: i64) -> nn::SequentialT {
    nn::seq_t()
        .add(normal(path / 0, cin, cout, k, stride, groups, false))
        .add(nn::batch_norm2d(
            path / 1,
            cout,
            nn::BatchNormConfig {
                eps: 0.001,
                momentum: 0.03,
                ws_init: nn::Init::Const(1.),
                ..Default::default()
            },
        ))
        .add_fn(Tensor::relu6)
}

impl Ssd {
    pub fn new(vs: &nn::Path, architecture: SsdArchitecture, config: SsdConfig) -> Result<Self> {
        if config.num_classes <= 1
            || config.num_classes > i64::MAX / 6
            || config.topk_per_class <= 0
            || config.detections_per_image <= 0
            || !(0.0..=1.0).contains(&config.score_threshold)
            || !(0.0..=1.0).contains(&config.nms_threshold)
        {
            return Err(invalid("invalid SSD configuration"));
        }
        let lite = matches!(architecture, SsdArchitecture::SsdLite320);
        let trunk = vs / "backbone";
        let (low, high, scale_weight, channels) = if lite {
            let (low, high) = crate::models::mobilenet::v3_ssdlite_features(&(&trunk / "features"));
            (low, high, None, [672, 480, 512, 256, 256, 128])
        } else {
            let (low, high) = vgg(&trunk);
            (
                low,
                high,
                Some(trunk.var("scale_weight", &[512], nn::Init::Const(20.))),
                [512, 1024, 512, 256, 256, 256],
            )
        };
        let mut extra = Vec::new();
        for i in 0..4 {
            let [cin, cout] = [channels[i + 1], channels[i + 2]];
            let path = &trunk / "extra" / (i + usize::from(!lite));
            let block = if lite {
                let m = cout / 2;
                nn::seq_t()
                    .add(cbr(&(&path / 0), cin, m, 1, 1, 1))
                    .add(cbr(&(&path / 1), m, m, 3, 2, m))
                    .add(cbr(&(&path / 2), m, cout, 1, 1, 1))
            } else {
                let m = if i == 0 { 256 } else { 128 };
                let stride = if i < 2 { 2 } else { 1 };
                nn::seq_t()
                    .add(xavier(&path / 0, cin, m, 1, 1, 0, 1))
                    .add_fn(Tensor::relu)
                    .add(xavier(&path / 2, m, cout, 3, stride, i64::from(i < 2), 1))
                    .add_fn(Tensor::relu)
            };
            extra.push(block);
        }
        let mut cls = Vec::new();
        let mut boxes = Vec::new();
        for (i, cin) in channels.into_iter().enumerate() {
            let n = if lite || (1..=3).contains(&i) { 6 } else { 4 };
            let make = |head, output| {
                let p = vs / "head" / head / "module_list" / i;
                if lite {
                    nn::seq_t().add(cbr(&(&p / 0), cin, cin, 3, 1, cin)).add(normal(
                        &p / 1,
                        cin,
                        n * output,
                        1,
                        1,
                        1,
                        true,
                    ))
                } else {
                    nn::seq_t().add(xavier(p, cin, n * output, 3, 1, 1, 1))
                }
            };
            cls.push(make("classification_head", config.num_classes));
            boxes.push(make("regression_head", 4));
        }
        let transform = DetectionTransform {
            fixed_size: Some([if lite { 320 } else { 300 }; 2]),
            size_divisible: 1,
            mean: if lite { [0.5; 3] } else { [0.48235, 0.45882, 0.40784] },
            std: [if lite { 0.5 } else { 1. / 255. }; 3],
            ..Default::default()
        };
        Ok(Self { low, high, extra, scale_weight, cls, boxes, transform, config, architecture })
    }

    fn forward(
        &self,
        input: &Tensor,
        train: bool,
    ) -> Result<(Vec<Tensor>, Vec<Tensor>, Vec<Tensor>)> {
        let mut x = self.low.forward_t(input, train);
        let first = if let Some(scale) = &self.scale_weight {
            let norm = x.f_linalg_vector_norm(2., [1].as_slice(), true, None)?.clamp_min(1e-12);
            &x / norm * scale.reshape([1, -1, 1, 1])
        } else {
            x.shallow_clone()
        };
        x = self.high.forward_t(&x, train);
        let mut features = vec![first, x.shallow_clone()];
        for layer in &self.extra {
            x = layer.forward_t(&x, train);
            features.push(x.shallow_clone());
        }
        let lite = matches!(self.architecture, SsdArchitecture::SsdLite320);
        let scales: [f64; 7] = if lite {
            [0.2, 0.35, 0.5, 0.65, 0.8, 0.95, 1.]
        } else {
            [0.07, 0.15, 0.33, 0.51, 0.69, 0.87, 1.05]
        };
        let steps = [8, 16, 32, 64, 100, 300];
        let mut anchors = Vec::new();
        let mut logits = Vec::new();
        let mut deltas = Vec::new();
        for (i, feature) in features.into_iter().enumerate() {
            let [n, _, h, w]: [i64; 4] = feature.size().try_into().unwrap();
            logits.push(self.cls[i].forward_t(&feature, train).permute([0, 2, 3, 1]).reshape([
                n,
                -1,
                self.config.num_classes,
            ]));
            deltas.push(
                self.boxes[i].forward_t(&feature, train).permute([0, 2, 3, 1]).reshape([n, -1, 4]),
            );
            let step_x = if lite { 320. / w as f64 } else { steps[i] as f64 };
            let step_y = if lite { 320. / h as f64 } else { steps[i] as f64 };
            let opts = (feature.kind(), feature.device());
            let ys = ((Tensor::arange(h, opts) + 0.5) * step_y)
                .view([h, 1])
                .expand([h, w], false)
                .reshape([-1]);
            let xs = ((Tensor::arange(w, opts) + 0.5) * step_x)
                .view([1, w])
                .expand([h, w], false)
                .reshape([-1]);
            let center = Tensor::stack(&[xs, ys], 1).unsqueeze(1);
            let mut pairs = vec![scales[i], scales[i]];
            let geom = (scales[i] * scales[i + 1]).sqrt();
            pairs.extend([geom, geom]);
            let ratios: &[f64] = if lite || (1..=3).contains(&i) { &[2., 3.] } else { &[2.] };
            for ratio in ratios {
                let a = scales[i] * ratio.sqrt();
                let b = scales[i] / ratio.sqrt();
                pairs.extend([a, b, b, a]);
            }
            let wh = Tensor::from_slice(&pairs)
                .to_device(feature.device())
                .to_kind(feature.kind())
                .view([1, -1, 2])
                .clamp(0., 1.)
                * if lite { 160. } else { 150. };
            anchors.push(Tensor::cat(&[&center - &wh, &center + &wh], 2).reshape([-1, 4]));
        }
        Ok((anchors, logits, deltas))
    }

    pub fn predict(&self, images: &[Tensor]) -> Result<Vec<Detection>> {
        let batch = self.transform.forward(images)?;
        let (a, c, b) = self.forward(&batch.tensors, false)?;
        let anchors = Tensor::cat(&a, 0);
        let cls = Tensor::cat(&c, 1).softmax(2, None);
        let bbox = Tensor::cat(&b, 1);
        batch
            .sizes
            .iter()
            .zip(&batch.original_sizes)
            .enumerate()
            .map(|(n, (&size, &original))| {
                let pred =
                    decode_boxes(&bbox.get(n as i64), &anchors, [10., 10., 5., 5.]).squeeze_dim(1);
                let pred = clip_boxes_to_image(&pred, size)?;
                let score = cls.get(n as i64);
                let mut boxes = Vec::new();
                let mut labels = Vec::new();
                let mut scores = Vec::new();
                for label in 1..self.config.num_classes {
                    let s = score.select(1, label);
                    let keep = s.gt(self.config.score_threshold).nonzero().squeeze_dim(1);
                    let (score, inds) = s.index_select(0, &keep).topk(
                        self.config.topk_per_class.min(keep.size()[0]),
                        0,
                        true,
                        true,
                    );
                    let indices = keep.index_select(0, &inds);
                    boxes.push(pred.index_select(0, &indices));
                    labels.push(Tensor::full(
                        [indices.size()[0]],
                        label,
                        (Kind::Int64, score.device()),
                    ));
                    scores.push(score);
                }
                let boxes = Tensor::cat(&boxes, 0);
                let labels = Tensor::cat(&labels, 0);
                let scores = Tensor::cat(&scores, 0);
                let keep = batched_nms(&boxes, &scores, &labels, self.config.nms_threshold)?;
                let keep = keep.narrow(0, 0, self.config.detections_per_image.min(keep.size()[0]));
                Ok(Detection {
                    boxes: resize_boxes(&boxes.index_select(0, &keep), size, original),
                    labels: labels.index_select(0, &keep),
                    scores: scores.index_select(0, &keep),
                    masks: None,
                    keypoints: None,
                    keypoint_scores: None,
                })
            })
            .collect()
    }

    pub fn train(&self, samples: &[Sample]) -> Result<SsdLosses> {
        let (batch, targets) = self.transform.samples(samples, self.config.num_classes)?;
        let (a, c, b) = self.forward(&batch.tensors, true)?;
        let anchors = Tensor::cat(&a, 0);
        let cls = Tensor::cat(&c, 1);
        let b = Tensor::cat(&b, 1);
        let mut classification = cls.sum(None) * 0.;
        let mut bbox_regression = b.sum(None) * 0.;
        let mut foreground = 0;
        for (i, target) in targets.iter().enumerate() {
            let mut class = Tensor::zeros([anchors.size()[0]], (Kind::Int64, anchors.device()));
            if target.boxes.size()[0] != 0 {
                let quality = box_iou(&target.boxes, &anchors)?;
                let (best, best_index) = quality.max_dim(0, false);
                let matched = best_index.masked_fill(&best.lt(0.5), -1);
                let force = quality.argmax(1, false);
                let matched = matched.index_copy(
                    0,
                    &force,
                    &Tensor::arange(force.size()[0], (Kind::Int64, force.device())),
                );
                let pos = matched.ge(0).nonzero().squeeze_dim(1);
                foreground += pos.size()[0];
                let indices = matched.index_select(0, &pos);
                class = class.index_copy(0, &pos, &target.labels.index_select(0, &indices));
                let encoded = encode_boxes(
                    &target.boxes.index_select(0, &indices),
                    &anchors.index_select(0, &pos),
                    [10., 10., 5., 5.],
                );
                bbox_regression += b.get(i as i64).index_select(0, &pos).f_smooth_l1_loss(
                    &encoded,
                    Reduction::Sum,
                    1.,
                )?;
            }
            let losses = cls.get(i as i64).f_cross_entropy_loss(
                &class,
                None::<&Tensor>,
                Reduction::None,
                -100,
                0.,
            )?;
            let positive = class.gt(0);
            let pos = positive.nonzero().squeeze_dim(1);
            let neg = class.eq(0).nonzero().squeeze_dim(1);
            let count = (3 * pos.size()[0]).min(neg.size()[0]);
            classification += losses.index_select(0, &pos).sum(None)
                + losses.index_select(0, &neg).topk(count, 0, true, true).0.sum(None);
        }
        let n = foreground.max(1) as f64;
        Ok(SsdLosses { bbox_regression: bbox_regression / n, classification: classification / n })
    }
}

pub fn ssd300_vgg16(vs: &nn::Path, classes: i64) -> Result<Ssd> {
    Ssd::new(vs, SsdArchitecture::Ssd300, SsdConfig::new(classes))
}
pub fn ssdlite320_mobilenet_v3_large(vs: &nn::Path, classes: i64) -> Result<Ssd> {
    Ssd::new(
        vs,
        SsdArchitecture::SsdLite320,
        SsdConfig {
            score_threshold: 0.001,
            nms_threshold: 0.55,
            topk_per_class: 300,
            detections_per_image: 300,
            ..SsdConfig::new(classes)
        },
    )
}
