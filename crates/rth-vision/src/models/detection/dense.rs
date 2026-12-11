use super::{AnchorGenerator, Detection, DetectionTransform, invalid};
use super::{
    anchors::{decode_boxes, encode_boxes, match_boxes},
    backbone::ResNetTrunk,
    transform::resize_boxes,
};
use crate::{
    ops::{
        FeaturePyramidNetwork, LastLevelP6P7, batched_nms, clip_boxes_to_image,
        generalized_box_iou_loss, sigmoid_focal_loss,
    },
    tv_tensors::Sample,
};
use rth::{Kind, Reduction, Result, Tensor, nn, nn::ModuleT};

#[derive(Clone, Debug)]
pub struct DenseConfig {
    pub num_classes: i64,
    pub transform: DetectionTransform,
    pub detections_per_image: i64,
    pub score_threshold: f64,
    pub nms_threshold: f64,
    pub topk_per_level: i64,
    pub frozen_batch_norm: bool,
}

impl DenseConfig {
    pub fn retinanet(classes: i64) -> Self {
        Self {
            num_classes: classes,
            transform: DetectionTransform::default(),
            detections_per_image: 300,
            score_threshold: 0.05,
            nms_threshold: 0.5,
            topk_per_level: 1000,
            frozen_batch_norm: false,
        }
    }

    pub fn fcos(classes: i64) -> Self {
        Self {
            detections_per_image: 100,
            score_threshold: 0.2,
            nms_threshold: 0.6,
            ..Self::retinanet(classes)
        }
    }
}

#[derive(Debug)]
pub struct DenseLosses {
    pub classification: Tensor,
    pub bbox_regression: Tensor,
    pub bbox_ctrness: Option<Tensor>,
}

impl DenseLosses {
    pub fn total(&self) -> Tensor {
        let mut total = &self.classification + &self.bbox_regression;
        if let Some(loss) = &self.bbox_ctrness {
            total += loss;
        }
        total
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DenseArchitecture {
    RetinaNet,
    RetinaNetV2,
    Fcos,
}

#[derive(Debug)]
pub struct DenseDetector {
    trunk: ResNetTrunk,
    pyramid: FeaturePyramidNetwork,
    cls: nn::SequentialT,
    reg: nn::SequentialT,
    logits: nn::Conv2D,
    boxes: nn::Conv2D,
    centerness: Option<nn::Conv2D>,
    anchors: AnchorGenerator,
    pub config: DenseConfig,
    architecture: DenseArchitecture,
}

fn dense_conv(path: nn::Path, channels: i64, bias: f64) -> nn::Conv2D {
    nn::conv2d(
        path,
        256,
        channels,
        3,
        nn::ConvConfig {
            padding: 1,
            ws_init: nn::Init::Randn { mean: 0., stdev: 0.01 },
            bs_init: nn::Init::Const(bias),
            ..Default::default()
        },
    )
}

fn tower(path: &nn::Path, fcos: bool, v2: bool) -> nn::SequentialT {
    let mut seq = nn::seq_t();
    for i in 0..4 {
        if fcos {
            seq = seq
                .add(dense_conv(path / (i * 3), 256, 0.))
                .add(nn::group_norm(path / (i * 3 + 1), 32, 256, Default::default()))
                .add_fn(Tensor::relu);
        } else if v2 {
            let block = path / i;
            seq = seq
                .add(nn::conv2d(
                    &block / 0,
                    256,
                    256,
                    3,
                    nn::ConvConfig {
                        padding: 1,
                        bias: false,
                        ws_init: nn::Init::Randn { mean: 0., stdev: 0.01 },
                        ..Default::default()
                    },
                ))
                .add(nn::group_norm(&block / 1, 32, 256, Default::default()))
                .add_fn(Tensor::relu);
        } else {
            seq = seq.add(dense_conv(path / i / 0, 256, 0.)).add_fn(Tensor::relu);
        }
    }
    seq
}

struct Level {
    anchors: Tensor,
    logits: Tensor,
    boxes: Tensor,
    centerness: Option<Tensor>,
}

impl DenseDetector {
    pub fn new(
        vs: &nn::Path,
        architecture: DenseArchitecture,
        config: DenseConfig,
    ) -> Result<Self> {
        if config.num_classes < 2
            || config.num_classes > i64::MAX / 9
            || config.detections_per_image <= 0
            || config.topk_per_level <= 0
            || !(0.0..=1.).contains(&config.nms_threshold)
            || !(0.0..=1.).contains(&config.score_threshold)
        {
            return Err(invalid("invalid dense detector configuration"));
        }
        let fcos = architecture == DenseArchitecture::Fcos;
        let v2 = architecture == DenseArchitecture::RetinaNetV2;
        let trunk = ResNetTrunk::build(
            &(vs / "backbone" / "body"),
            [3, 4, 6, 3],
            [false; 3],
            config.frozen_batch_norm,
        )?;
        let fpn_path = vs / "backbone" / "fpn";
        let pyramid = FeaturePyramidNetwork::new(&fpn_path, &[512, 1024, 2048], 256)?
            .with_extra_block(LastLevelP6P7::new(
                &(&fpn_path / "extra_blocks"),
                if v2 { 2048 } else { 256 },
                256,
            )?);
        let cls = vs / "head" / "classification_head";
        let reg = vs / "head" / "regression_head";
        let a = if fcos { 1 } else { 9 };
        let anchors = if fcos {
            AnchorGenerator::new(
                [8., 16., 32., 64., 128.].into_iter().map(|s| vec![s]).collect(),
                vec![vec![1.]; 5],
            )?
        } else {
            AnchorGenerator::new(
                [32., 64., 128., 256., 512.]
                    .into_iter()
                    .map(|s: f64| {
                        [1., 2f64.powf(1. / 3.), 2f64.powf(2. / 3.)]
                            .into_iter()
                            .map(|f| (s * f).floor())
                            .collect()
                    })
                    .collect(),
                vec![vec![0.5, 1., 2.]; 5],
            )?
        };
        Ok(Self {
            trunk,
            pyramid,
            cls: tower(&(&cls / "conv"), fcos, v2),
            reg: tower(&(&reg / "conv"), fcos, v2),
            logits: dense_conv(&cls / "cls_logits", a * config.num_classes, -(99f64).ln()),
            boxes: dense_conv(&reg / "bbox_reg", a * 4, 0.),
            centerness: fcos.then(|| dense_conv(&reg / "bbox_ctrness", 1, 0.)),
            anchors,
            config,
            architecture,
        })
    }

    fn features(&self, input: &Tensor, train: bool) -> Result<Vec<Level>> {
        let [_, b, c, d] = self.trunk.features(input, train);
        let features = self.pyramid.forward_t(&[("0", b), ("1", c), ("2", d)], train)?;
        let size = input.size();
        let refs: Vec<_> = features.iter().map(|(_, x)| x).collect();
        let anchors = self.anchors.grid_anchors([size[2], size[3]], &refs)?;
        Ok(features
            .into_iter()
            .zip(anchors)
            .map(|((_, x), anchors)| {
                let cls = self.cls.forward_t(&x, train);
                let reg = self.reg.forward_t(&x, train);
                let logits = cls.apply(&self.logits).permute([0, 2, 3, 1]).reshape([
                    size[0],
                    -1,
                    self.config.num_classes,
                ]);
                let boxes = reg.apply(&self.boxes).permute([0, 2, 3, 1]).reshape([size[0], -1, 4]);
                let centerness =
                    self.centerness.as_ref().map(|c| reg.apply(c).reshape([size[0], -1, 1]));
                let boxes = if centerness.is_some() { boxes.relu() } else { boxes };
                Level { logits, boxes, centerness, anchors }
            })
            .collect())
    }

    pub fn predict(&self, images: &[Tensor]) -> Result<Vec<Detection>> {
        let batch = self.config.transform.forward(images)?;
        let levels = self.features(&batch.tensors, false)?;
        batch
            .sizes
            .iter()
            .zip(&batch.original_sizes)
            .enumerate()
            .map(|(n, (&size, &orig))| {
                let mut boxes = Vec::new();
                let mut labels = Vec::new();
                let mut scores = Vec::new();
                for level in &levels {
                    let mut score = level.logits.get(n as i64).sigmoid();
                    if let Some(centerness) = &level.centerness {
                        score = (score * centerness.get(n as i64).sigmoid()).sqrt();
                    }
                    let scores_flat = score.reshape([-1]);
                    let keep = scores_flat.gt(self.config.score_threshold).nonzero().squeeze_dim(1);
                    let (top, inds) = scores_flat.index_select(0, &keep).topk(
                        self.config.topk_per_level.min(keep.size()[0]),
                        0,
                        true,
                        true,
                    );
                    let inds = keep.index_select(0, &inds);
                    let sites = inds.floor_divide_scalar(self.config.num_classes);
                    let anchors = level.anchors.index_select(0, &sites);
                    let regression = level.boxes.get(n as i64).index_select(0, &sites);
                    let pred = if self.centerness.is_some() {
                        linear_decode(&regression, &anchors)
                    } else {
                        decode_boxes(&regression, &anchors, [1.; 4]).squeeze_dim(1)
                    };
                    boxes.push(clip_boxes_to_image(&pred, size)?);
                    labels.push(inds.remainder(self.config.num_classes));
                    scores.push(top);
                }
                let boxes = Tensor::cat(&boxes, 0);
                let labels = Tensor::cat(&labels, 0);
                let scores = Tensor::cat(&scores, 0);
                let keep = batched_nms(&boxes, &scores, &labels, self.config.nms_threshold)?;
                let keep = keep.narrow(0, 0, self.config.detections_per_image.min(keep.size()[0]));
                Ok(Detection {
                    boxes: resize_boxes(&boxes.index_select(0, &keep), size, orig),
                    labels: labels.index_select(0, &keep),
                    scores: scores.index_select(0, &keep),
                    masks: None,
                    keypoints: None,
                    keypoint_scores: None,
                })
            })
            .collect()
    }

    pub fn train(&self, samples: &[Sample]) -> Result<DenseLosses> {
        let (batch, targets) =
            self.config.transform.samples_with_first_class(samples, self.config.num_classes, 0)?;
        let levels = self.features(&batch.tensors, true)?;
        let cls = Tensor::cat(&levels.iter().map(|level| &level.logits).collect::<Vec<_>>(), 1);
        let reg = Tensor::cat(&levels.iter().map(|level| &level.boxes).collect::<Vec<_>>(), 1);
        let ctr = if self.centerness.is_some() {
            let scores = levels
                .iter()
                .map(|level| {
                    level
                        .centerness
                        .as_ref()
                        .ok_or_else(|| invalid("missing FCOS centerness scores"))
                })
                .collect::<Result<Vec<_>>>()?;
            Some(Tensor::f_cat(&scores, 1)?)
        } else {
            None
        };
        let anchors =
            Tensor::cat(&levels.iter().map(|level| &level.anchors).collect::<Vec<_>>(), 0);
        let mut classification = cls.sum(None) * 0.;
        let mut regression = reg.sum(None) * 0.;
        let mut center = ctr.as_ref().map(|ctr| ctr.sum(None) * 0.);
        let mut foreground = 0;
        for (i, target) in targets.iter().enumerate() {
            let (matched, samples) = match self.architecture {
                DenseArchitecture::RetinaNet | DenseArchitecture::RetinaNetV2 => {
                    match_boxes(&anchors, &target.boxes, 0.4, 0.5, true)?
                }
                DenseArchitecture::Fcos => {
                    let [first, ..] = levels.as_slice() else {
                        return Err(invalid("FCOS requires at least one feature level"));
                    };
                    let last = levels.last().unwrap_or(first);
                    match_fcos(
                        &anchors,
                        &target.boxes,
                        first.anchors.size()[0],
                        last.anchors.size()[0],
                    )
                }
            };
            let pos = samples.eq(1).nonzero().squeeze_dim(1);
            let valid = samples.ge(0).nonzero().squeeze_dim(1);
            let logit = cls.get(i as i64);
            let delta = reg.get(i as i64).index_select(0, &pos);
            let normalization = if center.is_some() { 1. } else { pos.size()[0].max(1) as f64 };
            foreground += pos.size()[0];
            let zeros = Tensor::zeros_like(&logit);
            let positive_labels = target
                .labels
                .index_select(0, &matched.index_select(0, &pos))
                .one_hot(self.config.num_classes)
                .to_kind(logit.kind());
            let expected = zeros.index_copy(0, &pos, &positive_labels);
            classification += sigmoid_focal_loss(
                &logit.index_select(0, &valid),
                &expected.index_select(0, &valid),
                0.25,
                2.,
                Reduction::Sum,
            )? / normalization;
            if pos.size()[0] == 0 {
                continue;
            }
            let truth = target.boxes.index_select(0, &matched.index_select(0, &pos));
            let anchors = anchors.index_select(0, &pos);
            if let (Some(center), Some(ctr)) = (&mut center, &ctr) {
                let decoded = linear_decode(&delta, &anchors);
                regression += generalized_box_iou_loss(
                    &decoded.to_kind(Kind::Float),
                    &truth.to_kind(Kind::Float),
                    Reduction::Sum,
                    1e-7,
                )?;
                let sides = linear_encode(&truth, &anchors);
                let lr = sides
                    .index_select(1, &Tensor::from_slice(&[0i64, 2]).to_device(sides.device()));
                let tb = sides
                    .index_select(1, &Tensor::from_slice(&[1i64, 3]).to_device(sides.device()));
                let expected = (lr.min_dim(1, false).0 / lr.max_dim(1, false).0
                    * (tb.min_dim(1, false).0 / tb.max_dim(1, false).0))
                    .sqrt();
                *center += ctr
                    .get(i as i64)
                    .index_select(0, &pos)
                    .squeeze_dim(1)
                    .f_binary_cross_entropy_with_logits(
                        &expected,
                        None::<&Tensor>,
                        None,
                        Reduction::Sum,
                    )?;
            } else if self.architecture == DenseArchitecture::RetinaNetV2 {
                let decoded = decode_boxes(&delta, &anchors, [1.; 4]).squeeze_dim(1);
                regression += generalized_box_iou_loss(&decoded, &truth, Reduction::Sum, 1e-7)?
                    / normalization;
            } else {
                let expected = encode_boxes(&truth, &anchors, [1.; 4]);
                regression += (delta - expected).abs().sum(None) / normalization;
            }
        }
        let denom = if center.is_some() { foreground.max(1) } else { targets.len() as i64 } as f64;
        Ok(DenseLosses {
            classification: classification / denom,
            bbox_regression: regression / denom,
            bbox_ctrness: center.map(|x| x / denom),
        })
    }
}

fn center_extent(anchors: &Tensor) -> (Tensor, Tensor) {
    let start = anchors.narrow(1, 0, 2);
    let end = anchors.narrow(1, 2, 2);
    ((&start + &end) * 0.5, end - start)
}

fn linear_decode(pred: &Tensor, anchors: &Tensor) -> Tensor {
    let (center, extent) = center_extent(anchors);
    Tensor::cat(
        &[&center - pred.narrow(1, 0, 2) * &extent, &center + pred.narrow(1, 2, 2) * extent],
        1,
    )
}

fn linear_encode(truth: &Tensor, anchors: &Tensor) -> Tensor {
    let (center, extent) = center_extent(anchors);
    Tensor::cat(
        &[(&center - truth.narrow(1, 0, 2)) / &extent, (truth.narrow(1, 2, 2) - center) / extent],
        1,
    )
}

fn match_fcos(anchors: &Tensor, truth: &Tensor, first: i64, last: i64) -> (Tensor, Tensor) {
    let options = (Kind::Int64, anchors.device());
    let total = anchors.size()[0];
    if truth.size()[0] == 0 {
        return (Tensor::zeros([total], options), Tensor::zeros([total], options));
    }
    let (center, size) = center_extent(anchors);
    let (truth_center, truth_size) = center_extent(truth);
    let scale = size.select(1, 0).unsqueeze(1);
    let center = center.unsqueeze(1);
    let eligible =
        (&center - truth_center.unsqueeze(0)).abs().max_dim(2, false).0.lt_tensor(&(&scale * 1.5));
    let distances = Tensor::cat(
        &[
            &center - truth.narrow(1, 0, 2).unsqueeze(0),
            truth.narrow(1, 2, 2).unsqueeze(0) - &center,
        ],
        2,
    );
    let max = distances.max_dim(2, false).0;
    let below = &scale * 4.;
    let above = &scale * 8.;
    let _ = below.narrow(0, 0, first).fill_(0.);
    let _ = above.narrow(0, total - last, last).fill_(f64::INFINITY);
    let valid = eligible
        .logical_and(&distances.min_dim(2, false).0.gt(0.))
        .logical_and(&max.gt_tensor(&below))
        .logical_and(&max.lt_tensor(&above));
    let area = truth_size.prod_dim_int(1, false, None).unsqueeze(0).expand([total, -1], false);
    let (area, idx) = area.masked_fill(&valid.logical_not(), f64::INFINITY).min_dim(1, false);
    (idx, area.isfinite().to_kind(Kind::Int64))
}

pub fn retinanet_resnet50_fpn(vs: &nn::Path, classes: i64) -> Result<DenseDetector> {
    DenseDetector::new(vs, DenseArchitecture::RetinaNet, DenseConfig::retinanet(classes))
}
pub fn fcos_resnet50_fpn(vs: &nn::Path, classes: i64) -> Result<DenseDetector> {
    DenseDetector::new(vs, DenseArchitecture::Fcos, DenseConfig::fcos(classes))
}

pub fn retinanet_resnet50_fpn_v2(vs: &nn::Path, classes: i64) -> Result<DenseDetector> {
    DenseDetector::new(vs, DenseArchitecture::RetinaNetV2, DenseConfig::retinanet(classes))
}
