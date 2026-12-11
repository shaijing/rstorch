use super::{AnchorGenerator, DetectionTransform, RpnConfig, invalid};
use super::{
    anchors::{decode_boxes, encode_boxes, match_boxes, sample_binary},
    backbone::ResNetTrunk,
    rpn::RegionProposalNetwork,
    transform::{Target, resize_boxes},
};
use crate::{
    ops::{
        FeaturePyramidNetwork, LastLevelMaxPool, MultiScaleRoIAlign, batched_nms,
        clip_boxes_to_image, remove_small_boxes,
    },
    tv_tensors::Sample,
};
use rth::{Kind, Reduction, Result, Tensor, nn};

#[derive(Clone, Debug)]
pub struct FasterRcnnConfig {
    pub num_classes: i64,
    pub transform: DetectionTransform,
    pub rpn: RpnConfig,
    pub detections_per_image: i64,
    pub score_threshold: f64,
    pub nms_threshold: f64,
    pub frozen_batch_norm: bool,
}

impl FasterRcnnConfig {
    pub fn new(num_classes: i64) -> Self {
        Self {
            num_classes,
            transform: DetectionTransform::default(),
            rpn: RpnConfig::default(),
            detections_per_image: 100,
            score_threshold: 0.05,
            nms_threshold: 0.5,
            frozen_batch_norm: false,
        }
    }
}

#[derive(Debug)]
pub struct Detection {
    pub boxes: Tensor,
    pub labels: Tensor,
    pub scores: Tensor,
    /// Full-resolution instance probabilities for Mask R-CNN.
    pub masks: Option<Tensor>,
    /// Pixel coordinates and visibility for Keypoint R-CNN.
    pub keypoints: Option<Tensor>,
    pub keypoint_scores: Option<Tensor>,
}

#[derive(Debug)]
pub struct DetectionLosses {
    pub loss_classifier: Tensor,
    pub loss_box_reg: Tensor,
    pub loss_objectness: Tensor,
    pub loss_rpn_box_reg: Tensor,
    pub loss_mask: Option<Tensor>,
    pub loss_keypoint: Option<Tensor>,
}

impl DetectionLosses {
    pub fn total(&self) -> Tensor {
        let mut total = &self.loss_classifier
            + &self.loss_box_reg
            + &self.loss_objectness
            + &self.loss_rpn_box_reg;
        if let Some(value) = &self.loss_mask {
            total += value;
        }
        if let Some(value) = &self.loss_keypoint {
            total += value;
        }
        total
    }
}

#[derive(Debug)]
enum Backbone {
    ResNet(Box<ResNetTrunk>),
    MobileNet(nn::SequentialT),
}

#[derive(Clone, Copy)]
enum Architecture {
    ResNet,
    ResNetV2,
    MobileNet,
}

#[derive(Debug)]
pub struct FasterRcnn {
    backbone: Backbone,
    pyramid: FeaturePyramidNetwork,
    proposal_network: RegionProposalNetwork,
    pooler: MultiScaleRoIAlign,
    box_head: nn::SequentialT,
    cls_score: nn::Linear,
    bbox_pred: nn::Linear,
    pub config: FasterRcnnConfig,
    pub(crate) auxiliary: Option<super::auxiliary::Auxiliary>,
}

impl FasterRcnn {
    pub fn new(vs: &nn::Path, config: FasterRcnnConfig) -> Result<Self> {
        Self::build(vs, config, Architecture::ResNet)
    }

    pub(crate) fn new_v2(vs: &nn::Path, config: FasterRcnnConfig) -> Result<Self> {
        Self::build(vs, config, Architecture::ResNetV2)
    }

    fn build(vs: &nn::Path, config: FasterRcnnConfig, architecture: Architecture) -> Result<Self> {
        if config.num_classes < 2
            || config.num_classes > i64::MAX / 4
            || config.detections_per_image <= 0
            || !(0.0..=1.).contains(&config.nms_threshold)
            || !(0.0..=1.).contains(&config.score_threshold)
        {
            return Err(invalid("invalid Faster R-CNN config"));
        }
        let body = vs / "backbone" / "body";
        let mobile = matches!(architecture, Architecture::MobileNet);
        let v2 = matches!(architecture, Architecture::ResNetV2);
        let backbone = if mobile {
            Backbone::MobileNet(crate::models::mobilenet::v3_large_features(&body, false))
        } else {
            Backbone::ResNet(Box::new(ResNetTrunk::build(
                &body,
                [3, 4, 6, 3],
                [false; 3],
                config.frozen_batch_norm,
            )?))
        };
        let channels: &[i64] = if mobile { &[160, 960] } else { &[256, 512, 1024, 2048] };
        let fpn_path = vs / "backbone" / "fpn";
        let pyramid = if v2 {
            FeaturePyramidNetwork::new_with_norm(&fpn_path, channels, 256, |p, c| {
                nn::batch_norm2d(
                    p,
                    c,
                    nn::BatchNormConfig { ws_init: nn::Init::Const(1.), ..Default::default() },
                )
            })?
        } else {
            FeaturePyramidNetwork::new(&fpn_path, channels, 256)?
        }
        .with_extra_block(LastLevelMaxPool);
        let scales = [32., 64., 128., 256., 512.];
        let sizes = if mobile {
            vec![scales.to_vec(); 3]
        } else {
            scales.into_iter().map(|s| vec![s]).collect()
        };
        let anchors =
            AnchorGenerator::new(sizes, vec![vec![0.5, 1., 2.]; if mobile { 3 } else { 5 }])?;
        let proposal_network = RegionProposalNetwork::new(
            &(vs / "rpn"),
            256,
            anchors,
            config.rpn.clone(),
            if v2 { 2 } else { 1 },
        )?;
        let heads = vs / "roi_heads";
        let path = &heads / "box_head";
        let mut box_head = nn::seq_t();
        if v2 {
            for i in 0..4 {
                let block = &path / i;
                box_head = box_head.add(
                    nn::seq_t()
                        .add(nn::conv2d(
                            &block / 0,
                            256,
                            256,
                            3,
                            nn::ConvConfig { padding: 1, bias: false, ..Default::default() },
                        ))
                        .add(nn::batch_norm2d(
                            &block / 1,
                            256,
                            nn::BatchNormConfig {
                                ws_init: nn::Init::Const(1.),
                                ..Default::default()
                            },
                        ))
                        .add_fn(Tensor::relu),
                );
            }
            box_head = box_head
                .add_fn(|x| x.flatten(1, -1))
                .add(nn::linear(&path / 5, 256 * 7 * 7, 1024, Default::default()))
                .add_fn(Tensor::relu);
        } else {
            box_head = box_head
                .add_fn(|x| x.flatten(1, -1))
                .add(nn::linear(&path / "fc6", 256 * 7 * 7, 1024, Default::default()))
                .add_fn(Tensor::relu)
                .add(nn::linear(&path / "fc7", 1024, 1024, Default::default()))
                .add_fn(Tensor::relu);
        }
        let cls_score = nn::linear(
            &heads / "box_predictor" / "cls_score",
            1024,
            config.num_classes,
            Default::default(),
        );
        let bbox_pred = nn::linear(
            &heads / "box_predictor" / "bbox_pred",
            1024,
            4 * config.num_classes,
            Default::default(),
        );
        Ok(Self {
            backbone,
            pyramid,
            proposal_network,
            pooler: MultiScaleRoIAlign::new(["0", "1", "2", "3"], [7, 7], 2),
            box_head,
            cls_score,
            bbox_pred,
            config,
            auxiliary: None,
        })
    }

    fn features(&self, input: &Tensor, train: bool) -> Result<Vec<(String, Tensor)>> {
        match &self.backbone {
            Backbone::ResNet(backbone) => {
                let [a, b, c, d] = backbone.features(input, train);
                self.pyramid.forward_t(&[("0", a), ("1", b), ("2", c), ("3", d)], train)
            }
            Backbone::MobileNet(backbone) => {
                let stages = backbone.forward_all_t(input, train, None);
                self.pyramid.forward_t(
                    &[("0", stages[13].shallow_clone()), ("1", stages[16].shallow_clone())],
                    train,
                )
            }
        }
    }

    fn head(
        &self,
        features: &[(String, Tensor)],
        proposals: &[Tensor],
        sizes: &[[i64; 2]],
        train: bool,
    ) -> Result<(Tensor, Tensor)> {
        let features = self.pooler.forward(features, proposals, sizes)?;
        let x = features.apply_t(&self.box_head, train);
        Ok((x.apply(&self.cls_score), x.apply(&self.bbox_pred)))
    }

    pub fn predict(&self, images: &[Tensor]) -> Result<Vec<Detection>> {
        let batch = self.config.transform.forward(images)?;
        let features = self.features(&batch.tensors, false)?;
        let maps: Vec<_> = features.iter().map(|(_, x)| x).collect();
        let (proposals, _) = self.proposal_network.forward(&batch, &maps, None)?;
        let (logits, regression) = self.head(&features, &proposals, &batch.sizes, false)?;
        let mut offset = 0;
        let mut predictions = Vec::new();
        for (proposals, &size) in proposals.iter().zip(&batch.sizes) {
            let count = proposals.size()[0];
            let boxes =
                decode_boxes(&regression.narrow(0, offset, count), proposals, [10., 10., 5., 5.]);
            let boxes = clip_boxes_to_image(&boxes.reshape([-1, 4]), size)?.view([
                count,
                self.config.num_classes,
                4,
            ]);
            let scores = logits.narrow(0, offset, count).softmax(1, None);
            offset += count;
            let classes = self.config.num_classes - 1;
            let boxes = boxes.narrow(1, 1, classes).reshape([-1, 4]);
            let labels =
                Tensor::arange_start(1, self.config.num_classes, (Kind::Int64, boxes.device()))
                    .repeat([count]);
            let scores = scores.narrow(1, 1, classes).reshape([-1]);
            let keep = scores.gt(self.config.score_threshold).nonzero().squeeze_dim(1);
            let keep =
                keep.index_select(0, &remove_small_boxes(&boxes.index_select(0, &keep), 1e-2)?);
            let mut boxes = boxes.index_select(0, &keep);
            let mut scores = scores.index_select(0, &keep);
            let mut labels = labels.index_select(0, &keep);
            let keep = batched_nms(&boxes, &scores, &labels, self.config.nms_threshold)?;
            let keep = keep.narrow(0, 0, self.config.detections_per_image.min(keep.size()[0]));
            boxes = boxes.index_select(0, &keep);
            scores = scores.index_select(0, &keep);
            labels = labels.index_select(0, &keep);
            predictions.push(Detection {
                boxes,
                scores,
                labels,
                masks: None,
                keypoints: None,
                keypoint_scores: None,
            });
        }
        if let Some(aux) = &self.auxiliary {
            aux.predict(&features, &mut predictions, &batch.sizes, &batch.original_sizes)?;
        }
        for ((result, &size), &orig) in
            predictions.iter_mut().zip(&batch.sizes).zip(&batch.original_sizes)
        {
            result.boxes = resize_boxes(&result.boxes, size, orig);
        }
        Ok(predictions)
    }

    pub fn train(&self, samples: &[Sample]) -> Result<DetectionLosses> {
        let (batch, targets) = self.config.transform.samples(samples, self.config.num_classes)?;
        let features = self.features(&batch.tensors, true)?;
        let maps: Vec<_> = features.iter().map(|(_, x)| x).collect();
        let (proposals, rpn_losses) =
            self.proposal_network.forward(&batch, &maps, Some(&targets))?;
        let (loss_objectness, loss_rpn_box_reg) =
            rpn_losses.ok_or_else(|| invalid("proposal network did not return training losses"))?;
        let mut chosen = Vec::new();
        let mut labels = Vec::new();
        let mut expected = Vec::new();
        let mut positives = Vec::new();
        let mut positive_matches = Vec::new();
        for (proposals, target) in proposals.iter().zip(&targets) {
            let proposals = Tensor::cat(&[proposals, &target.boxes], 0);
            let class = |target: &Target, idx: &Tensor| target.labels.index_select(0, idx);
            let (matched, binary) = match_boxes(&proposals, &target.boxes, 0.5, 0.5, false)?;
            let (p, n) = sample_binary(&binary, 512, 0.25);
            let sample = Tensor::cat(&[&p, &n], 0);
            let pos_boxes = proposals.index_select(0, &p);
            let pos_matched = matched.index_select(0, &p);
            let pos_labels = if p.numel() == 0 {
                Tensor::zeros([0], (Kind::Int64, batch.tensors.device()))
            } else {
                class(target, &pos_matched)
            };
            let regression = if p.numel() == 0 {
                Tensor::zeros([0, 4], (batch.tensors.kind(), batch.tensors.device()))
            } else {
                encode_boxes(
                    &target.boxes.index_select(0, &pos_matched),
                    &pos_boxes,
                    [10., 10., 5., 5.],
                )
            };
            labels.push(Tensor::cat(
                &[pos_labels, Tensor::zeros([n.size()[0]], (Kind::Int64, batch.tensors.device()))],
                0,
            ));
            expected.push(regression);
            chosen.push(proposals.index_select(0, &sample));
            positives.push(pos_boxes);
            positive_matches.push(pos_matched);
        }
        let (logits, regression) = self.head(&features, &chosen, &batch.sizes, true)?;
        let classes = Tensor::cat(&labels, 0);
        let num = classes.size()[0];
        let loss_classifier = if num == 0 {
            logits.sum(None) * 0.
        } else {
            logits.f_cross_entropy_loss(&classes, None::<&Tensor>, Reduction::Mean, -100, 0.)?
        };
        let indices = classes.gt(0).nonzero().squeeze_dim(1);
        let pos_labels = classes.index_select(0, &indices);
        let bbox = regression.view([num, self.config.num_classes, 4]).index_select(0, &indices);
        let bbox = bbox
            .gather(1, &pos_labels.view([-1, 1, 1]).expand([-1, 1, 4], false), false)
            .squeeze_dim(1);
        let loss_box_reg =
            bbox.f_smooth_l1_loss(&Tensor::cat(&expected, 0), Reduction::Sum, 1. / 9.)?
                / num.max(1) as f64;
        let (loss_mask, loss_keypoint) = if let Some(aux) = &self.auxiliary {
            aux.loss(&features, &positives, &positive_matches, &targets, &batch.sizes)?
        } else {
            (None, None)
        };
        Ok(DetectionLosses {
            loss_classifier,
            loss_box_reg,
            loss_objectness,
            loss_rpn_box_reg,
            loss_mask,
            loss_keypoint,
        })
    }
}

pub fn fasterrcnn_resnet50_fpn(vs: &nn::Path, classes: i64) -> Result<FasterRcnn> {
    FasterRcnn::new(vs, FasterRcnnConfig::new(classes))
}

pub fn fasterrcnn_resnet50_fpn_v2(vs: &nn::Path, classes: i64) -> Result<FasterRcnn> {
    FasterRcnn::new_v2(vs, FasterRcnnConfig::new(classes))
}

pub fn fasterrcnn_mobilenet_v3_large_fpn(vs: &nn::Path, classes: i64) -> Result<FasterRcnn> {
    let mut config = FasterRcnnConfig::new(classes);
    config.rpn.score_threshold = 0.05;
    FasterRcnn::build(vs, config, Architecture::MobileNet)
}

pub fn fasterrcnn_mobilenet_v3_large_320_fpn(vs: &nn::Path, classes: i64) -> Result<FasterRcnn> {
    let mut config = FasterRcnnConfig::new(classes);
    config.transform.min_size = 320;
    config.transform.max_size = 640;
    config.rpn.pre_nms_eval = 150;
    config.rpn.post_nms_eval = 150;
    config.rpn.score_threshold = 0.05;
    FasterRcnn::build(vs, config, Architecture::MobileNet)
}
