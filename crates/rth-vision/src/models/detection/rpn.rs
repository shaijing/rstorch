use super::anchors::{decode_boxes, encode_boxes, match_boxes, sample_binary};
use super::transform::Target;
use super::{invalid, AnchorGenerator, ImageBatch};
use crate::ops::{batched_nms, clip_boxes_to_image, remove_small_boxes};
use rth::{nn, Kind, Reduction, Result, Tensor};

#[derive(Clone, Debug)]
pub struct RpnConfig {
    pub pre_nms_train: i64,
    pub pre_nms_eval: i64,
    pub post_nms_train: i64,
    pub post_nms_eval: i64,
    pub nms_threshold: f64,
    pub score_threshold: f64,
}

impl Default for RpnConfig {
    fn default() -> Self {
        Self {
            pre_nms_train: 2000,
            pre_nms_eval: 1000,
            post_nms_train: 2000,
            post_nms_eval: 1000,
            nms_threshold: 0.7,
            score_threshold: 0.,
        }
    }
}

#[derive(Debug)]
pub(crate) struct RegionProposalNetwork {
    conv: nn::SequentialT,
    objectness: nn::Conv2D,
    regression: nn::Conv2D,
    anchors: AnchorGenerator,
    config: RpnConfig,
}

impl RegionProposalNetwork {
    pub(crate) fn new(
        vs: &nn::Path,
        channels: i64,
        anchors: AnchorGenerator,
        config: RpnConfig,
        depth: i64,
    ) -> Result<Self> {
        let counts = anchors.anchors_per_location();
        if counts.is_empty()
            || counts.iter().any(|&n| n != counts[0])
            || [
                config.pre_nms_train,
                config.pre_nms_eval,
                config.post_nms_train,
                config.post_nms_eval,
            ]
            .iter()
            .any(|&n| n <= 0)
            || !(0.0..=1.).contains(&config.nms_threshold)
            || !(0.0..=1.).contains(&config.score_threshold)
        {
            return Err(invalid("invalid RPN config or mismatched anchors per location"));
        }
        let conv_config = nn::ConvConfig {
            ws_init: nn::Init::Randn { mean: 0., stdev: 0.01 },
            ..Default::default()
        };
        let mut conv = nn::seq_t();
        for i in 0..depth {
            conv = conv
                .add(nn::conv2d(
                    vs / "head" / "conv" / i / 0,
                    channels,
                    channels,
                    3,
                    nn::ConvConfig { padding: 1, ..conv_config },
                ))
                .add_fn(Tensor::relu);
        }
        Ok(Self {
            conv,
            objectness: nn::conv2d(vs / "head" / "cls_logits", channels, counts[0], 1, conv_config),
            regression: nn::conv2d(
                vs / "head" / "bbox_pred",
                channels,
                counts[0] * 4,
                1,
                conv_config,
            ),
            anchors,
            config,
        })
    }

    pub(crate) fn forward(
        &self,
        batch: &ImageBatch,
        features: &[&Tensor],
        targets: Option<&[Target]>,
    ) -> Result<(Vec<Tensor>, Option<(Tensor, Tensor)>)> {
        let size = batch.tensors.size();
        let sizes = self.anchors.grid_anchors([size[2], size[3]], features)?;
        let training = targets.is_some();
        let mut scores = Vec::with_capacity(features.len());
        let mut boxes = Vec::with_capacity(features.len());
        for &feature in features {
            let h = feature.apply_t(&self.conv, training);
            scores.push(h.apply(&self.objectness).permute([0, 2, 3, 1]).reshape([size[0], -1]));
            boxes.push(h.apply(&self.regression).permute([0, 2, 3, 1]).reshape([size[0], -1, 4]));
        }
        let mut proposals = Vec::with_capacity(batch.sizes.len());
        let (pre, post) = if training {
            (self.config.pre_nms_train, self.config.post_nms_train)
        } else {
            (self.config.pre_nms_eval, self.config.post_nms_eval)
        };
        for (n, &shape) in batch.sizes.iter().enumerate() {
            let mut candidate = Vec::new();
            let mut levels = Vec::new();
            let mut objectness = Vec::new();
            for (level, ((s, d), a)) in scores.iter().zip(&boxes).zip(&sizes).enumerate() {
                let s = s.get(n as i64).detach();
                let (top, indices) = s.topk(pre.min(s.size()[0]), 0, true, true);
                let d = d.get(n as i64).detach().index_select(0, &indices);
                let a = a.index_select(0, &indices);
                let prediction = decode_boxes(&d, &a, [1.; 4]).squeeze_dim(1);
                candidate.push(clip_boxes_to_image(&prediction, shape)?);
                levels.push(Tensor::full(
                    [indices.size()[0]],
                    level as i64,
                    (Kind::Int64, s.device()),
                ));
                objectness.push(top.sigmoid());
            }
            let mut candidate = Tensor::cat(&candidate, 0);
            let mut objectness = Tensor::cat(&objectness, 0);
            let mut levels = Tensor::cat(&levels, 0);
            let keep = remove_small_boxes(&candidate, 1e-3)?;
            let strong = objectness
                .index_select(0, &keep)
                .ge(self.config.score_threshold)
                .nonzero()
                .squeeze_dim(1);
            let keep = keep.index_select(0, &strong);
            candidate = candidate.index_select(0, &keep);
            objectness = objectness.index_select(0, &keep);
            levels = levels.index_select(0, &keep);
            let keep = batched_nms(&candidate, &objectness, &levels, self.config.nms_threshold)?;
            proposals.push(candidate.index_select(0, &keep.narrow(0, 0, post.min(keep.size()[0]))));
        }
        let losses = if let Some(targets) = targets {
            let anchors = Tensor::cat(&sizes, 0);
            let scores = Tensor::cat(&scores, 1);
            let boxes = Tensor::cat(&boxes, 1);
            let mut objectness_loss = scores.sum(None) * 0.;
            let mut boxes_loss = boxes.sum(None) * 0.;
            let mut sites = 0;
            for (n, target) in targets.iter().enumerate() {
                let (match_idx, labels) = match_boxes(&anchors, &target.boxes, 0.3, 0.7, true)?;
                let (pos, neg) = sample_binary(&labels, 256, 0.5);
                let sample = Tensor::cat(&[&pos, &neg], 0);
                sites += sample.size()[0];
                objectness_loss += scores
                    .get(n as i64)
                    .index_select(0, &sample)
                    .f_binary_cross_entropy_with_logits(
                        &labels.index_select(0, &sample).to_kind(scores.kind()),
                        None::<&Tensor>,
                        None,
                        Reduction::Sum,
                    )?;
                if pos.size()[0] != 0 {
                    let expected = encode_boxes(
                        &target.boxes.index_select(0, &match_idx.index_select(0, &pos)),
                        &anchors.index_select(0, &pos),
                        [1.; 4],
                    );
                    boxes_loss += boxes.get(n as i64).index_select(0, &pos).f_smooth_l1_loss(
                        &expected,
                        Reduction::Sum,
                        1. / 9.,
                    )?;
                }
            }
            Some((objectness_loss / sites.max(1) as f64, boxes_loss / sites.max(1) as f64))
        } else {
            None
        };
        Ok((proposals, losses))
    }
}
