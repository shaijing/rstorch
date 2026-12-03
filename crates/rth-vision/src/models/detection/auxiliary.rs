use super::{
    invalid,
    transform::{resize_boxes, Target},
    Detection, FasterRcnn, FasterRcnnConfig,
};
use crate::ops::{roi_align, MultiScaleRoIAlign};
use rth::{nn, nn::ModuleT, Device, Kind, Reduction, Result, Tensor};

#[derive(Debug)]
pub(crate) enum Auxiliary {
    Mask {
        pooler: MultiScaleRoIAlign,
        head: nn::SequentialT,
        predictor: nn::SequentialT,
    },
    Keypoint {
        pooler: MultiScaleRoIAlign,
        head: nn::SequentialT,
        predictor: nn::ConvTranspose2D,
        count: i64,
    },
}

impl Auxiliary {
    fn forward(
        &self,
        features: &[(String, Tensor)],
        boxes: &[Tensor],
        sizes: &[[i64; 2]],
        train: bool,
    ) -> Result<Tensor> {
        match self {
            Self::Mask { pooler, head, predictor } => {
                let pool = pooler.forward(features, boxes, sizes)?;
                Ok(predictor.forward_t(&head.forward_t(&pool, train), train))
            }
            Self::Keypoint { pooler, head, predictor, .. } => {
                let pool = pooler.forward(features, boxes, sizes)?;
                let logits = head.forward_t(&pool, train).apply(predictor);
                let dims = logits.size();
                Ok(logits.upsample_bilinear2d([dims[2] * 2, dims[3] * 2], false, None, None))
            }
        }
    }

    pub(crate) fn predict(
        &self,
        features: &[(String, Tensor)],
        predictions: &mut [Detection],
        sizes: &[[i64; 2]],
        original: &[[i64; 2]],
    ) -> Result<()> {
        let boxes: Vec<_> = predictions.iter().map(|result| result.boxes.shallow_clone()).collect();
        let logits = self.forward(features, &boxes, sizes, false)?;
        let mut offset = 0;
        for ((prediction, &size), &original) in predictions.iter_mut().zip(sizes).zip(original) {
            let count = prediction.boxes.size()[0];
            let logits = logits.narrow(0, offset, count);
            offset += count;
            match self {
                Self::Mask { .. } => {
                    let shape = logits.size();
                    let probs = logits.sigmoid().gather(
                        1,
                        &prediction
                            .labels
                            .view([-1, 1, 1, 1])
                            .expand([count, 1, shape[2], shape[3]], false),
                        false,
                    );
                    prediction.masks = Some(paste_masks(
                        &probs,
                        &resize_boxes(&prediction.boxes, size, original),
                        original,
                    )?);
                }
                Self::Keypoint { .. } => {
                    let (output, scores) = decode_keypoints(&logits, &prediction.boxes)?;
                    let scale = Tensor::from_slice(&[
                        original[1] as f64 / size[1] as f64,
                        original[0] as f64 / size[0] as f64,
                        1.0,
                    ])
                    .to_device(output.device())
                    .to_kind(output.kind());
                    prediction.keypoints = Some(output * scale);
                    prediction.keypoint_scores = Some(scores);
                }
            }
        }
        Ok(())
    }

    pub(crate) fn loss(
        &self,
        features: &[(String, Tensor)],
        positives: &[Tensor],
        matched: &[Tensor],
        targets: &[Target],
        sizes: &[[i64; 2]],
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        let logits = self.forward(features, positives, sizes, true)?;
        let zero = || logits.sum(None) * 0.;
        match self {
            Self::Mask { .. } => {
                let mut expected = Vec::new();
                let mut labels = Vec::new();
                for ((boxes, matched), target) in positives.iter().zip(matched).zip(targets) {
                    let masks = target
                        .masks
                        .as_ref()
                        .ok_or_else(|| invalid("Mask R-CNN requires instance masks"))?;
                    if boxes.size()[0] == 0 {
                        continue;
                    }
                    let region =
                        Tensor::cat(&[&matched.to_kind(boxes.kind()).unsqueeze(1), boxes], 1);
                    let shape = logits.size();
                    let aligned = roi_align(
                        &masks.unsqueeze(1),
                        &region,
                        [shape[2], shape[3]],
                        1.,
                        -1,
                        false,
                    )?;
                    expected.push(aligned);
                    labels.push(target.labels.index_select(0, matched));
                }
                if expected.is_empty() {
                    return Ok((Some(zero()), None));
                }
                let expected = Tensor::cat(&expected, 0);
                let classes =
                    Tensor::cat(&labels, 0).view([-1, 1, 1, 1]).expand(expected.size(), false);
                let logits = logits.gather(1, &classes, false);
                let loss = logits.f_binary_cross_entropy_with_logits(
                    &expected,
                    None::<&Tensor>,
                    None,
                    Reduction::Mean,
                )?;
                Ok((Some(loss), None))
            }
            Self::Keypoint { count, .. } => {
                let heat = logits.size()[2];
                let mut labels = Vec::new();
                let mut valid = Vec::new();
                for ((boxes, matched), target) in positives.iter().zip(matched).zip(targets) {
                    let pts = target
                        .keypoints
                        .as_ref()
                        .ok_or_else(|| invalid("Keypoint R-CNN requires keypoints"))?;
                    if pts.size() != [target.boxes.size()[0], *count, 2] {
                        return Err(invalid("expected [instances, keypoints, 2] keypoint targets"));
                    }
                    if boxes.size()[0] == 0 {
                        continue;
                    }
                    let pts = pts.index_select(0, matched);
                    let origin = boxes.narrow(1, 0, 2).unsqueeze(1);
                    let extent = (boxes.narrow(1, 2, 2).unsqueeze(1) - &origin).clamp_min(1e-6);
                    let coordinates =
                        ((&pts - &origin) * heat as f64 / extent).floor().to_kind(Kind::Int64);
                    let at_end = pts.eq_tensor(&boxes.narrow(1, 2, 2).unsqueeze(1));
                    let coordinates =
                        Tensor::full_like(&coordinates, heat - 1).where_self(&at_end, &coordinates);
                    let mut ok =
                        coordinates.ge(0).logical_and(&coordinates.lt(heat)).all_dim(2, false);
                    if let Some(visibility) = &target.visibility {
                        ok = ok.logical_and(&visibility.index_select(0, matched).gt(0));
                    }
                    labels.push(
                        (coordinates.select(2, 1) * heat + coordinates.select(2, 0)).reshape([-1]),
                    );
                    valid.push(ok.reshape([-1]));
                }
                if valid.is_empty() {
                    return Ok((None, Some(zero())));
                }
                let valid = Tensor::cat(&valid, 0).nonzero().squeeze_dim(1);
                if valid.numel() == 0 {
                    return Ok((None, Some(zero())));
                }
                let classes = Tensor::cat(&labels, 0).index_select(0, &valid);
                let logits = logits.reshape([-1, heat * heat]).index_select(0, &valid);
                Ok((
                    None,
                    Some(logits.f_cross_entropy_loss(
                        &classes,
                        None::<&Tensor>,
                        Reduction::Mean,
                        -100,
                        0.,
                    )?),
                ))
            }
        }
    }
}

fn host_boxes(boxes: &Tensor) -> Result<Vec<f64>> {
    Vec::<f64>::try_from(&boxes.to_device(Device::Cpu).to_kind(Kind::Double).reshape([-1]))
}

fn paste_masks(masks: &Tensor, boxes: &Tensor, [h, w]: [i64; 2]) -> Result<Tensor> {
    if masks.size()[0] == 0 {
        return Ok(Tensor::zeros([0, 1, h, w], (masks.kind(), masks.device())));
    }
    let scale = (masks.size()[2] + 2) as f64 / masks.size()[2] as f64;
    let masks = masks.constant_pad_nd([1, 1, 1, 1]);
    let boxes = host_boxes(boxes)?;
    let mut output = Vec::new();
    for (i, b) in boxes.chunks_exact(4).enumerate() {
        let cx = (b[0] + b[2]) * 0.5;
        let cy = (b[1] + b[3]) * 0.5;
        let bw = (b[2] - b[0]) * scale * 0.5;
        let bh = (b[3] - b[1]) * scale * 0.5;
        let [left, top, right, bottom] =
            [(cx - bw) as i64, (cy - bh) as i64, (cx + bw) as i64 + 1, (cy + bh) as i64 + 1];
        let [x0, y0, x1, y1] =
            [left.clamp(0, w), top.clamp(0, h), right.clamp(0, w), bottom.clamp(0, h)];
        let canvas = if x1 <= x0 || y1 <= y0 {
            Tensor::zeros([1, h, w], (masks.kind(), masks.device()))
        } else {
            masks
                .narrow(0, i as i64, 1)
                .upsample_bilinear2d(
                    [(bottom - top).max(1), (right - left).max(1)],
                    false,
                    None,
                    None,
                )
                .squeeze_dim(0)
                .narrow(1, y0 - top, y1 - y0)
                .narrow(2, x0 - left, x1 - x0)
                .constant_pad_nd([x0, w - x1, y0, h - y1])
        };
        output.push(canvas);
    }
    Tensor::f_stack(&output, 0)
}

fn decode_keypoints(logits: &Tensor, boxes: &Tensor) -> Result<(Tensor, Tensor)> {
    let count = logits.size()[1];
    if logits.size()[0] == 0 {
        let options = (logits.kind(), logits.device());
        return Ok((Tensor::zeros([0, count, 3], options), Tensor::zeros([0, count], options)));
    }
    let boxes = host_boxes(boxes)?;
    let mut points = Vec::new();
    let mut scores = Vec::new();
    for (i, b) in boxes.chunks_exact(4).enumerate() {
        let h = (b[3] - b[1]).max(1.);
        let w = (b[2] - b[0]).max(1.);
        let ih = h.ceil() as i64;
        let iw = w.ceil() as i64;
        let logits = logits
            .narrow(0, i as i64, 1)
            .upsample_bicubic2d([ih, iw], false, None, None)
            .reshape([count, -1]);
        let (score, peak) = logits.max_dim(1, false);
        let x = (peak.remainder(iw).to_kind(score.kind()) + 0.5) * (w / iw as f64) + b[0];
        let y = (peak.floor_divide_scalar(iw).to_kind(score.kind()) + 0.5) * (h / ih as f64) + b[1];
        points.push(Tensor::stack(&[x, y, Tensor::ones_like(&score)], 1));
        scores.push(score);
    }
    Ok((Tensor::f_stack(&points, 0)?, Tensor::f_stack(&scores, 0)?))
}

pub fn maskrcnn_resnet50_fpn(vs: &nn::Path, classes: i64) -> Result<FasterRcnn> {
    maskrcnn_resnet50_fpn_with_config(vs, FasterRcnnConfig::new(classes))
}

pub fn maskrcnn_resnet50_fpn_with_config(
    vs: &nn::Path,
    config: FasterRcnnConfig,
) -> Result<FasterRcnn> {
    mask_model(vs, config, false)
}

pub fn maskrcnn_resnet50_fpn_v2(vs: &nn::Path, classes: i64) -> Result<FasterRcnn> {
    mask_model(vs, FasterRcnnConfig::new(classes), true)
}

fn mask_model(vs: &nn::Path, config: FasterRcnnConfig, v2: bool) -> Result<FasterRcnn> {
    let classes = config.num_classes;
    let mut model = if v2 { FasterRcnn::new_v2(vs, config)? } else { FasterRcnn::new(vs, config)? };
    let heads = vs / "roi_heads";
    let mut head = nn::seq_t();
    for i in 0..4 {
        let block = &heads / "mask_head" / i;
        head = head.add(nn::conv2d(
            &block / 0,
            256,
            256,
            3,
            nn::ConvConfig { padding: 1, bias: !v2, ..Default::default() },
        ));
        if v2 {
            head = head.add(nn::batch_norm2d(
                &block / 1,
                256,
                nn::BatchNormConfig { ws_init: nn::Init::Const(1.), ..Default::default() },
            ));
        }
        head = head.add_fn(Tensor::relu);
    }
    let predictor = nn::seq_t()
        .add(nn::conv_transpose2d(
            &heads / "mask_predictor" / "conv5_mask",
            256,
            256,
            2,
            nn::ConvTransposeConfig { stride: 2, ..Default::default() },
        ))
        .add_fn(Tensor::relu)
        .add(nn::conv2d(
            &heads / "mask_predictor" / "mask_fcn_logits",
            256,
            classes,
            1,
            Default::default(),
        ));
    model.auxiliary = Some(Auxiliary::Mask {
        pooler: MultiScaleRoIAlign::new(["0", "1", "2", "3"], [14, 14], 2),
        head,
        predictor,
    });
    Ok(model)
}

pub fn keypointrcnn_resnet50_fpn(
    vs: &nn::Path,
    classes: i64,
    keypoints: i64,
) -> Result<FasterRcnn> {
    keypointrcnn_resnet50_fpn_with_config(vs, FasterRcnnConfig::new(classes), keypoints)
}

pub fn keypointrcnn_resnet50_fpn_with_config(
    vs: &nn::Path,
    config: FasterRcnnConfig,
    keypoints: i64,
) -> Result<FasterRcnn> {
    if keypoints <= 0 {
        return Err(invalid("Keypoint R-CNN needs positive keypoint count"));
    }
    let mut model = FasterRcnn::new(vs, config)?;
    let heads = vs / "roi_heads";
    let mut head = nn::seq_t();
    for i in 0..8 {
        head = head
            .add(nn::conv2d(
                &heads / "keypoint_head" / (2 * i),
                if i == 0 { 256 } else { 512 },
                512,
                3,
                nn::ConvConfig { padding: 1, ..Default::default() },
            ))
            .add_fn(Tensor::relu);
    }
    let predictor = nn::conv_transpose2d(
        &heads / "keypoint_predictor" / "kps_score_lowres",
        512,
        keypoints,
        4,
        nn::ConvTransposeConfig { stride: 2, padding: 1, ..Default::default() },
    );
    model.auxiliary = Some(Auxiliary::Keypoint {
        pooler: MultiScaleRoIAlign::new(["0", "1", "2", "3"], [14, 14], 2),
        head,
        predictor,
        count: keypoints,
    });
    Ok(model)
}
