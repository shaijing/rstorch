use super::invalid;
use rth::{Kind, Result, Tensor};

#[derive(Debug, Clone)]
pub struct AnchorGenerator {
    pub sizes: Vec<Vec<f64>>,
    /// Height divided by width.
    pub aspect_ratios: Vec<Vec<f64>>,
}

impl AnchorGenerator {
    pub fn new(sizes: Vec<Vec<f64>>, aspect_ratios: Vec<Vec<f64>>) -> Result<Self> {
        if sizes.is_empty()
            || sizes.len() != aspect_ratios.len()
            || sizes
                .iter()
                .chain(&aspect_ratios)
                .any(|level| level.is_empty() || level.iter().any(|v| !v.is_finite() || *v <= 0.))
        {
            return Err(invalid("invalid anchor sizes or aspect ratios"));
        }
        Ok(Self { sizes, aspect_ratios })
    }

    pub fn anchors_per_location(&self) -> Vec<i64> {
        self.sizes
            .iter()
            .zip(&self.aspect_ratios)
            .map(|(s, r)| (s.len() * r.len()) as i64)
            .collect()
    }

    pub fn grid_anchors(&self, canvas: [i64; 2], features: &[&Tensor]) -> Result<Vec<Tensor>> {
        if features.len() != self.sizes.len() || canvas.iter().any(|&v| v <= 0) {
            return Err(invalid("expected one anchor configuration per feature level"));
        }
        self.sizes
            .iter()
            .zip(&self.aspect_ratios)
            .zip(features)
            .map(|((sizes, ratios), &feature)| {
                let [_, _, h, w]: [i64; 4] =
                    feature.size().try_into().map_err(|_| invalid("expected NCHW features"))?;
                if h <= 0 || w <= 0 {
                    return Err(invalid("empty anchor grid"));
                }
                let options = (feature.kind(), feature.device());
                let base = ratios
                    .iter()
                    .flat_map(|ratio| {
                        sizes.iter().flat_map(move |size| {
                            let h = size * ratio.sqrt() * 0.5;
                            let w = size / ratio.sqrt() * 0.5;
                            [-w, -h, w, h]
                        })
                    })
                    .collect::<Vec<_>>();
                let base = Tensor::from_slice(&base)
                    .to_device(feature.device())
                    .to_kind(feature.kind())
                    .view([1, -1, 4])
                    .round();
                let ys = (Tensor::arange(h, options) * (canvas[0] / h))
                    .unsqueeze(1)
                    .expand([h, w], false)
                    .reshape([-1]);
                let xs = (Tensor::arange(w, options) * (canvas[1] / w))
                    .unsqueeze(0)
                    .expand([h, w], false)
                    .reshape([-1]);
                let shifts = Tensor::stack(&[&xs, &ys, &xs, &ys], 1).unsqueeze(1);
                Ok((shifts + base).reshape([-1, 4]))
            })
            .collect()
    }
}

pub(crate) fn match_boxes(
    candidates: &Tensor,
    truth: &Tensor,
    low: f64,
    high: f64,
    allow_low_quality: bool,
) -> Result<(Tensor, Tensor)> {
    let count = candidates.size()[0];
    let options = (Kind::Int64, candidates.device());
    if truth.size()[0] == 0 {
        return Ok((Tensor::zeros([count], options), Tensor::zeros([count], options)));
    }
    let quality = crate::ops::box_iou(truth, candidates)?;
    let (best, matched) = quality.max_dim(0, false);
    let mut positive = best.ge(high);
    if allow_low_quality {
        let highest = quality.max_dim(1, true).0;
        positive = positive.logical_or(&quality.eq_tensor(&highest).any_dim(0, false));
    }
    let labels = positive.to_kind(Kind::Int64)
        - best.ge(low).logical_and(&positive.logical_not()).to_kind(Kind::Int64);
    Ok((matched, labels))
}

pub(crate) fn sample_binary(labels: &Tensor, batch: i64, fraction: f64) -> (Tensor, Tensor) {
    let p = labels.ge(1).nonzero().squeeze_dim(1);
    let n = labels.eq(0).nonzero().squeeze_dim(1);
    let kp = p.size()[0].min((batch as f64 * fraction) as i64);
    let kn = n.size()[0].min(batch - kp);
    let opts = (Kind::Int64, labels.device());
    (
        p.index_select(0, &Tensor::randperm(p.size()[0], opts).narrow(0, 0, kp)),
        n.index_select(0, &Tensor::randperm(n.size()[0], opts).narrow(0, 0, kn)),
    )
}

fn dims(boxes: &Tensor) -> (Tensor, Tensor, Tensor, Tensor) {
    let x = boxes.select(1, 0);
    let y = boxes.select(1, 1);
    let w = boxes.select(1, 2) - &x;
    let h = boxes.select(1, 3) - &y;
    (&x + &w * 0.5, &y + &h * 0.5, w, h)
}

pub(crate) fn encode_boxes(truth: &Tensor, anchors: &Tensor, weight: [f64; 4]) -> Tensor {
    let (x, y, w, h) = dims(anchors);
    let (tx, ty, tw, th) = dims(truth);
    Tensor::stack(
        &[
            (tx - x) / &w * weight[0],
            (ty - y) / &h * weight[1],
            (tw / w).log() * weight[2],
            (th / h).log() * weight[3],
        ],
        1,
    )
}

pub(crate) fn decode_boxes(deltas: &Tensor, anchors: &Tensor, weight: [f64; 4]) -> Tensor {
    let shape = deltas.size();
    let (x, y, w, h) = dims(anchors);
    let delta = deltas.reshape([shape[0], shape[1] / 4, 4]);
    let x = delta.select(2, 0) / weight[0] * w.unsqueeze(1) + x.unsqueeze(1);
    let y = delta.select(2, 1) / weight[1] * h.unsqueeze(1) + y.unsqueeze(1);
    let max = (1000. / 16f64).ln();
    let w = (delta.select(2, 2) / weight[2]).clamp_max(max).exp() * w.unsqueeze(1) * 0.5;
    let h = (delta.select(2, 3) / weight[3]).clamp_max(max).exp() * h.unsqueeze(1) * 0.5;
    Tensor::stack(&[&x - &w, &y - &h, &x + &w, &y + &h], 2)
}
