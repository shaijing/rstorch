//! Bounding-box conversion, overlap, regression losses, and suppression.

mod rotated;

pub use crate::tv_tensors::BoxFormat;
use rth::{Device, Kind, Reduction, Result, RthError, Tensor};

fn columns(format: BoxFormat) -> i64 {
    match format {
        BoxFormat::Xywhr | BoxFormat::Cxcywhr => 5,
        BoxFormat::Xyxyxyxy => 8,
        _ => 4,
    }
}

fn check_shape(boxes: &Tensor, format: BoxFormat, min_rank: usize) -> Result<Vec<i64>> {
    let shape = boxes.size();
    if shape.len() < min_rank || shape.last().copied() != Some(columns(format)) {
        return Err(RthError::Shape(format!("invalid {format:?} box shape {shape:?}")));
    }
    Ok(shape)
}

fn upcast(input: &Tensor) -> Result<Tensor> {
    match input.f_kind()? {
        Kind::Float | Kind::Double | Kind::Int | Kind::Int64 => Ok(input.shallow_clone()),
        Kind::Half | Kind::BFloat16 => input.f_to_kind(Kind::Float),
        Kind::Uint8 | Kind::Int8 | Kind::Int16 => input.f_to_kind(Kind::Int),
        _ => Err(RthError::Kind("box coordinates must be real numbers".into())),
    }
}

fn as_float(input: &Tensor) -> Result<Tensor> {
    match input.f_kind()? {
        Kind::Double => Ok(input.shallow_clone()),
        _ => upcast(input)?.f_to_kind(Kind::Float),
    }
}

fn upright_corners(boxes: &Tensor, format: BoxFormat) -> Result<(Tensor, Tensor)> {
    let start = boxes.f_narrow(-1, 0, 2)?;
    let last = boxes.f_narrow(-1, 2, 2)?;
    match format {
        BoxFormat::Xyxy => Ok((start, last)),
        BoxFormat::Xywh => {
            let end = start.f_add(&last)?;
            Ok((start, end))
        }
        BoxFormat::Cxcywh => {
            let half = last.f_mul_scalar(0.5)?;
            Ok((start.f_sub(&half)?, start.f_add(&half)?))
        }
        _ => Err(RthError::Shape("expected an axis-aligned box format".into())),
    }
}

/// Converts the last dimension between axis-aligned or rotated formats.
pub fn box_convert(boxes: &Tensor, from: BoxFormat, to: BoxFormat) -> Result<Tensor> {
    check_shape(boxes, from, 1)?;
    if from == to {
        return boxes.f_to_dtype(boxes.f_kind()?, false, true);
    }
    if from.rotated() && to.rotated() {
        return rotated::convert(boxes, from, to);
    }
    if from.rotated() || to.rotated() {
        return Err(RthError::Shape(
            "converting between upright and rotated formats is unsupported".into(),
        ));
    }
    let (start, end) = upright_corners(boxes, from)?;
    match to {
        BoxFormat::Xyxy => Tensor::f_cat(&[start, end], -1),
        BoxFormat::Xywh => Tensor::f_cat(&[&start, &end.f_sub(&start)?], -1),
        BoxFormat::Cxcywh => {
            Tensor::f_cat(&[start.f_add(&end)?.f_div_scalar(2.0)?, end.f_sub(&start)?], -1)
        }
        _ => unreachable!(),
    }
}

/// Area of axis-aligned `XYXY` boxes.
pub fn box_area(boxes: &Tensor) -> Result<Tensor> {
    box_area_with_format(boxes, BoxFormat::Xyxy)
}

/// Area of axis-aligned boxes in the requested format.
pub fn box_area_with_format(boxes: &Tensor, format: BoxFormat) -> Result<Tensor> {
    check_shape(boxes, format, 1)?;
    let boxes = upcast(boxes)?;
    match format {
        BoxFormat::Xyxy => area(&boxes.f_narrow(-1, 2, 2)?.f_sub(&boxes.f_narrow(-1, 0, 2)?)?),
        BoxFormat::Xywh | BoxFormat::Cxcywh => area(&boxes.f_narrow(-1, 2, 2)?),
        _ => Err(RthError::Shape("expected an axis-aligned box format".into())),
    }
}

fn area(size: &Tensor) -> Result<Tensor> {
    size.f_select(-1, 0)?.f_mul(&size.f_select(-1, 1)?)
}

struct Overlap {
    a0: Tensor,
    a1: Tensor,
    b0: Tensor,
    b1: Tensor,
    intersection: Tensor,
    union: Tensor,
}

impl Overlap {
    fn new(a: &Tensor, b: &Tensor, format: BoxFormat, pairwise: bool) -> Result<Self> {
        let area_a = box_area_with_format(a, format)?;
        let area_b = box_area_with_format(b, format)?;
        let (a0, a1) = upright_corners(a, format)?;
        let (b0, b1) = upright_corners(b, format)?;
        let (a0, a1, b0, b1, area_a, area_b) = if pairwise {
            (
                a0.f_unsqueeze(-2)?,
                a1.f_unsqueeze(-2)?,
                b0.f_unsqueeze(-3)?,
                b1.f_unsqueeze(-3)?,
                area_a.f_unsqueeze(-1)?,
                area_b.f_unsqueeze(-2)?,
            )
        } else {
            (a0, a1, b0, b1, area_a, area_b)
        };
        let start = a0.f_maximum(&b0)?;
        let end = a1.f_minimum(&b1)?;
        let size = upcast(&end.f_sub(&start)?)?;
        let intersection = if pairwise {
            area(&size.f_clamp_min(0)?)?
        } else {
            // The reference aligned losses use strict extent tests. This also
            // prevents a nonzero subgradient at exactly touching box edges.
            let inside =
                size.f_select(-1, 0)?.f_gt(0)?.f_logical_and(&size.f_select(-1, 1)?.f_gt(0)?)?;
            let intersection = area(&size)?;
            intersection.f_where_self(&inside, &intersection.f_zeros_like()?)?
        };
        let union = area_a.f_add(&area_b)?.f_sub(&intersection)?;
        Ok(Self { a0, a1, b0, b1, intersection, union })
    }

    fn enclosing_size(&self) -> Result<Tensor> {
        upcast(&self.a1.f_maximum(&self.b1)?.f_sub(&self.a0.f_minimum(&self.b0)?)?)
    }

    fn iou(&self, epsilon: Option<f64>) -> Result<Tensor> {
        if let Some(eps) = epsilon {
            self.intersection.f_div(&self.union.f_add_scalar(eps)?)
        } else {
            self.intersection.f_div(&self.union)
        }
    }

    fn distance_penalty(&self, eps: f64, pairwise: bool) -> Result<Tensor> {
        let size = self.enclosing_size()?;
        let size = if pairwise { size.f_clamp_min(0)? } else { size };
        let diagonal = squared_norm(&size)?.f_add_scalar(eps)?;
        let center_a = self.a0.f_add(&self.a1)?.f_div_scalar(2.0)?;
        let center_b = self.b0.f_add(&self.b1)?.f_div_scalar(2.0)?;
        squared_norm(&center_a.f_sub(&center_b)?)?.f_div(&diagonal)
    }

    fn aspect_penalty(&self, iou: &Tensor, eps: f64) -> Result<Tensor> {
        let angle = |low: &Tensor, high: &Tensor| {
            let size = high.f_sub(low)?;
            size.f_select(-1, 0)?.f_div(&size.f_select(-1, 1)?)?.f_atan()
        };
        let delta = angle(&self.a0, &self.a1)?.f_sub(&angle(&self.b0, &self.b1)?)?;
        let v = delta.f_square()?.f_mul_scalar(4.0 / std::f64::consts::PI.powi(2))?;
        let alpha = rth::no_grad(|| {
            v.f_div(&iou.f_neg()?.f_add_scalar(1.0)?.f_add(&v)?.f_add_scalar(eps)?)
        })?;
        alpha.f_mul(&v)
    }
}

fn squared_norm(tensor: &Tensor) -> Result<Tensor> {
    tensor.f_select(-1, 0)?.f_square()?.f_add(&tensor.f_select(-1, 1)?.f_square()?)
}

/// Pairwise Jaccard overlap of axis-aligned `XYXY` boxes.
pub fn box_iou(boxes1: &Tensor, boxes2: &Tensor) -> Result<Tensor> {
    box_iou_with_format(boxes1, boxes2, BoxFormat::Xyxy)
}

/// Pairwise IoU in the requested format. Rotated inputs must be rank two and
/// use float32 or float64. Rotated IoU computes on CPU and has no backward.
pub fn box_iou_with_format(boxes1: &Tensor, boxes2: &Tensor, format: BoxFormat) -> Result<Tensor> {
    check_shape(boxes1, format, 2)?;
    check_shape(boxes2, format, 2)?;
    if format.rotated() {
        return rotated::iou(boxes1, boxes2, format);
    }
    Overlap::new(boxes1, boxes2, format, true)?.iou(None)
}

/// Pairwise generalized IoU of `XYXY` boxes.
pub fn generalized_box_iou(boxes1: &Tensor, boxes2: &Tensor) -> Result<Tensor> {
    check_pairs(boxes1, boxes2)?;
    let overlap = Overlap::new(boxes1, boxes2, BoxFormat::Xyxy, true)?;
    let enclosing = area(&overlap.enclosing_size()?.f_clamp_min(0)?)?;
    overlap.iou(None)?.f_sub(&enclosing.f_sub(&overlap.union)?.f_div(&enclosing)?)
}

fn check_pairs(boxes1: &Tensor, boxes2: &Tensor) -> Result<()> {
    check_shape(boxes1, BoxFormat::Xyxy, 2)?;
    check_shape(boxes2, BoxFormat::Xyxy, 2)?;
    Ok(())
}

/// Pairwise distance IoU of `XYXY` boxes.
pub fn distance_box_iou(boxes1: &Tensor, boxes2: &Tensor, eps: f64) -> Result<Tensor> {
    check_pairs(boxes1, boxes2)?;
    let overlap = Overlap::new(&upcast(boxes1)?, &upcast(boxes2)?, BoxFormat::Xyxy, true)?;
    overlap.iou(None)?.f_sub(&overlap.distance_penalty(eps, true)?)
}

/// Pairwise complete IoU of `XYXY` boxes.
pub fn complete_box_iou(boxes1: &Tensor, boxes2: &Tensor, eps: f64) -> Result<Tensor> {
    check_pairs(boxes1, boxes2)?;
    let overlap = Overlap::new(&upcast(boxes1)?, &upcast(boxes2)?, BoxFormat::Xyxy, true)?;
    let iou = overlap.iou(None)?;
    iou.f_sub(&overlap.distance_penalty(eps, true)?)?.f_sub(&overlap.aspect_penalty(&iou, eps)?)
}

fn aligned(boxes1: &Tensor, boxes2: &Tensor) -> Result<Overlap> {
    let shape = check_shape(boxes1, BoxFormat::Xyxy, 1)?;
    if shape != check_shape(boxes2, BoxFormat::Xyxy, 1)? {
        return Err(RthError::Shape("aligned IoU losses require matching box shapes".into()));
    }
    Overlap::new(&as_float(boxes1)?, &as_float(boxes2)?, BoxFormat::Xyxy, false)
}

fn reduce(loss: Tensor, reduction: Reduction) -> Result<Tensor> {
    match reduction {
        Reduction::None => Ok(loss),
        Reduction::Sum => loss.f_sum(None),
        Reduction::Mean if loss.numel() == 0 => loss.f_sum(None),
        Reduction::Mean => loss.f_mean(None),
        Reduction::Other(_) => Err(RthError::Convert("unsupported reduction for IoU loss".into())),
    }
}

/// Generalized IoU regression loss on aligned `XYXY` boxes.
pub fn generalized_box_iou_loss(
    boxes1: &Tensor,
    boxes2: &Tensor,
    reduction: Reduction,
    eps: f64,
) -> Result<Tensor> {
    let overlap = aligned(boxes1, boxes2)?;
    let enclosing = area(&overlap.enclosing_size()?)?;
    let penalty = enclosing.f_sub(&overlap.union)?.f_div(&enclosing.f_add_scalar(eps)?)?;
    reduce(overlap.iou(Some(eps))?.f_neg()?.f_add_scalar(1.0)?.f_add(&penalty)?, reduction)
}

/// Distance IoU regression loss on aligned `XYXY` boxes.
pub fn distance_box_iou_loss(
    boxes1: &Tensor,
    boxes2: &Tensor,
    reduction: Reduction,
    eps: f64,
) -> Result<Tensor> {
    let overlap = aligned(boxes1, boxes2)?;
    let iou = overlap.iou(Some(eps))?;
    reduce(
        iou.f_neg()?.f_add_scalar(1.0)?.f_add(&overlap.distance_penalty(eps, false)?)?,
        reduction,
    )
}

/// Complete IoU regression loss on aligned `XYXY` boxes.
pub fn complete_box_iou_loss(
    boxes1: &Tensor,
    boxes2: &Tensor,
    reduction: Reduction,
    eps: f64,
) -> Result<Tensor> {
    let overlap = aligned(boxes1, boxes2)?;
    // The reference CIoU loss applies the supplied epsilon to alpha only.
    let iou = overlap.iou(Some(1e-7))?;
    let distance = overlap.distance_penalty(1e-7, false)?;
    reduce(
        iou.f_neg()?
            .f_add_scalar(1.0)?
            .f_add(&distance)?
            .f_add(&overlap.aspect_penalty(&iou, eps)?)?,
        reduction,
    )
}

/// Clips `XYXY` coordinates to an image size given as `[height, width]`.
pub fn clip_boxes_to_image(boxes: &Tensor, [height, width]: [i64; 2]) -> Result<Tensor> {
    let shape = check_shape(boxes, BoxFormat::Xyxy, 1)?;
    if height < 0 || width < 0 {
        return Err(RthError::Shape("image dimensions must be nonnegative".into()));
    }
    let x = boxes.f_slice(-1, 0, 4, 2)?.f_clamp(0, width)?;
    let y = boxes.f_slice(-1, 1, 4, 2)?.f_clamp(0, height)?;
    Tensor::f_stack(&[x, y], -1)?.f_reshape(shape)
}

/// Returns indices of `XYXY` boxes whose width and height meet `min_size`.
pub fn remove_small_boxes(boxes: &Tensor, min_size: f64) -> Result<Tensor> {
    check_shape(boxes, BoxFormat::Xyxy, 2)?;
    let size = boxes.f_narrow(-1, 2, 2)?.f_sub(&boxes.f_narrow(-1, 0, 2)?)?;
    let keep = size
        .f_select(-1, 0)?
        .f_ge(min_size)?
        .f_logical_and(&size.f_select(-1, 1)?.f_ge(min_size)?)?;
    keep.f_nonzero()?.f_select(-1, 0)
}

/// Greedy non-maximum suppression, returning indices in descending score order.
/// Box comparisons run on the host. Returned indices are on the input device.
pub fn nms(boxes: &Tensor, scores: &Tensor, iou_threshold: f64) -> Result<Tensor> {
    suppress(boxes, scores, None, iou_threshold)
}

/// Non-maximum suppression independently within each integer category.
pub fn batched_nms(
    boxes: &Tensor,
    scores: &Tensor,
    categories: &Tensor,
    iou_threshold: f64,
) -> Result<Tensor> {
    suppress(boxes, scores, Some(categories), iou_threshold)
}

fn suppress(
    boxes: &Tensor,
    scores: &Tensor,
    categories: Option<&Tensor>,
    threshold: f64,
) -> Result<Tensor> {
    let shape = check_shape(boxes, BoxFormat::Xyxy, 2)?;
    if shape.len() != 2 || scores.size() != [shape[0]] || boxes.device() != scores.device() {
        return Err(RthError::Shape(
            "NMS requires [N, 4] boxes and [N] scores on one device".into(),
        ));
    }
    let kind = boxes.f_kind()?;
    if kind != scores.f_kind()?
        || !matches!(kind, Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double)
    {
        return Err(RthError::Kind("NMS requires matching floating-point boxes and scores".into()));
    }
    let ids = categories
        .map(|categories| {
            if categories.size() != [shape[0]]
                || categories.device() != boxes.device()
                || !matches!(
                    categories.f_kind()?,
                    Kind::Int | Kind::Int64 | Kind::Int16 | Kind::Int8 | Kind::Uint8
                )
            {
                return Err(RthError::Shape(
                    "NMS categories must be an integer [N] tensor on the box device".into(),
                ));
            }
            host_i64(categories)
        })
        .transpose()?;
    let order = host_i64(&scores.f_argsort_stable(true, -1, true)?)?;
    let coords = as_float(boxes)?.f_to_device(Device::Cpu)?.f_reshape([-1])?;
    let keep = if kind == Kind::Double {
        greedy(&Vec::<f64>::try_from(coords)?, &order, ids.as_deref(), threshold)
    } else {
        greedy(&Vec::<f32>::try_from(coords)?, &order, ids.as_deref(), threshold)
    };
    Tensor::f_from_slice(&keep)?.f_to_device(boxes.device())
}

fn host_i64(input: &Tensor) -> Result<Vec<i64>> {
    Vec::<i64>::try_from(input.f_to_device(Device::Cpu)?.f_to_kind(Kind::Int64)?)
}

fn greedy<T>(coords: &[T], order: &[i64], categories: Option<&[i64]>, threshold: f64) -> Vec<i64>
where
    T: Copy
        + PartialOrd
        + From<u8>
        + Into<f64>
        + std::ops::Add<Output = T>
        + std::ops::Sub<Output = T>
        + std::ops::Mul<Output = T>
        + std::ops::Div<Output = T>,
{
    let min = |a, b| if a < b { a } else { b };
    let max = |a, b| if a > b { a } else { b };
    let areas: Vec<_> = coords.chunks_exact(4).map(|v| (v[2] - v[0]) * (v[3] - v[1])).collect();
    let mut suppressed = vec![false; order.len()];
    let mut keep = Vec::new();
    for (position, &i) in order.iter().enumerate() {
        let i = i as usize;
        if suppressed[i] {
            continue;
        }
        keep.push(i as i64);
        let a = &coords[i * 4..][..4];
        for &j in &order[position + 1..] {
            let j = j as usize;
            if suppressed[j] || categories.is_some_and(|ids| ids[i] != ids[j]) {
                continue;
            }
            let b = &coords[j * 4..][..4];
            let w = max(T::from(0), min(a[2], b[2]) - max(a[0], b[0]));
            let h = max(T::from(0), min(a[3], b[3]) - max(a[1], b[1]));
            let intersection = w * h;
            let overlap = intersection / (areas[i] + areas[j] - intersection);
            suppressed[j] = overlap.into() > threshold;
        }
    }
    keep
}
