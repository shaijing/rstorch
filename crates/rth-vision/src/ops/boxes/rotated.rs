use super::{columns, BoxFormat};
use rth::{Device, Kind, Result, RthError, Tensor};

fn origin(boxes: &Tensor, centered: bool) -> Result<Tensor> {
    let coords = boxes.f_narrow(-1, 0, 2)?;
    if !centered {
        return Ok(coords);
    }
    let (across, down) = edges(boxes)?;
    coords.f_sub(&across.f_add(&down)?.f_div_scalar(2.0)?)
}

fn edges(boxes: &Tensor) -> Result<(Tensor, Tensor)> {
    let width = boxes.f_select(-1, 2)?;
    let height = boxes.f_select(-1, 3)?;
    let angle = boxes.f_select(-1, 4)?.f_mul_scalar(std::f64::consts::PI)?.f_div_scalar(180.0)?;
    let (cos, sin) = (angle.f_cos()?, angle.f_sin()?);
    let across = Tensor::f_stack(&[width.f_mul(&cos)?, width.f_mul(&sin)?.f_neg()?], -1)?;
    let down = Tensor::f_stack(&[height.f_mul(&sin)?, height.f_mul(&cos)?], -1)?;
    Ok((across, down))
}

pub(super) fn convert(boxes: &Tensor, from: BoxFormat, to: BoxFormat) -> Result<Tensor> {
    use BoxFormat::{Cxcywhr, Xywhr, Xyxyxyxy};
    let kind = boxes.f_kind()?;
    // Reference conversions keep the original dtype, including intermediate
    // top-left coordinates used by center-to-corner conversions.
    if from == Cxcywhr && to == Xyxyxyxy {
        return convert(&convert(boxes, from, Xywhr)?, Xywhr, to);
    }
    if from == Xyxyxyxy && to == Cxcywhr {
        return convert(&convert(boxes, from, Xywhr)?, Xywhr, to);
    }
    let result = match (from, to) {
        (Cxcywhr, Xywhr) => Tensor::f_cat(&[origin(boxes, true)?, boxes.f_narrow(-1, 2, 3)?], -1)?,
        (Xywhr, Cxcywhr) => {
            let (across, down) = edges(boxes)?;
            let center = origin(boxes, false)?.f_add(&across.f_add(&down)?.f_div_scalar(2.0)?)?;
            Tensor::f_cat(&[center, boxes.f_narrow(-1, 2, 3)?], -1)?
        }
        (Xywhr, Xyxyxyxy) => {
            let top_left = origin(boxes, false)?;
            let (across, down) = edges(boxes)?;
            let top_right = top_left.f_add(&across)?;
            Tensor::f_cat(
                &[&top_left, &top_right, &top_right.f_add(&down)?, &top_left.f_add(&down)?],
                -1,
            )?
        }
        (Xyxyxyxy, Xywhr) => {
            let top_left = boxes.f_narrow(-1, 0, 2)?;
            let across = boxes.f_narrow(-1, 2, 2)?.f_sub(&top_left)?;
            let down = boxes.f_narrow(-1, 4, 2)?.f_sub(&boxes.f_narrow(-1, 2, 2)?)?;
            let length = |v: &Tensor| v.f_select(-1, 0)?.f_hypot(&v.f_select(-1, 1)?);
            let angle = across
                .f_select(-1, 1)?
                .f_neg()?
                .f_atan2(&across.f_select(-1, 0)?)?
                .f_mul_scalar(180.0)?
                .f_div_scalar(std::f64::consts::PI)?;
            Tensor::f_cat(
                &[top_left, Tensor::f_stack(&[length(&across)?, length(&down)?, angle], -1)?],
                -1,
            )?
        }
        _ => unreachable!(),
    };
    let result = if matches!(kind, Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double) {
        result
    } else {
        result.f_round()?
    };
    result.f_to_kind(kind)
}

pub(super) fn iou(a: &Tensor, b: &Tensor, format: BoxFormat) -> Result<Tensor> {
    let n = a.size()[0];
    let m = b.size()[0];
    if a.size() != [n, columns(format)]
        || b.size() != [m, columns(format)]
        || a.device() != b.device()
    {
        return Err(RthError::Shape("rotated IoU requires rank-two boxes on one device".into()));
    }
    let kind = a.f_kind()?;
    if kind != b.f_kind()? || !matches!(kind, Kind::Float | Kind::Double) {
        return Err(RthError::Kind(
            "rotated IoU requires matching float32 or float64 inputs".into(),
        ));
    }
    let host = |input: &Tensor| {
        let boxes = if format == BoxFormat::Cxcywhr {
            input.shallow_clone()
        } else {
            convert(input, format, BoxFormat::Cxcywhr)?
        };
        Vec::<f64>::try_from(
            boxes.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?,
        )
    };
    let device = a.device();
    let a = host(a)?;
    let b = host(b)?;
    let left: Vec<_> = a.chunks_exact(5).map(Rectangle::from).collect();
    let right: Vec<_> = b.chunks_exact(5).map(Rectangle::from).collect();
    let count = n
        .checked_mul(m)
        .ok_or_else(|| RthError::Shape("rotated IoU output is too large".into()))?;
    let mut values = Vec::new();
    values.try_reserve_exact(count as usize).map_err(std::io::Error::other)?;
    let mut polygon = Vec::with_capacity(8);
    let mut clipped = Vec::with_capacity(8);
    for left in &left {
        for right in &right {
            values.push(overlap(left, right, &mut polygon, &mut clipped));
        }
    }
    Tensor::f_from_slice(&values)?.f_reshape([n, m])?.f_to_kind(kind)?.f_to_device(device)
}

type Point = [f64; 2];

struct Rectangle {
    center: Point,
    corners: [Point; 4],
    area: f64,
}

impl From<&[f64]> for Rectangle {
    fn from(box_data: &[f64]) -> Self {
        let (sin, cos) = box_data[4].to_radians().sin_cos();
        let (w, h) = (box_data[2], box_data[3]);
        let corners = [[-w, -h], [w, -h], [w, h], [-w, h]]
            .map(|[x, y]| [(x * cos + y * sin) / 2.0, (-x * sin + y * cos) / 2.0]);
        Self { center: [box_data[0], box_data[1]], corners, area: w * h }
    }
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn cross([ux, uy]: Point, [vx, vy]: Point) -> f64 {
    ux * vy - uy * vx
}

fn overlap(
    left: &Rectangle,
    right: &Rectangle,
    polygon: &mut Vec<Point>,
    clipped: &mut Vec<Point>,
) -> f64 {
    if left.area <= 0.0 || right.area <= 0.0 {
        return 0.0;
    }
    // Translate to the first rectangle's center before clipping. This avoids
    // cancellation in the area calculation for coordinates far from the origin.
    let offset = sub(right.center, left.center);
    let clip = right.corners.map(|[x, y]| [x + offset[0], y + offset[1]]);
    polygon.clear();
    clipped.clear();
    polygon.extend(left.corners);
    for side in 0..4 {
        let origin = clip[side];
        let edge = sub(clip[(side + 1) % 4], origin);
        let signed_distance = |point| cross(edge, sub(point, origin));
        let Some(&mut_last) = polygon.last() else { return 0.0 };
        let mut last = mut_last;
        let mut before = signed_distance(last);
        for &current in polygon.iter() {
            let after = signed_distance(current);
            if (before >= 0.0) != (after >= 0.0) {
                let t = before / (before - after);
                clipped.push([
                    last[0] + t * (current[0] - last[0]),
                    last[1] + t * (current[1] - last[1]),
                ]);
            }
            if after >= 0.0 {
                clipped.push(current);
            }
            last = current;
            before = after;
        }
        std::mem::swap(polygon, clipped);
        clipped.clear();
    }
    let area = polygon
        .iter()
        .zip(polygon.iter().cycle().skip(1))
        .map(|(&a, &b)| cross(a, b))
        .sum::<f64>()
        .abs()
        / 2.0;
    let intersection = area.min(left.area).min(right.area);
    intersection / (left.area + right.area - intersection)
}
