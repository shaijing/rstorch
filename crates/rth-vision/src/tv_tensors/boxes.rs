use rth::{Device, Kind, Result, Tensor};

use super::{coordinate_kind, invalid, select_rows, validate_canvas};

/// Coordinate format of an upright or rotated rectangle. Angles are measured
/// in degrees, counterclockwise in image coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoxFormat {
    Xyxy,
    Xywh,
    Cxcywh,
    Xywhr,
    Cxcywhr,
    Xyxyxyxy,
}

impl BoxFormat {
    pub(crate) fn rotated(self) -> bool {
        matches!(self, Self::Xywhr | Self::Cxcywhr | Self::Xyxyxyxy)
    }

    fn columns(self) -> i64 {
        match self {
            Self::Xywhr | Self::Cxcywhr => 5,
            Self::Xyxyxyxy => 8,
            _ => 4,
        }
    }
}

/// Spatial clipping applied by transforms that move or warp boxes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ClampingMode {
    None,
    /// Preserve a rotated rectangle enclosing its intersection with the canvas.
    #[default]
    Soft,
    /// Keep the rotated rectangle inside the canvas.
    Hard,
}

#[derive(Debug)]
pub struct BoundingBoxes {
    tensor: Tensor,
    format: BoxFormat,
    canvas: [i64; 2],
    clamping: ClampingMode,
}

impl BoundingBoxes {
    pub fn new(tensor: Tensor, format: BoxFormat, canvas_size: [i64; 2]) -> Result<Self> {
        validate_canvas(canvas_size)?;
        coordinate_kind(&tensor)?;
        let tensor = match tensor.size().as_slice() {
            [columns] if *columns == format.columns() => tensor.f_unsqueeze(0)?,
            [_, columns] if *columns == format.columns() => tensor,
            _ => return Err(invalid("bounding box shape does not match its format")),
        };
        Ok(Self { tensor, format, canvas: canvas_size, clamping: ClampingMode::default() })
    }

    pub fn with_clamping_mode(mut self, clamping: ClampingMode) -> Self {
        self.clamping = clamping;
        self
    }

    pub fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    pub fn into_tensor(self) -> Tensor {
        self.tensor
    }

    pub fn format(&self) -> BoxFormat {
        self.format
    }

    pub fn canvas_size(&self) -> [i64; 2] {
        self.canvas
    }

    pub fn clamping_mode(&self) -> ClampingMode {
        self.clamping
    }

    pub fn shallow_clone(&self) -> Self {
        Self {
            tensor: self.tensor.shallow_clone(),
            format: self.format,
            canvas: self.canvas,
            clamping: self.clamping,
        }
    }

    /// Converts coordinates within the upright or rotated format family.
    pub fn convert(&self, format: BoxFormat) -> Result<Self> {
        if format == self.format {
            return Ok(self.shallow_clone());
        }
        if format.rotated() != self.format.rotated() {
            return Err(invalid("cannot convert between upright and rotated box formats"));
        }
        let working = self.tensor.f_to_kind(coordinate_kind(&self.tensor)?)?;
        let tensor = if format.rotated() {
            let points = rotated_corners(&working, self.format)?;
            rotated_from_corners(&points, format)?
        } else {
            let [x0, y0, x1, y1] = upright_coordinates(&working, self.format)?;
            upright_from_coordinates([&x0, &y0, &x1, &y1], format)?
        };
        Ok(Self::new(tensor.f_to_kind(self.tensor.f_kind()?)?, format, self.canvas)?
            .with_clamping_mode(self.clamping))
    }

    pub fn clamp(&self) -> Result<Self> {
        if self.clamping == ClampingMode::None || self.tensor.numel() == 0 {
            return Ok(self.shallow_clone());
        }
        let [h, w] = self.canvas;
        let tensor = if self.format.rotated() {
            let points = self.corners()?;
            let flat = points.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?;
            let coordinates = Vec::<f64>::try_from(flat)?;
            let fitted: Vec<f64> = coordinates
                .chunks_exact(8)
                .flat_map(|coords| {
                    let corners = std::array::from_fn(|i| [coords[2 * i], coords[2 * i + 1]]);
                    clamp_rotated(corners, [h as f64, w as f64], self.clamping)
                })
                .flatten()
                .collect();
            let points = Tensor::f_from_slice(&fitted)?
                .f_to_device(self.tensor.device())?
                .f_to_kind(points.f_kind()?)?
                .f_reshape([-1, 4, 2])?;
            rotated_from_corners(&points, self.format)?
        } else {
            let input = self.tensor.f_to_kind(coordinate_kind(&self.tensor)?)?;
            let [x0, y0, x1, y1] = upright_coordinates(&input, self.format)?;
            upright_from_coordinates(
                [&x0.f_clamp(0, w)?, &y0.f_clamp(0, h)?, &x1.f_clamp(0, w)?, &y1.f_clamp(0, h)?],
                self.format,
            )?
        };
        Ok(Self::new(tensor.f_to_kind(self.tensor.f_kind()?)?, self.format, self.canvas)?
            .with_clamping_mode(self.clamping))
    }

    /// A row is valid when its size, area and coordinates fit the canvas.
    pub fn valid_mask(&self, min_size: f64, min_area: f64) -> Result<Tensor> {
        if !min_size.is_finite() || !min_area.is_finite() || min_size <= 0.0 || min_area <= 0.0 {
            return Err(invalid("minimum box size and area must be positive and finite"));
        }
        let corners = self.corners()?;
        let p = |index| corners.f_select(1, index);
        let (width, height) = if self.format.rotated() {
            (length(&p(1)?.f_sub(&p(0)?)?)?, length(&p(3)?.f_sub(&p(0)?)?)?)
        } else {
            (
                p(1)?.f_select(-1, 0)?.f_sub(&p(0)?.f_select(-1, 0)?)?,
                p(3)?.f_select(-1, 1)?.f_sub(&p(0)?.f_select(-1, 1)?)?,
            )
        };
        let [h, w] = self.canvas;
        let x = corners.f_select(-1, 0)?;
        let y = corners.f_select(-1, 1)?;
        let inside = x
            .f_ge(0)?
            .f_logical_and(&x.f_le(w)?)?
            .f_logical_and(&y.f_ge(0)?)?
            .f_logical_and(&y.f_le(h)?)?
            .f_all_dim(1, false)?;
        width
            .f_ge(min_size)?
            .f_logical_and(&height.f_ge(min_size)?)?
            .f_logical_and(&width.f_mul(&height)?.f_ge(min_area)?)?
            .f_logical_and(&inside)
    }

    pub fn sanitize(&self, min_size: f64, min_area: f64) -> Result<(Self, Tensor)> {
        let valid = self.valid_mask(min_size, min_area)?;
        let kept = self.select(&valid.f_nonzero()?.f_squeeze_dim(1)?)?;
        Ok((kept, valid))
    }

    pub(crate) fn select(&self, indices: &Tensor) -> Result<Self> {
        Ok(Self::new(select_rows(&self.tensor, indices)?, self.format, self.canvas)?
            .with_clamping_mode(self.clamping))
    }

    /// Corners in clockwise order, starting from the box's top-left corner.
    pub(crate) fn corners(&self) -> Result<Tensor> {
        let working = self.tensor.f_to_kind(coordinate_kind(&self.tensor)?)?;
        if self.format.rotated() {
            return rotated_corners(&working, self.format);
        }
        let [x0, y0, x1, y1] = upright_coordinates(&working, self.format)?;
        Tensor::f_stack(
            &[
                Tensor::f_stack(&[&x0, &y0], -1)?,
                Tensor::f_stack(&[&x1, &y0], -1)?,
                Tensor::f_stack(&[&x1, &y1], -1)?,
                Tensor::f_stack(&[&x0, &y1], -1)?,
            ],
            1,
        )
    }

    pub(crate) fn transform_corners(
        &self,
        corners: &Tensor,
        canvas: [i64; 2],
        clip: bool,
    ) -> Result<Self> {
        let tensor = if self.format.rotated() {
            rotated_from_corners(corners, self.format)?
        } else {
            let min = corners.f_amin([1], false)?;
            let max = corners.f_amax([1], false)?;
            upright_from_coordinates(
                [
                    &min.f_select(-1, 0)?,
                    &min.f_select(-1, 1)?,
                    &max.f_select(-1, 0)?,
                    &max.f_select(-1, 1)?,
                ],
                self.format,
            )?
        };
        let boxes = Self::new(tensor, self.format, canvas)?.with_clamping_mode(self.clamping);
        let boxes = if clip { boxes.clamp()? } else { boxes };
        Ok(Self { tensor: boxes.tensor.f_to_kind(self.tensor.f_kind()?)?, ..boxes })
    }
}

fn upright_coordinates(tensor: &Tensor, format: BoxFormat) -> Result<[Tensor; 4]> {
    let a = tensor.f_select(-1, 0)?;
    let b = tensor.f_select(-1, 1)?;
    let c = tensor.f_select(-1, 2)?;
    let d = tensor.f_select(-1, 3)?;
    match format {
        BoxFormat::Xyxy => Ok([a, b, c, d]),
        BoxFormat::Xywh => Ok([a.shallow_clone(), b.shallow_clone(), a.f_add(&c)?, b.f_add(&d)?]),
        BoxFormat::Cxcywh => {
            let w = c.f_div_scalar(2.0)?;
            let h = d.f_div_scalar(2.0)?;
            Ok([a.f_sub(&w)?, b.f_sub(&h)?, a.f_add(&w)?, b.f_add(&h)?])
        }
        _ => Err(invalid("expected an upright box format")),
    }
}

fn upright_from_coordinates([x0, y0, x1, y1]: [&Tensor; 4], format: BoxFormat) -> Result<Tensor> {
    match format {
        BoxFormat::Xyxy => Tensor::f_stack(&[x0, y0, x1, y1], -1),
        BoxFormat::Xywh => Tensor::f_stack(&[x0, y0, &x1.f_sub(x0)?, &y1.f_sub(y0)?], -1),
        BoxFormat::Cxcywh => Tensor::f_stack(
            &[
                x0.f_add(x1)?.f_div_scalar(2.0)?,
                y0.f_add(y1)?.f_div_scalar(2.0)?,
                x1.f_sub(x0)?,
                y1.f_sub(y0)?,
            ],
            -1,
        ),
        _ => Err(invalid("expected an upright box format")),
    }
}

fn rotated_corners(tensor: &Tensor, format: BoxFormat) -> Result<Tensor> {
    if format == BoxFormat::Xyxyxyxy {
        return tensor.f_reshape([-1, 4, 2]);
    }
    let mut origin = tensor.f_narrow(-1, 0, 2)?;
    let width = tensor.f_select(-1, 2)?;
    let height = tensor.f_select(-1, 3)?;
    let angle = tensor.f_select(-1, 4)?.f_mul_scalar(std::f64::consts::PI / 180.0)?;
    let cos = angle.f_cos()?;
    let sin = angle.f_sin()?;
    let across = Tensor::f_stack(&[width.f_mul(&cos)?, width.f_mul(&sin)?.f_neg()?], -1)?;
    let down = Tensor::f_stack(&[height.f_mul(&sin)?, height.f_mul(&cos)?], -1)?;
    if format == BoxFormat::Cxcywhr {
        origin = origin.f_sub(&across.f_add(&down)?.f_div_scalar(2.0)?)?;
    }
    let right = origin.f_add(&across)?;
    Tensor::f_stack(&[&origin, &right, &right.f_add(&down)?, &origin.f_add(&down)?], 1)
}

fn rotated_from_corners(corners: &Tensor, format: BoxFormat) -> Result<Tensor> {
    if format == BoxFormat::Xyxyxyxy {
        return corners.f_reshape([-1, 8]);
    }
    let origin = corners.f_select(1, 0)?;
    let right = corners.f_select(1, 1)?;
    let across = right.f_sub(&origin)?;
    let down = corners.f_select(1, 2)?.f_sub(&right)?;
    let angle = across
        .f_select(-1, 1)?
        .f_neg()?
        .f_atan2(&across.f_select(-1, 0)?)?
        .f_mul_scalar(180.0 / std::f64::consts::PI)?;
    let position = if format == BoxFormat::Cxcywhr {
        origin.f_add(&corners.f_select(1, 2)?)?.f_div_scalar(2.0)?
    } else {
        origin
    };
    Tensor::f_cat(&[position, Tensor::f_stack(&[length(&across)?, length(&down)?, angle], -1)?], -1)
}

fn length(vector: &Tensor) -> Result<Tensor> {
    vector.f_select(-1, 0)?.f_hypot(&vector.f_select(-1, 1)?)
}

type Point = [f64; 2];

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn interpolate(a: Point, b: Point, fraction: f64) -> Point {
    std::array::from_fn(|i| a[i] + fraction * (b[i] - a[i]))
}

fn clip_polygon(polygon: &[Point], axis: usize, limit: f64, sign: f64) -> Vec<Point> {
    let inside = |p: Point| sign * (p[axis] - limit) >= 0.0;
    let mut output = Vec::new();
    if let Some(&last) = polygon.last() {
        let mut prev = last;
        for &next in polygon {
            if inside(prev) != inside(next) {
                output.push(interpolate(
                    prev,
                    next,
                    (limit - prev[axis]) / (next[axis] - prev[axis]),
                ));
            }
            if inside(next) {
                output.push(next);
            }
            prev = next;
        }
    }
    output
}

// Intersect with the canvas and retain the orientation. Soft clamping fits
// bounds in the two local axes. Hard clamping scales those bounds about their
// center to fit entirely within the canvas.
fn clamp_rotated(corners: [Point; 4], [height, width]: [f64; 2], mode: ClampingMode) -> [Point; 4] {
    let inside = |p: Point| p[0] >= 0.0 && p[0] <= width && p[1] >= 0.0 && p[1] <= height;
    if corners.into_iter().all(inside) || corners.iter().flatten().any(|value| !value.is_finite()) {
        return corners;
    }
    let mut polygon = corners.to_vec();
    for (axis, limit, sign) in [(0, 0.0, 1.0), (0, width, -1.0), (1, 0.0, 1.0), (1, height, -1.0)] {
        polygon = clip_polygon(&polygon, axis, limit, sign);
    }
    if polygon.is_empty() {
        let [x, y] = corners[0];
        return [[x.clamp(0.0, width), y.clamp(0.0, height)]; 4];
    }
    let p = corners[0];
    let dx = [corners[1][0] - p[0], corners[1][1] - p[1]];
    let width_axis = dx[0].hypot(dx[1]);
    if width_axis == 0.0 {
        return [polygon[0]; 4];
    }
    let u = [dx[0] / width_axis, dx[1] / width_axis];
    let v = [-u[1], u[0]];
    let bounds = |axis| {
        polygon
            .iter()
            .map(|&point| dot(point, axis))
            .fold([f64::INFINITY, f64::NEG_INFINITY], |[low, high], coord| {
                [low.min(coord), high.max(coord)]
            })
    };
    let [u0, u1] = bounds(u);
    let [v0, v1] = bounds(v);
    let compose = |a: f64, b: f64| [a * u[0] + b * v[0], a * u[1] + b * v[1]];
    let fitted = [compose(u0, v0), compose(u1, v0), compose(u1, v1), compose(u0, v1)];
    if mode == ClampingMode::Soft {
        return fitted;
    }
    // The centroid of the clipped polygon sits inside the original box
    // and canvas even when the center of its oriented bounds does not.
    let center = polygon
        .iter()
        .fold([0.0; 2], |[x, y], &[a, b]| [x + a, y + b])
        .map(|coordinate| coordinate / polygon.len() as f64);
    let cu = dot(center, u);
    let cv = dot(center, v);
    let du = (cu - u0).min(u1 - cu).max(0.0);
    let dv = (cv - v0).min(v1 - cv).max(0.0);
    let fitted = [
        compose(cu - du, cv - dv),
        compose(cu + du, cv - dv),
        compose(cu + du, cv + dv),
        compose(cu - du, cv + dv),
    ];
    let mut scale = 1.0f64;
    for corner in fitted {
        for (i, max) in [width, height].into_iter().enumerate() {
            let delta = corner[i] - center[i];
            if delta < 0.0 {
                scale = scale.min(-center[i] / delta);
            } else if delta > 0.0 {
                scale = scale.min((max - center[i]) / delta);
            }
        }
    }
    fitted.map(|point| interpolate(center, point, scale))
}

/// Refit the four transformed vertices to an oriented rectangle. A
/// minimum-area enclosing rectangle has one edge along the convex hull, so
/// each of the four transformed edges supplies a candidate orientation.
pub(crate) fn fit_rectangle(corners: &Tensor) -> Result<Tensor> {
    let mut best = corners.shallow_clone();
    let mut best_area = corners.f_select(1, 0)?.f_select(1, 0)?.f_full_like(f64::INFINITY)?;
    let reference = corners.f_select(1, 1)?.f_sub(&corners.f_select(1, 0)?)?;
    for index in 0..4 {
        let vector = corners.f_select(1, (index + 1) % 4)?.f_sub(&corners.f_select(1, index)?)?;
        let magnitude = length(&vector)?;
        let denominator = magnitude.f_clamp_min(1e-30)?.f_unsqueeze(-1)?;
        let axis = vector.f_div(&denominator)?;
        let perpendicular = |axis: &Tensor| {
            Tensor::f_stack(&[axis.f_select(-1, 1)?.f_neg()?, axis.f_select(-1, 0)?], -1)
        };
        let dot = |axis: &Tensor| {
            reference.f_mul(axis)?.f_sum_dim_intlist([-1i64].as_slice(), true, None)
        };
        let other = perpendicular(&axis)?;
        let closer = dot(&axis)?.f_abs()?.f_ge_tensor(&dot(&other)?.f_abs()?)?;
        let axis = axis.f_where_self(&closer, &other)?;
        let axis = axis.f_neg()?.f_where_self(&dot(&axis)?.f_lt(0)?, &axis)?;
        let perpendicular = perpendicular(&axis)?;
        let project = |axis: &Tensor| {
            corners.f_mul(&axis.f_unsqueeze(1)?)?.f_sum_dim_intlist([-1i64].as_slice(), false, None)
        };
        let across = project(&axis)?;
        let down = project(&perpendicular)?;
        let [a0, a1] = [across.f_amin([1], false)?, across.f_amax([1], false)?];
        let [b0, b1] = [down.f_amin([1], false)?, down.f_amax([1], false)?];
        let area = a1.f_sub(&a0)?.f_mul(&b1.f_sub(&b0)?)?;
        let choose = area.f_lt_tensor(&best_area)?.f_logical_and(&magnitude.f_gt(1e-30)?)?;
        best_area = area.f_where_self(&choose, &best_area)?;
        let along = Tensor::f_stack(&[&a0, &a1, &a1, &a0], 1)?.f_unsqueeze(-1)?;
        let cross = Tensor::f_stack(&[&b0, &b0, &b1, &b1], 1)?.f_unsqueeze(-1)?;
        let candidate = along
            .f_mul(&axis.f_unsqueeze(1)?)?
            .f_add(&cross.f_mul(&perpendicular.f_unsqueeze(1)?)?)?;
        best = candidate.f_where_self(&choose.f_reshape([-1, 1, 1])?, &best)?;
    }
    Ok(best)
}
