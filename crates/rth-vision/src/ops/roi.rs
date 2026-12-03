//! Region-of-interest pooling on NCHW feature maps.
//!
//! These operators differentiate feature values. RoI coordinates and level
//! assignment are discrete inputs, as in torchvision's native operators.

use rth::{Device, Kind, Result, RthError, Tensor};

/// Packed rows have the order `[batch_index, x1, y1, x2, y2]`.
/// Per-image rows have the order `[x1, y1, x2, y2]`.
#[derive(Clone, Copy)]
pub enum RoiBoxes<'a> {
    Packed(&'a Tensor),
    PerImage(&'a [Tensor]),
}

impl<'a> From<&'a Tensor> for RoiBoxes<'a> {
    fn from(boxes: &'a Tensor) -> Self {
        Self::Packed(boxes)
    }
}

impl<'a> From<&'a [Tensor]> for RoiBoxes<'a> {
    fn from(boxes: &'a [Tensor]) -> Self {
        Self::PerImage(boxes)
    }
}

impl<'a> From<&'a Vec<Tensor>> for RoiBoxes<'a> {
    fn from(boxes: &'a Vec<Tensor>) -> Self {
        Self::PerImage(boxes)
    }
}

impl<'a, const N: usize> From<&'a [Tensor; N]> for RoiBoxes<'a> {
    fn from(boxes: &'a [Tensor; N]) -> Self {
        Self::PerImage(boxes)
    }
}

#[derive(Clone, Copy)]
struct Roi {
    batch: i64,
    corners: [f64; 4],
}

fn invalid(message: impl Into<String>) -> RthError {
    RthError::Shape(message.into())
}

fn is_float(kind: Kind) -> bool {
    matches!(kind, Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16)
}

fn feature_shape(input: &Tensor) -> Result<[i64; 4]> {
    let shape = input.size();
    let [n, c, h, w] = shape.as_slice() else {
        return Err(invalid("RoI pooling expects an NCHW feature tensor"));
    };
    if !is_float(input.f_kind()?) {
        return Err(invalid("RoI pooling expects a floating-point feature tensor"));
    }
    Ok([*n, *c, *h, *w])
}

fn roi_values(tensor: &Tensor, columns: i64, device: Device) -> Result<Vec<f64>> {
    let size = tensor.size();
    if size.len() != 2 || size[1] != columns {
        return Err(invalid(format!("expected RoIs of shape [N, {columns}]")));
    }
    if !is_float(tensor.f_kind()?) || tensor.device() != device {
        return Err(invalid("RoIs must be floating point and on the feature's device"));
    }
    let values = Vec::<f64>::try_from(
        tensor.f_to_device(Device::Cpu)?.f_to_kind(Kind::Double)?.f_reshape([-1])?,
    )?;
    if !values.iter().all(|value| value.is_finite()) {
        return Err(invalid("RoI coordinates and batch indices must be finite"));
    }
    Ok(values)
}

fn read_rois(boxes: RoiBoxes<'_>, batch_size: i64, device: Device) -> Result<Vec<Roi>> {
    let mut rois = Vec::new();
    match boxes {
        RoiBoxes::Packed(boxes) => {
            for row in roi_values(boxes, 5, device)?.chunks_exact(5) {
                let batch = row[0];
                if batch.fract() != 0.0 || batch < 0.0 || batch >= batch_size as f64 {
                    return Err(invalid("RoI batch index must be an integer in range"));
                }
                rois.push(Roi { batch: batch as i64, corners: [row[1], row[2], row[3], row[4]] });
            }
        }
        RoiBoxes::PerImage(boxes) => {
            if boxes.len() != batch_size as usize {
                return Err(invalid("expected one RoI tensor per image in the batch"));
            }
            for (batch, boxes) in boxes.iter().enumerate() {
                for row in roi_values(boxes, 4, device)?.chunks_exact(4) {
                    rois.push(Roi {
                        batch: batch as i64,
                        corners: [row[0], row[1], row[2], row[3]],
                    });
                }
            }
        }
    }
    Ok(rois)
}

fn validate_options([h, w]: [i64; 2], scale: f64) -> Result<i64> {
    if h <= 0 || w <= 0 || !scale.is_finite() || scale <= 0.0 {
        return Err(invalid("expected positive output dimensions and spatial scale"));
    }
    h.checked_mul(w).ok_or_else(|| invalid("RoI output dimensions overflow"))
}

fn scaled_corners(roi: &Roi, scale: f64, offset: f64, kind: Kind) -> Result<[f64; 4]> {
    let coordinates = if kind == Kind::Double {
        roi.corners.map(|value| value * scale - offset)
    } else {
        roi.corners.map(|value| ((value as f32) * scale as f32 - offset as f32) as f64)
    };
    if !coordinates.iter().all(|value| value.is_finite()) {
        return Err(invalid("scaled RoI coordinates must be finite"));
    }
    Ok(coordinates)
}

fn zero_linked(input: &Tensor, shape: [i64; 4]) -> Result<Tensor> {
    // Summing an empty view creates a zero with an autograd edge, even if
    // the features themselves contain infinities or NaNs.
    let zero = input.f_narrow(0, 0, 0)?.f_sum(input.f_kind()?)?;
    Tensor::f_zeros(shape, (input.f_kind()?, input.device()))?.f_add(&zero)
}

/// Average pools bilinearly interpolated samples from each RoI.
pub fn roi_align<'a>(
    input: &Tensor,
    boxes: impl Into<RoiBoxes<'a>>,
    output_size: [i64; 2],
    spatial_scale: f64,
    sampling_ratio: i64,
    aligned: bool,
) -> Result<Tensor> {
    let [batch, _, _, _] = feature_shape(input)?;
    let rois = read_rois(boxes.into(), batch, input.device())?;
    align(input, &rois, output_size, spatial_scale, sampling_ratio, aligned, false)
}

/// RoI Align with one group of channels per pooled output bin.
pub fn ps_roi_align<'a>(
    input: &Tensor,
    boxes: impl Into<RoiBoxes<'a>>,
    output_size: [i64; 2],
    spatial_scale: f64,
    sampling_ratio: i64,
) -> Result<Tensor> {
    let [batch, _, _, _] = feature_shape(input)?;
    let rois = read_rois(boxes.into(), batch, input.device())?;
    align(input, &rois, output_size, spatial_scale, sampling_ratio, true, true)
}

fn align(
    input: &Tensor,
    rois: &[Roi],
    size: [i64; 2],
    scale: f64,
    sampling_ratio: i64,
    aligned: bool,
    position_sensitive: bool,
) -> Result<Tensor> {
    let [_, channels, height, width] = feature_shape(input)?;
    let bins = validate_options(size, scale)?;
    let [oh, ow] = size;
    let output_channels = pooled_channels(channels, bins, position_sensitive)?;
    let [h, w] = [height, width];
    if rois.is_empty() || output_channels == 0 {
        return zero_linked(input, [rois.len() as i64, output_channels, oh, ow]);
    }
    if h == 0 || w == 0 {
        return Err(invalid("nonempty RoIs require nonempty feature dimensions"));
    }
    let kind = input.f_kind()?;
    let work_kind = if kind == Kind::Double { kind } else { Kind::Float };
    let features = input.f_to_kind(work_kind)?;
    let mut output = Vec::with_capacity(rois.len());
    for roi in rois {
        let [x1, y1, x2, y2] =
            scaled_corners(roi, scale, if aligned { 0.5 } else { 0.0 }, work_kind)?;
        let mut rh = y2 - y1;
        let mut rw = x2 - x1;
        if !aligned {
            rh = rh.max(1.0);
            rw = rw.max(1.0);
        }
        let gy = if sampling_ratio > 0 { sampling_ratio } else { (rh / oh as f64).ceil() as i64 };
        let gx = if sampling_ratio > 0 { sampling_ratio } else { (rw / ow as f64).ceil() as i64 };
        if gy <= 0 || gx <= 0 {
            output.push(zero_linked(&features, [1, output_channels, oh, ow])?.f_squeeze_dim(0)?);
            continue;
        }
        let rows =
            oh.checked_mul(gy).ok_or_else(|| invalid("RoI sampling grid height overflows"))?;
        let cols =
            ow.checked_mul(gx).ok_or_else(|| invalid("RoI sampling grid width overflows"))?;
        rows.checked_mul(cols)
            .and_then(|n| n.checked_mul(output_channels.max(2)))
            .ok_or_else(|| invalid("RoI sampling grid size overflows"))?;
        let options = (work_kind, input.device());
        let sample_axis = |start: f64, extent: f64, bins: i64, samples: i64| -> Result<Tensor> {
            let bin_size = extent / bins as f64;
            let coarse = Tensor::f_arange(bins, options)?.f_mul_scalar(bin_size)?.f_unsqueeze(1)?;
            let fine = Tensor::f_arange(samples, options)?
                .f_add_scalar(0.5)?
                .f_mul_scalar(bin_size / samples as f64)?;
            coarse.f_add_scalar(start)?.f_add(&fine)?.f_reshape([-1])
        };
        let ys = sample_axis(y1, rh, oh, gy)?;
        let xs = sample_axis(x1, rw, ow, gx)?;
        let inside_y = ys.f_ge(-1.0)?.f_logical_and(&ys.f_le(h)?)?.f_unsqueeze(1)?;
        let inside_x = xs.f_ge(-1.0)?.f_logical_and(&xs.f_le(w)?)?.f_unsqueeze(0)?;
        let inside = inside_y.f_logical_and(&inside_x)?;
        // Border sampling reproduces the partial clamp of RoI Align. The
        // validity mask zeroes samples farther than one pixel outside.
        let ys = ys.f_add_scalar(0.5)?.f_mul_scalar(2.0 / h as f64)?.f_sub_scalar(1.0)?;
        let xs = xs.f_add_scalar(0.5)?.f_mul_scalar(2.0 / w as f64)?.f_sub_scalar(1.0)?;
        let grid = Tensor::f_stack(
            &[
                xs.f_unsqueeze(0)?.f_expand([rows, cols], false)?,
                ys.f_unsqueeze(1)?.f_expand([rows, cols], false)?,
            ],
            -1,
        )?;
        let source = features.f_select(0, roi.batch)?;
        let pooled = if position_sensitive {
            let grid = grid
                .f_reshape([oh, gy, ow, gx, 2])?
                .f_permute([0, 2, 1, 3, 4])?
                .f_reshape([bins, gy, gx, 2])?;
            let valid = inside
                .f_reshape([oh, gy, ow, gx])?
                .f_permute([0, 2, 1, 3])?
                .f_reshape([bins, 1, gy, gx])?;
            let source = source.f_reshape([output_channels, bins, h, w])?.f_transpose(0, 1)?;
            source
                .f_grid_sampler(&grid, 0, 1, false)?
                .f_masked_fill(&valid.f_logical_not()?, 0.0)?
                .f_mean_dim([-2, -1].as_slice(), false, work_kind)?
                .f_transpose(0, 1)?
                .f_reshape([output_channels, oh, ow])?
        } else {
            source
                .f_unsqueeze(0)?
                .f_grid_sampler(&grid.f_unsqueeze(0)?, 0, 1, false)?
                .f_masked_fill(&inside.f_logical_not()?, 0.0)?
                .f_reshape([output_channels, oh, gy, ow, gx])?
                .f_mean_dim([2, 4].as_slice(), false, work_kind)?
        };
        output.push(pooled);
    }
    Tensor::f_stack(&output, 0)?.f_to_kind(kind)
}

fn pooled_channels(channels: i64, bins: i64, position_sensitive: bool) -> Result<i64> {
    if !position_sensitive {
        return Ok(channels);
    }
    if channels % bins != 0 {
        return Err(invalid(
            "position-sensitive pooling requires channels divisible by output height × width",
        ));
    }
    Ok(channels / bins)
}

/// Max pools each bin of the quantized RoI.
pub fn roi_pool<'a>(
    input: &Tensor,
    boxes: impl Into<RoiBoxes<'a>>,
    output_size: [i64; 2],
    spatial_scale: f64,
) -> Result<Tensor> {
    pool(input, boxes.into(), output_size, spatial_scale, false)
}

/// Average pools quantized RoI bins from their dedicated channel groups.
///
/// Backpropagation follows the forward bin boundaries, including when a
/// window touches the last feature row or column.
pub fn ps_roi_pool<'a>(
    input: &Tensor,
    boxes: impl Into<RoiBoxes<'a>>,
    output_size: [i64; 2],
    spatial_scale: f64,
) -> Result<Tensor> {
    pool(input, boxes.into(), output_size, spatial_scale, true)
}

fn pool(
    input: &Tensor,
    boxes: RoiBoxes<'_>,
    size: [i64; 2],
    scale: f64,
    position_sensitive: bool,
) -> Result<Tensor> {
    let [batch, channels, h, w] = feature_shape(input)?;
    let bins = validate_options(size, scale)?;
    let [oh, ow] = size;
    let co = pooled_channels(channels, bins, position_sensitive)?;
    let rois = read_rois(boxes, batch, input.device())?;
    if rois.is_empty() || co == 0 {
        return zero_linked(input, [rois.len() as i64, co, oh, ow]);
    }
    if h == 0 || w == 0 {
        return Err(invalid("nonempty RoIs require nonempty feature dimensions"));
    }
    let kind = input.f_kind()?;
    let mut output = Vec::with_capacity(rois.len());
    for roi in &rois {
        let [x1, y1, x2, y2] = scaled_corners(roi, scale, 0.0, kind)?.map(f64::round);
        let inclusive = f64::from(!position_sensitive);
        let length_y = (y2 - y1 + inclusive).max(1.0) / oh as f64;
        let length_x = (x2 - x1 + inclusive).max(1.0) / ow as f64;
        // Both endpoints are exclusive on the right. PS pooling follows
        // torchvision's historical clamp at the last index.
        let h_limit = h - i64::from(position_sensitive);
        let w_limit = w - i64::from(position_sensitive);
        let window = |position: i64, start: f64, step: f64, limit: i64| {
            let precision = |value: f64| {
                if kind == Kind::Double {
                    value
                } else {
                    value as f32 as f64
                }
            };
            let step = precision(step);
            let lo = (start + precision(position as f64 * step).floor()) as i64;
            let hi = (start + precision((position + 1) as f64 * step).ceil()) as i64;
            let lo = lo.clamp(0, limit);
            (lo, hi.clamp(0, limit) - lo)
        };
        let source = input.f_select(0, roi.batch)?;
        let mut pooled = Vec::with_capacity(bins as usize);
        for y in 0..oh {
            let (top, dy) = window(y, y1, length_y, h_limit);
            for x in 0..ow {
                let (left, dx) = window(x, x1, length_x, w_limit);
                let source = if position_sensitive {
                    source.f_slice(0, y * ow + x, channels, bins)?
                } else {
                    source.shallow_clone()
                };
                let patch = source.f_narrow(1, top, dy)?.f_narrow(2, left, dx)?;
                let bin = if dy == 0 || dx == 0 {
                    patch.f_sum_dim_intlist([-2, -1].as_slice(), false, kind)?
                } else if position_sensitive {
                    patch.f_mean_dim([-2, -1].as_slice(), false, kind)?
                } else {
                    patch.f_reshape([co, -1])?.f_max_dim(1, false)?.0
                };
                pooled.push(bin);
            }
        }
        output.push(Tensor::f_stack(&pooled, 1)?.f_reshape([co, oh, ow])?);
    }
    Tensor::f_stack(&output, 0)
}

#[derive(Debug, Clone, Copy)]
pub struct RoIAlign {
    pub output_size: [i64; 2],
    pub spatial_scale: f64,
    pub sampling_ratio: i64,
    pub aligned: bool,
}

impl RoIAlign {
    pub const fn new(
        output_size: [i64; 2],
        spatial_scale: f64,
        sampling_ratio: i64,
        aligned: bool,
    ) -> Self {
        Self { output_size, spatial_scale, sampling_ratio, aligned }
    }

    pub fn forward<'a>(&self, input: &Tensor, boxes: impl Into<RoiBoxes<'a>>) -> Result<Tensor> {
        roi_align(
            input,
            boxes,
            self.output_size,
            self.spatial_scale,
            self.sampling_ratio,
            self.aligned,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PSRoIAlign {
    pub output_size: [i64; 2],
    pub spatial_scale: f64,
    pub sampling_ratio: i64,
}

impl PSRoIAlign {
    pub const fn new(output_size: [i64; 2], spatial_scale: f64, sampling_ratio: i64) -> Self {
        Self { output_size, spatial_scale, sampling_ratio }
    }

    pub fn forward<'a>(&self, input: &Tensor, boxes: impl Into<RoiBoxes<'a>>) -> Result<Tensor> {
        ps_roi_align(input, boxes, self.output_size, self.spatial_scale, self.sampling_ratio)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RoIPool {
    pub output_size: [i64; 2],
    pub spatial_scale: f64,
}

impl RoIPool {
    pub const fn new(output_size: [i64; 2], spatial_scale: f64) -> Self {
        Self { output_size, spatial_scale }
    }

    pub fn forward<'a>(&self, input: &Tensor, boxes: impl Into<RoiBoxes<'a>>) -> Result<Tensor> {
        roi_pool(input, boxes, self.output_size, self.spatial_scale)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PSRoIPool {
    pub output_size: [i64; 2],
    pub spatial_scale: f64,
}

impl PSRoIPool {
    pub const fn new(output_size: [i64; 2], spatial_scale: f64) -> Self {
        Self { output_size, spatial_scale }
    }

    pub fn forward<'a>(&self, input: &Tensor, boxes: impl Into<RoiBoxes<'a>>) -> Result<Tensor> {
        ps_roi_pool(input, boxes, self.output_size, self.spatial_scale)
    }
}

/// Selects RoI pooling levels using the canonical FPN box scale.
/// Features are passed in descending spatial resolution, as ordered pairs of
/// feature name and tensor. Other feature names are ignored.
#[derive(Debug, Clone)]
pub struct MultiScaleRoIAlign {
    pub featmap_names: Vec<String>,
    pub output_size: [i64; 2],
    pub sampling_ratio: i64,
    pub canonical_scale: i64,
    pub canonical_level: i64,
}

impl MultiScaleRoIAlign {
    pub fn new(
        featmap_names: impl IntoIterator<Item = impl Into<String>>,
        output_size: [i64; 2],
        sampling_ratio: i64,
    ) -> Self {
        Self {
            featmap_names: featmap_names.into_iter().map(Into::into).collect(),
            output_size,
            sampling_ratio,
            canonical_scale: 224,
            canonical_level: 4,
        }
    }

    pub fn forward<N: AsRef<str>, T: std::borrow::Borrow<Tensor>>(
        &self,
        features: &[(N, T)],
        boxes: &[Tensor],
        image_sizes: &[[i64; 2]],
    ) -> Result<Tensor> {
        validate_options(self.output_size, 1.0)?;
        if self.canonical_scale <= 0
            || image_sizes.is_empty()
            || image_sizes.iter().flatten().any(|&v| v <= 0)
        {
            return Err(invalid("expected positive image sizes and canonical scale"));
        }
        let levels = features
            .iter()
            .filter(|(name, _)| self.featmap_names.iter().any(|expected| expected == name.as_ref()))
            .map(|(_, tensor)| tensor.borrow())
            .collect::<Vec<_>>();
        let first = *levels.first().ok_or_else(|| invalid("no selected pyramid feature maps"))?;
        let [batch, channels, _, _] = feature_shape(first)?;
        if image_sizes.len() != batch as usize {
            return Err(invalid("expected one original image shape per feature batch element"));
        }
        let max_h = image_sizes.iter().map(|size| size[0]).max().unwrap();
        let mut scales = Vec::with_capacity(levels.len());
        let mut level_numbers = Vec::with_capacity(levels.len());
        for tensor in &levels {
            let [n, c, h, w] = feature_shape(tensor)?;
            if n != batch || c != channels || h <= 0 || w <= 0 || tensor.device() != first.device()
            {
                return Err(invalid("pyramid features must share batch size, channels and device"));
            }
            let log_scale = ((h as f64 / max_h as f64).log2()).round_ties_even();
            scales.push(log_scale.exp2());
            level_numbers.push(-(log_scale as i64));
        }
        if !level_numbers.windows(2).all(|pair| pair[0] <= pair[1]) {
            return Err(invalid(
                "pyramid features must be ordered from highest to lowest resolution",
            ));
        }
        let rois = read_rois(RoiBoxes::PerImage(boxes), batch, first.device())?;
        if levels.len() == 1 {
            return align(
                first,
                &rois,
                self.output_size,
                scales[0],
                self.sampling_ratio,
                false,
                false,
            );
        }
        let lo = level_numbers[0];
        let hi = *level_numbers.last().unwrap();
        let [oh, ow] = self.output_size;
        let mut result = zero_linked(first, [rois.len() as i64, channels, oh, ow])?;
        let mut groups = vec![Vec::new(); levels.len()];
        for (index, roi) in rois.into_iter().enumerate() {
            let [x1, y1, x2, y2] = roi.corners;
            let area = (x2 - x1).max(0.0) * (y2 - y1).max(0.0);
            let size = area.sqrt() / self.canonical_scale as f64;
            let level = (self.canonical_level as f64 + size.log2() + 1e-6)
                .floor()
                .clamp(lo as f64, hi as f64) as i64;
            if let Some(group) = groups.get_mut((level - lo) as usize) {
                group.push((index as i64, roi));
            }
        }
        for ((feature, scale), group) in levels.into_iter().zip(scales).zip(groups) {
            let (indices, selected): (Vec<_>, Vec<_>) = group.into_iter().unzip();
            let out = align(
                feature,
                &selected,
                self.output_size,
                scale,
                self.sampling_ratio,
                false,
                false,
            )?
            .f_to_kind(first.f_kind()?)?;
            let index = Tensor::f_from_slice(&indices)?.f_to_device(first.device())?;
            result = result.f_index_copy(0, &index, &out)?;
        }
        Ok(result)
    }
}
