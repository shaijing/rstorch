use rth::{Kind, Result, Tensor};

use super::{dimensions, float_kind, invalid, InterpolationMode};

/// Affine parameters in degrees and pixels. The center is measured from the
/// top-left corner as `[x, y]`. Positive affine angles rotate clockwise.
#[derive(Debug, Clone, Copy)]
pub struct Affine {
    pub angle: f64,
    pub translate: [f64; 2],
    pub scale: f64,
    pub shear: [f64; 2],
    pub center: Option<[f64; 2]>,
}

impl Default for Affine {
    fn default() -> Self {
        Self { angle: 0.0, translate: [0.0; 2], scale: 1.0, shear: [0.0; 2], center: None }
    }
}

/// Applies an affine transform at the original image size.
pub fn affine(
    img: &Tensor,
    params: Affine,
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<Tensor> {
    validate_warp_mode(mode)?;
    let [_, h, w] = dimensions(img)?;
    let matrix = inverse_matrix(params, h, w)?;
    warp(img, matrix, [h, w], mode, fill)
}

/// Rotates counterclockwise by an angle in degrees.
pub fn rotate(
    img: &Tensor,
    angle: f64,
    mode: InterpolationMode,
    expand: bool,
    center: Option<[f64; 2]>,
    fill: Option<&[f64]>,
) -> Result<Tensor> {
    validate_warp_mode(mode)?;
    let [_, h, w] = dimensions(img)?;
    let (matrix, output) = rotation_parameters(angle, expand, center, [h, w])?;
    warp(img, matrix, output, mode, fill)
}

pub(crate) fn rotation_parameters(
    angle: f64,
    expand: bool,
    center: Option<[f64; 2]>,
    [h, w]: [i64; 2],
) -> Result<([[f64; 3]; 2], [i64; 2])> {
    let matrix = inverse_matrix(Affine { angle: -angle, center, ..Affine::default() }, h, w)?;
    let size = if expand {
        let bounds = |row: [f64; 3], original: i64| {
            let radius = (row[0].abs() * w as f64 + row[1].abs() * h as f64) / 2.0;
            let center = original as f64 / 2.0 + row[2];
            let truncate = |n: f64| (n * 1e4).trunc() / 1e4;
            (truncate(center + radius).ceil() - truncate(center - radius).floor()) as i64
        };
        [bounds(matrix[1], h), bounds(matrix[0], w)]
    } else {
        [h, w]
    };
    Ok((matrix, size))
}

pub(crate) fn inverse_matrix(params: Affine, h: i64, w: i64) -> Result<[[f64; 3]; 2]> {
    let center = params.center.unwrap_or([w as f64 / 2.0, h as f64 / 2.0]);
    if !params.scale.is_finite()
        || params.scale <= 0.0
        || !params.angle.is_finite()
        || center.into_iter().chain(params.translate).chain(params.shear).any(|n| !n.is_finite())
    {
        return Err(invalid("invalid affine parameters"));
    }
    let angle = params.angle.to_radians();
    let [sx, sy] = params.shear.map(f64::to_radians);
    let (sin, cos) = angle.sin_cos();
    let (sin_shear, cos_shear) = (angle - sy).sin_cos();
    let a = cos_shear / sy.cos();
    let c = sin_shear / sy.cos();
    let b = -a * sx.tan() - sin;
    let d = -c * sx.tan() + cos;
    let [cx, cy] = [center[0] - w as f64 / 2.0, center[1] - h as f64 / 2.0];
    let [tx, ty] = params.translate;
    let row = |a: f64, b: f64, center: f64| {
        let (a, b) = (a / params.scale, b / params.scale);
        [a, b, center - a * (cx + tx) - b * (cy + ty)]
    };
    let matrix = [row(d, -b, cx), row(-c, a, cy)];
    if matrix.iter().flatten().any(|v| !v.is_finite()) {
        return Err(invalid("affine matrix contains nonfinite values"));
    }
    Ok(matrix)
}

pub(crate) fn warp(
    img: &Tensor,
    matrix: [[f64; 3]; 2],
    output: [i64; 2],
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<Tensor> {
    let [_, h, w] = dimensions(img)?;
    let [oh, ow] = output;
    if oh <= 0 || ow <= 0 {
        return Err(invalid("warp produced empty output dimensions"));
    }
    let opts = grid_options(img)?;
    let axis = |size: i64| Tensor::f_arange(size, opts)?.f_add_scalar(0.5 - size as f64 / 2.0);
    let x = axis(ow)?.f_view([1, ow])?;
    let y = axis(oh)?.f_view([oh, 1])?;
    let coordinate = |[a, b, offset]: [f64; 3], size: i64| {
        x.f_mul_scalar(a)?
            .f_add(&y.f_mul_scalar(b)?)?
            .f_add_scalar(offset)?
            .f_div_scalar(size as f64 / 2.0)
    };
    let grid = Tensor::f_stack(&[coordinate(matrix[0], w)?, coordinate(matrix[1], h)?], -1)?;
    sample_grid(img, grid, mode, fill)
}

/// Applies a projective transform from four input corners to four output corners.
/// Each point is `[x, y]`, ordered top-left, top-right, bottom-right, bottom-left.
pub fn perspective(
    img: &Tensor,
    start: [[f64; 2]; 4],
    end: [[f64; 2]; 4],
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<Tensor> {
    validate_warp_mode(mode)?;
    let [_, h, w] = dimensions(img)?;
    let coeffs = perspective_coefficients(start, end)?;
    perspective_warp(img, coeffs, [h, w], mode, fill)
}

pub(crate) fn perspective_coefficients(
    start: [[f64; 2]; 4],
    end: [[f64; 2]; 4],
) -> Result<[f32; 8]> {
    if start.iter().chain(&end).flatten().any(|x| !x.is_finite()) {
        return Err(invalid("perspective points must be finite"));
    }
    let mut system = Vec::with_capacity(64);
    for ([x, y], [u, v]) in end.into_iter().zip(start) {
        system.extend([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]);
        system.extend([0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]);
    }
    let system = Tensor::f_from_slice(&system)?.f_view([8, 8])?;
    let target = Tensor::f_from_slice(start.as_flattened())?;
    let coeffs = Tensor::f_linalg_solve(&system, &target, true)?.f_to_kind(Kind::Float)?;
    Vec::<f32>::try_from(coeffs)?
        .try_into()
        .map_err(|_| invalid("expected eight perspective coefficients"))
}

pub(crate) fn perspective_warp(
    img: &Tensor,
    [a, b, c, d, e, f, g, i]: [f32; 8],
    [h, w]: [i64; 2],
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<Tensor> {
    let opts = grid_options(img)?;
    let x = Tensor::f_arange(w, opts)?.f_add_scalar(0.5)?.f_view([1, w])?.f_expand([h, w], true)?;
    let y = Tensor::f_arange(h, opts)?.f_add_scalar(0.5)?.f_view([h, 1])?.f_expand([h, w], true)?;
    let base = Tensor::f_stack(&[&x, &y, &x.f_ones_like()?], -1)?.f_view([-1, 3])?;
    let matrix =
        |values: &[f32]| Tensor::f_from_slice(values)?.f_to_device(opts.1)?.f_to_kind(opts.0);
    let numerator = matrix(&[a, d, b, e, c, f])?.f_view([3, 2])?.f_div(
        &Tensor::f_from_slice(&[w as f64 / 2.0, h as f64 / 2.0])?
            .f_to_device(opts.1)?
            .f_to_kind(opts.0)?,
    )?;
    let denominator = matrix(&[g, i, 1.0])?.f_view([3, 1])?;
    let grid = base
        .f_matmul(&numerator)?
        .f_div(&base.f_matmul(&denominator)?)?
        .f_sub_scalar(1.0)?
        .f_view([h, w, 2])?;
    sample_grid(img, grid, mode, fill)
}

fn validate_warp_mode(mode: InterpolationMode) -> Result<()> {
    if !matches!(mode, InterpolationMode::Nearest | InterpolationMode::Bilinear) {
        return Err(invalid(
            "affine, rotation and perspective on tensors support nearest and bilinear",
        ));
    }
    Ok(())
}

fn grid_options(img: &Tensor) -> Result<(Kind, rth::Device)> {
    let kind = if img.f_kind()? == Kind::Double { Kind::Double } else { Kind::Float };
    Ok((kind, img.device()))
}

pub(crate) fn sample_grid(
    img: &Tensor,
    grid: Tensor,
    mode: InterpolationMode,
    fill: Option<&[f64]>,
) -> Result<Tensor> {
    let [c, h, w] = dimensions(img)?;
    let shape = grid.size();
    let (oh, ow) = (shape[0], shape[1]);
    let output = [oh, ow];
    let mode = match mode {
        InterpolationMode::Bilinear => 0,
        InterpolationMode::Nearest => 1,
        InterpolationMode::Bicubic => 2,
        _ => return Err(invalid("unsupported tensor grid sampler interpolation")),
    };
    if fill.is_some_and(|fill| fill.len() != 1 && fill.len() != c as usize) {
        return Err(invalid("fill must have one value or one value per channel"));
    }
    let kind = img.f_kind()?;
    let opts = (grid.f_kind()?, img.device());
    let working = opts.0;
    let input = img.f_reshape([-1, c, h, w])?.f_to_kind(working)?;
    let n = input.size()[0];
    let grid = grid.f_unsqueeze(0)?.f_expand([n, oh, ow, 2], true)?;
    let out = if let Some(fill) = fill {
        let mask = Tensor::f_ones([n, 1, h, w], opts)?;
        let out = Tensor::f_cat(&[input, mask], 1)?.f_grid_sampler(&grid, mode, 0, false)?;
        let mask = out.f_narrow(1, c, 1)?;
        let image = out.f_narrow(1, 0, c)?;
        let fill = Tensor::f_from_slice(fill)?
            .f_to_device(img.device())?
            .f_to_kind(working)?
            .f_view([1, -1, 1, 1])?;
        if mode == 1 {
            fill.f_where_self(&mask.f_lt(0.5)?, &image)?
        } else {
            image.f_mul(&mask)?.f_add(&fill.f_mul(&mask.f_rsub_scalar(1.0)?)?)?
        }
    } else {
        input.f_grid_sampler(&grid, mode, 0, false)?
    };
    let out = if float_kind(kind) { out } else { out.f_round()? };
    let out = if mode == 2 && kind == Kind::Uint8 { out.f_clamp(0, 255)? } else { out };
    let mut shape = img.size();
    let rank = shape.len();
    shape[rank - 2..].copy_from_slice(&output);
    out.f_to_kind(kind)?.f_reshape(shape)
}
