//! Deformable convolution implemented with differentiable LibTorch tensor operations.

use rth::{Kind, Result, RthError, Tensor, nn};

fn invalid(message: impl Into<String>) -> RthError {
    RthError::Shape(message.into())
}

fn product(a: i64, b: i64) -> Result<i64> {
    a.checked_mul(b).ok_or_else(|| invalid("deformable convolution shape overflow"))
}

fn output_size(input: i64, kernel: i64, stride: i64, padding: i64, dilation: i64) -> Result<i64> {
    if stride <= 0 || padding < 0 || dilation <= 0 {
        return Err(invalid("expected positive stride/dilation and nonnegative padding"));
    }
    let available = i128::from(input) + 2 * i128::from(padding)
        - (i128::from(dilation) * i128::from(kernel - 1) + 1);
    if available < 0 {
        return Err(invalid("deformable convolution kernel exceeds the padded input"));
    }
    i64::try_from(available / i128::from(stride) + 1)
        .map_err(|_| invalid("deformable convolution spatial shape overflow"))
}

/// Computes deformable 2D convolution for NCHW input.
///
/// Weight groups are inferred from the input and OIHW weight shapes. Offset
/// groups are inferred independently from the offset channel dimension. Each
/// kernel point has two offset channels in (y, x) order. A modulation mask can
/// supply one coefficient per offset group and kernel point.
///
/// Sampling is bilinear in pixel coordinates with zero padding. The input,
/// offsets, weight, optional mask, and optional bias all support autograd.
#[allow(clippy::too_many_arguments)]
pub fn deform_conv2d(
    input: &Tensor,
    offset: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: [i64; 2],
    padding: [i64; 2],
    dilation: [i64; 2],
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    let [n, c, h, w]: [i64; 4] = input
        .size()
        .try_into()
        .map_err(|_| invalid("deformable convolution input must be NCHW"))?;
    let [out_channels, weight_channels, kh, kw]: [i64; 4] = weight
        .size()
        .try_into()
        .map_err(|_| invalid("deformable convolution weight must be OIHW"))?;
    let [offset_n, offset_channels, offset_h, offset_w]: [i64; 4] = offset
        .size()
        .try_into()
        .map_err(|_| invalid("deformable convolution offset must be NCHW"))?;
    if [c, h, w, out_channels, weight_channels, kh, kw].iter().any(|&value| value <= 0)
        || c % weight_channels != 0
    {
        return Err(invalid("invalid input or deformable convolution weight dimensions"));
    }
    let groups = c / weight_channels;
    if out_channels % groups != 0 {
        return Err(invalid("output channels must be divisible by weight groups"));
    }
    let kernel = product(kh, kw)?;
    let offsets_per_group = product(kernel, 2)?;
    if offset_channels == 0 || offset_channels % offsets_per_group != 0 {
        return Err(invalid(
            "offset channels must be a positive multiple of twice the kernel area",
        ));
    }
    let offset_groups = offset_channels / offsets_per_group;
    if c % offset_groups != 0 {
        return Err(invalid("input channels must be divisible by offset groups"));
    }
    let oh = output_size(h, kh, stride[0], padding[0], dilation[0])?;
    let ow = output_size(w, kw, stride[1], padding[1], dilation[1])?;
    if [offset_n, offset_h, offset_w] != [n, oh, ow] {
        return Err(invalid(
            "offset batch or spatial dimensions do not match the convolution output",
        ));
    }
    if mask.is_some_and(|mask| mask.size() != [n, offset_channels / 2, oh, ow]) {
        return Err(invalid(
            "modulation mask must match the batch, offset groups, kernel, and output dimensions",
        ));
    }
    if bias.is_some_and(|bias| bias.size() != [out_channels]) {
        return Err(invalid("bias must have one value per output channel"));
    }

    let kind = input.f_kind()?;
    let device = input.device();
    if !matches!(kind, Kind::Float | Kind::Double | Kind::Half | Kind::BFloat16) {
        return Err(RthError::Kind(format!(
            "deformable convolution requires floating point, got {kind:?}"
        )));
    }
    for operand in [Some(offset), Some(weight), bias, mask].into_iter().flatten() {
        if operand.device() != device || operand.f_kind()? != kind {
            return Err(invalid("deformable convolution operands must share a device and dtype"));
        }
    }

    // Compute coordinates and accumulate in at least Float even when the model
    // stores parameters in a reduced-precision dtype.
    let compute_kind = if kind == Kind::Double { Kind::Double } else { Kind::Float };
    let options = (compute_kind, device);
    let offset =
        offset.f_to_kind(compute_kind)?.f_reshape([n, offset_groups, kernel, 2, oh, ow])?;
    let (dy, dx) = (offset.f_select(3, 0)?, offset.f_select(3, 1)?);
    let ky = Tensor::f_arange(kh, options)?
        .f_mul_scalar(dilation[0])?
        .f_view([kh, 1])?
        .f_expand([kh, kw], true)?
        .f_reshape([kernel, 1, 1])?;
    let kx = Tensor::f_arange(kw, options)?
        .f_mul_scalar(dilation[1])?
        .f_view([1, kw])?
        .f_expand([kh, kw], true)?
        .f_reshape([kernel, 1, 1])?;
    let sy = Tensor::f_arange(oh, options)?
        .f_mul_scalar(stride[0])?
        .f_sub_scalar(padding[0])?
        .f_view([1, oh, 1])?;
    let sx = Tensor::f_arange(ow, options)?
        .f_mul_scalar(stride[1])?
        .f_sub_scalar(padding[1])?
        .f_view([1, 1, ow])?;
    let ng = product(n, offset_groups)?;
    let pixels = product(oh, ow)?;
    let samples = product(kernel, pixels)?;
    let cg = c / offset_groups;
    let y = sy.f_add(&ky)?.f_add(&dy)?.f_reshape([ng, 1, samples])?;
    let x = sx.f_add(&kx)?.f_add(&dx)?.f_reshape([ng, 1, samples])?;
    let image = input.f_to_kind(compute_kind)?.f_reshape([ng, cg, product(h, w)?])?;
    let mut columns = bilinear(&image, &y, &x, [h, w])?;
    if let Some(mask) = mask {
        columns = columns.f_mul(&mask.f_to_kind(compute_kind)?.f_reshape([ng, 1, samples])?)?;
    }
    let in_per_group = product(weight_channels, kernel)?;
    let weight =
        weight.f_to_kind(compute_kind)?.f_reshape([groups, out_channels / groups, in_per_group])?;
    let columns = columns.f_reshape([n, groups, in_per_group, pixels])?;
    let mut result = weight.f_matmul(&columns)?.f_reshape([n, out_channels, oh, ow])?;
    if let Some(bias) = bias {
        result = result.f_add(&bias.f_to_kind(compute_kind)?.f_view([1, out_channels, 1, 1])?)?;
    }
    result.f_to_kind(kind)
}

fn bilinear(image: &Tensor, y: &Tensor, x: &Tensor, [h, w]: [i64; 2]) -> Result<Tensor> {
    let [groups, channels, _]: [i64; 3] = image.size().try_into().unwrap();
    let points = y.size()[2];
    // Coordinates outside the bilinear support contribute zero. Bound them
    // before calculating weights so even infinite offsets have finite weights.
    let y = y.f_nan_to_num(Some(-2.0), None, None)?.f_clamp(-2, h)?;
    let x = x.f_nan_to_num(Some(-2.0), None, None)?.f_clamp(-2, w)?;
    let y0 = y.f_floor()?;
    let x0 = x.f_floor()?;
    let fy = y.f_sub(&y0)?;
    let fx = x.f_sub(&x0)?;
    let y1 = y0.f_add_scalar(1)?;
    let x1 = x0.f_add_scalar(1)?;
    let ry = fy.f_rsub_scalar(1)?;
    let rx = fx.f_rsub_scalar(1)?;

    let corner = |y: &Tensor, x: &Tensor, wy: &Tensor, wx: &Tensor| -> Result<Tensor> {
        let valid_y = y.f_ge(0)?.f_logical_and(&y.f_lt(h)?)?;
        let valid_x = x.f_ge(0)?.f_logical_and(&x.f_lt(w)?)?;
        let valid = valid_y.f_logical_and(&valid_x)?;
        let safe_index =
            |coordinate: &Tensor, length| coordinate.f_clamp(0, length - 1)?.f_to_kind(Kind::Int64);
        let ids = safe_index(y, h)?.f_mul_scalar(w)?.f_add(&safe_index(x, w)?)?;
        let values = image.f_gather(2, &ids.f_expand([groups, channels, points], true)?, false)?;
        let values = values.f_where_self(&valid, &values.f_zeros_like()?)?;
        values.f_mul(&wy.f_mul(wx)?)
    };

    corner(&y0, &x0, &ry, &rx)?
        .f_add(&corner(&y0, &x1, &ry, &fx)?)?
        .f_add(&corner(&y1, &x0, &fy, &rx)?)?
        .f_add(&corner(&y1, &x1, &fy, &fx)?)
}

/// Hyperparameters for a learnable deformable convolution layer.
#[derive(Debug, Clone, Copy)]
pub struct DeformConv2dConfig {
    pub stride: [i64; 2],
    pub padding: [i64; 2],
    pub dilation: [i64; 2],
    pub groups: i64,
    pub bias: bool,
}

impl Default for DeformConv2dConfig {
    fn default() -> Self {
        Self { stride: [1; 2], padding: [0; 2], dilation: [1; 2], groups: 1, bias: true }
    }
}

/// Learnable deformable convolution, with offsets supplied by the caller.
#[derive(Debug)]
pub struct DeformConv2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    config: DeformConv2dConfig,
}

impl DeformConv2d {
    pub fn new(
        path: &nn::Path<'_>,
        in_channels: i64,
        out_channels: i64,
        kernel_size: [i64; 2],
        config: DeformConv2dConfig,
    ) -> Result<Self> {
        if in_channels <= 0
            || out_channels <= 0
            || config.groups <= 0
            || in_channels % config.groups != 0
            || out_channels % config.groups != 0
            || kernel_size.into_iter().any(|v| v <= 0)
            || config.stride.into_iter().any(|v| v <= 0)
            || config.padding.into_iter().any(|v| v < 0)
            || config.dilation.into_iter().any(|v| v <= 0)
        {
            return Err(invalid("invalid deformable convolution layer configuration"));
        }
        let [h, w] = kernel_size;
        let in_per_group = in_channels / config.groups;
        let fan_in = product(in_per_group, product(h, w)?)?;
        let bound = 1.0 / (fan_in as f64).sqrt();
        let uniform = nn::Init::Uniform { lo: -bound, up: bound };
        let weight = path.f_var("weight", &[out_channels, in_per_group, h, w], uniform)?;
        let bias = config.bias.then(|| path.f_var("bias", &[out_channels], uniform)).transpose()?;
        Ok(Self { weight, bias, config })
    }

    pub fn forward(
        &self,
        input: &Tensor,
        offset: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        deform_conv2d(
            input,
            offset,
            &self.weight,
            self.bias.as_ref(),
            self.config.stride,
            self.config.padding,
            self.config.dilation,
            mask,
        )
    }
}
