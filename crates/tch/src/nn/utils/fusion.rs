use crate::{
    nn::{BatchNorm, Conv, Linear},
    Result, TchError, Tensor,
};

/// Frozen statistics and optional affine parameters of batch normalization.
#[derive(Debug, Clone, Copy)]
pub struct BatchNormState<'a> {
    pub running_mean: &'a Tensor,
    pub running_var: &'a Tensor,
    pub weight: Option<&'a Tensor>,
    pub bias: Option<&'a Tensor>,
    pub eps: f64,
}

impl<'a> From<&'a BatchNorm> for BatchNormState<'a> {
    fn from(bn: &'a BatchNorm) -> Self {
        Self {
            running_mean: &bn.running_mean,
            running_var: &bn.running_var,
            weight: bn.ws.as_ref(),
            bias: bn.bs.as_ref(),
            eps: bn.eps(),
        }
    }
}

/// Folds evaluation-mode batch normalization into convolution weights. With
/// `transpose`, the output channel axis is 1 as in ungrouped transposed convolution.
pub fn fuse_conv_bn_weights(
    weight: &Tensor,
    bias: Option<&Tensor>,
    bn: BatchNormState<'_>,
    transpose: bool,
) -> Result<(Tensor, Tensor)> {
    if !(3..=5).contains(&weight.dim()) {
        return Err(TchError::Shape("convolution weight must have rank 3, 4 or 5".into()));
    }
    let axis = usize::from(transpose);
    let channels = weight.size()[axis];
    if bn.running_mean.size() != [channels] {
        return Err(TchError::Shape(
            "batch normalization channels must match convolution output channels".into(),
        ));
    }
    fuse(weight, bias, bn, axis, channels)
}

/// Folds evaluation-mode batch normalization into a linear projection.
/// A single-channel normalization may be broadcast over all outputs.
pub fn fuse_linear_bn_weights(
    weight: &Tensor,
    bias: Option<&Tensor>,
    bn: BatchNormState<'_>,
) -> Result<(Tensor, Tensor)> {
    let (channels, _) = weight.size2()?;
    if bn.running_mean.size() != [channels] && bn.running_mean.size() != [1] {
        return Err(TchError::Shape(
            "batch normalization channels must match linear outputs or be one".into(),
        ));
    }
    fuse(weight, bias, bn, 0, channels)
}

/// Returns an independent convolution for evaluation using frozen running statistics.
pub fn fuse_conv_bn_eval<ND: Copy>(conv: &Conv<ND>, bn: &BatchNorm) -> Result<Conv<ND>> {
    let (weight, bias) = fuse_conv_bn_weights(&conv.ws, conv.bs.as_ref(), bn.into(), false)?;
    Ok(conv.with_fused_weights(weight, bias))
}

/// Returns an independent linear layer for evaluation using frozen running statistics.
pub fn fuse_linear_bn_eval(linear: &Linear, bn: &BatchNorm) -> Result<Linear> {
    let (ws, bias) = fuse_linear_bn_weights(&linear.ws, linear.bs.as_ref(), bn.into())?;
    Ok(Linear { ws, bs: Some(bias) })
}

fn fuse(
    weight: &Tensor,
    bias: Option<&Tensor>,
    bn: BatchNormState<'_>,
    axis: usize,
    channels: i64,
) -> Result<(Tensor, Tensor)> {
    let shape = bn.running_mean.size();
    if bn.running_var.size() != shape
        || bn.weight.is_some_and(|t| t.size() != shape)
        || bn.bias.is_some_and(|t| t.size() != shape)
        || bias.is_some_and(|t| t.size() != [channels])
    {
        return Err(TchError::Shape("invalid bias or batch normalization parameter shape".into()));
    }
    let _guard = crate::no_grad_guard();
    let scale = bn.running_var.f_add_scalar(bn.eps)?.f_rsqrt()?;
    let scale = match bn.weight {
        Some(gamma) => scale.f_mul(gamma)?,
        None => scale,
    };
    let centered = match bias {
        Some(bias) => bias.f_sub(bn.running_mean)?,
        None => bn.running_mean.f_neg()?,
    };
    let adjusted = centered.f_mul(&scale)?;
    let adjusted = match bn.bias {
        Some(beta) => adjusted.f_add(beta)?,
        None => adjusted,
    };
    let mut scale_shape = vec![1; weight.dim()];
    scale_shape[axis] = shape[0];
    let fused_weight =
        weight.f_mul(&scale.f_reshape(&scale_shape[..])?)?.f_to_kind(weight.kind())?;
    let fused_bias = adjusted
        .f_to_kind(bias.map_or(weight.kind(), Tensor::kind))?
        .f_expand([channels], false)?
        .f_clone_with_memory_format(None)?;
    Ok((
        fused_weight.f_set_requires_grad(weight.requires_grad())?,
        fused_bias.f_set_requires_grad(bias.is_some_and(Tensor::requires_grad))?,
    ))
}
