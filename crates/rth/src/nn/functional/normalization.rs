use crate::{Cuda, Tensor};

#[derive(Debug, Clone, Copy, Default)]
pub struct RunningStats<'a> {
    pub mean: Option<&'a Tensor>,
    pub var: Option<&'a Tensor>,
}

#[derive(Debug, Clone, Copy)]
pub struct NormOptions {
    pub momentum: f64,
    pub eps: f64,
}

impl Default for NormOptions {
    fn default() -> Self {
        Self { momentum: 0.1, eps: 1e-5 }
    }
}

/// Applies batch normalization. During training, provided running statistics are updated in place.
pub fn batch_norm(
    input: &Tensor,
    stats: RunningStats<'_>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    training: bool,
    options: NormOptions,
) -> Tensor {
    let shape = input.size();
    assert!(shape.len() >= 2, "batch_norm requires a batch and channel dimension");
    if training {
        assert!(
            shape[0] != 1 || shape[2..].iter().any(|&size| size != 1),
            "batch_norm training requires more than one value per channel"
        );
    }
    input.batch_norm(
        weight,
        bias,
        stats.mean,
        stats.var,
        training,
        options.momentum,
        options.eps,
        Cuda::user_enabled_cudnn(),
    )
}

/// Applies instance normalization. Set `use_input_stats` to use spatial statistics from the input.
pub fn instance_norm(
    input: &Tensor,
    stats: RunningStats<'_>,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    use_input_stats: bool,
    options: NormOptions,
) -> Tensor {
    let shape = input.size();
    assert!(shape.len() >= 2, "instance_norm requires a batch and channel dimension");
    if use_input_stats {
        assert!(
            shape[2..].iter().any(|&size| size != 1),
            "instance_norm requires more than one spatial value when using input statistics"
        );
    }
    input.instance_norm(
        weight,
        bias,
        stats.mean,
        stats.var,
        use_input_stats,
        options.momentum,
        options.eps,
        Cuda::user_enabled_cudnn(),
    )
}

pub fn group_norm(
    input: &Tensor,
    groups: i64,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Tensor {
    let shape = input.size();
    assert!(shape.len() >= 2 && groups > 0, "invalid group_norm rank or group count");
    assert!(
        shape[0] != 1 || shape[1] / groups != 1 || shape[2..].iter().any(|&size| size != 1),
        "group_norm requires more than one value per group"
    );
    input.group_norm(groups, weight, bias, eps, Cuda::user_enabled_cudnn())
}

pub fn layer_norm(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    eps: f64,
) -> Tensor {
    input.layer_norm(normalized_shape, weight, bias, eps, Cuda::user_enabled_cudnn())
}

pub fn rms_norm(
    input: &Tensor,
    normalized_shape: &[i64],
    weight: Option<&Tensor>,
    eps: Option<f64>,
) -> Tensor {
    input.rms_norm(normalized_shape, weight, eps)
}
