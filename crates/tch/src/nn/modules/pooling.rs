//! Spatial pooling layers.

use super::Module;
use crate::{Result, TchError, Tensor};

#[derive(Debug, Clone, Copy)]
pub struct MaxPool1d {
    pub kernel_size: [i64; 1],
    pub stride: Option<[i64; 1]>,
    pub padding: [i64; 1],
    pub ceil_mode: bool,
    pub dilation: [i64; 1],
}

impl MaxPool1d {
    pub fn new(kernel_size: [i64; 1]) -> Self {
        Self { kernel_size, stride: None, padding: [0; 1], ceil_mode: false, dilation: [1; 1] }
    }
    pub fn forward_with_indices(&self, xs: &Tensor) -> (Tensor, Tensor) {
        xs.max_pool1d_with_indices(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

impl Module for MaxPool1d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.max_pool1d(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveMaxPool1d {
    pub output_size: [i64; 1],
}

impl AdaptiveMaxPool1d {
    pub fn forward_with_indices(&self, xs: &Tensor) -> (Tensor, Tensor) {
        xs.adaptive_max_pool1d(self.output_size)
    }
}

impl Module for AdaptiveMaxPool1d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.adaptive_max_pool1d(self.output_size).0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AvgPool1d {
    pub kernel_size: [i64; 1],
    pub stride: Option<[i64; 1]>,
    pub padding: [i64; 1],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
}

impl AvgPool1d {
    pub fn new(kernel_size: [i64; 1]) -> Self {
        Self {
            kernel_size,
            stride: None,
            padding: [0; 1],
            ceil_mode: false,
            count_include_pad: true,
        }
    }
}

impl Module for AvgPool1d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.avg_pool1d(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.ceil_mode,
            self.count_include_pad,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveAvgPool1d {
    pub output_size: [i64; 1],
}

impl Module for AdaptiveAvgPool1d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.adaptive_avg_pool1d(self.output_size)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxPool2d {
    pub kernel_size: [i64; 2],
    pub stride: Option<[i64; 2]>,
    pub padding: [i64; 2],
    pub ceil_mode: bool,
    pub dilation: [i64; 2],
}

impl MaxPool2d {
    pub fn new(kernel_size: [i64; 2]) -> Self {
        Self { kernel_size, stride: None, padding: [0; 2], ceil_mode: false, dilation: [1; 2] }
    }
    pub fn forward_with_indices(&self, xs: &Tensor) -> (Tensor, Tensor) {
        xs.max_pool2d_with_indices(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

impl Module for MaxPool2d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.max_pool2d(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveMaxPool2d {
    pub output_size: [i64; 2],
}

impl AdaptiveMaxPool2d {
    pub fn forward_with_indices(&self, xs: &Tensor) -> (Tensor, Tensor) {
        xs.adaptive_max_pool2d(self.output_size)
    }
}

impl Module for AdaptiveMaxPool2d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.adaptive_max_pool2d(self.output_size).0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AvgPool2d {
    pub kernel_size: [i64; 2],
    pub stride: Option<[i64; 2]>,
    pub padding: [i64; 2],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    pub divisor_override: Option<i64>,
}

impl AvgPool2d {
    pub fn new(kernel_size: [i64; 2]) -> Self {
        Self {
            kernel_size,
            stride: None,
            padding: [0; 2],
            ceil_mode: false,
            count_include_pad: true,
            divisor_override: None,
        }
    }
}

impl Module for AvgPool2d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.avg_pool2d(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.ceil_mode,
            self.count_include_pad,
            self.divisor_override,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveAvgPool2d {
    pub output_size: [i64; 2],
}

impl Module for AdaptiveAvgPool2d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.adaptive_avg_pool2d(self.output_size)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxPool3d {
    pub kernel_size: [i64; 3],
    pub stride: Option<[i64; 3]>,
    pub padding: [i64; 3],
    pub ceil_mode: bool,
    pub dilation: [i64; 3],
}

impl MaxPool3d {
    pub fn new(kernel_size: [i64; 3]) -> Self {
        Self { kernel_size, stride: None, padding: [0; 3], ceil_mode: false, dilation: [1; 3] }
    }
    pub fn forward_with_indices(&self, xs: &Tensor) -> (Tensor, Tensor) {
        xs.max_pool3d_with_indices(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

impl Module for MaxPool3d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.max_pool3d(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveMaxPool3d {
    pub output_size: [i64; 3],
}

impl AdaptiveMaxPool3d {
    pub fn forward_with_indices(&self, xs: &Tensor) -> (Tensor, Tensor) {
        xs.adaptive_max_pool3d(self.output_size)
    }
}

impl Module for AdaptiveMaxPool3d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.adaptive_max_pool3d(self.output_size).0
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AvgPool3d {
    pub kernel_size: [i64; 3],
    pub stride: Option<[i64; 3]>,
    pub padding: [i64; 3],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    pub divisor_override: Option<i64>,
}

impl AvgPool3d {
    pub fn new(kernel_size: [i64; 3]) -> Self {
        Self {
            kernel_size,
            stride: None,
            padding: [0; 3],
            ceil_mode: false,
            count_include_pad: true,
            divisor_override: None,
        }
    }
}

impl Module for AvgPool3d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.avg_pool3d(
            self.kernel_size,
            self.stride.unwrap_or(self.kernel_size),
            self.padding,
            self.ceil_mode,
            self.count_include_pad,
            self.divisor_override,
        )
    }
}

#[derive(Debug, Clone, Copy)]
pub struct AdaptiveAvgPool3d {
    pub output_size: [i64; 3],
}

impl Module for AdaptiveAvgPool3d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        xs.adaptive_avg_pool3d(self.output_size)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LpPool1d {
    pub norm_type: f64,
    pub kernel_size: [i64; 1],
    pub stride: Option<[i64; 1]>,
    pub ceil_mode: bool,
}

impl LpPool1d {
    pub fn new(norm_type: f64, kernel_size: [i64; 1]) -> Self {
        Self { norm_type, kernel_size, stride: None, ceil_mode: false }
    }
}

impl Module for LpPool1d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        let stride = self.stride.unwrap_or(self.kernel_size);
        let zero = [0; 1];
        if self.norm_type.is_infinite() {
            let sign = self.norm_type.signum();
            return (xs.abs() * sign).max_pool1d(
                self.kernel_size,
                stride,
                zero,
                [1; 1],
                self.ceil_mode,
            ) * sign;
        }
        let avg = xs.pow_tensor_scalar(self.norm_type).avg_pool1d(
            self.kernel_size,
            stride,
            zero,
            self.ceil_mode,
            true,
        );
        lp_result(avg, self.kernel_size.iter().product::<i64>(), self.norm_type)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxUnpool1d {
    pub kernel_size: [i64; 1],
    pub stride: Option<[i64; 1]>,
    pub padding: [i64; 1],
}

impl MaxUnpool1d {
    pub fn new(kernel_size: [i64; 1]) -> Self {
        Self { kernel_size, stride: None, padding: [0; 1] }
    }

    /// Explicit output size can contain only spatial dimensions or the complete batched shape.
    pub fn try_forward(
        &self,
        xs: &Tensor,
        indices: &Tensor,
        output_size: Option<&[i64]>,
    ) -> Result<Tensor> {
        let stride = self.stride.unwrap_or(self.kernel_size);
        let size = unpool_size(xs, self.kernel_size, stride, self.padding, output_size)?;
        xs.f_unsqueeze(-1)?
            .f_max_unpool2d(&indices.f_unsqueeze(-1)?, [size[0], 1])?
            .f_squeeze_dim(-1)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LpPool2d {
    pub norm_type: f64,
    pub kernel_size: [i64; 2],
    pub stride: Option<[i64; 2]>,
    pub ceil_mode: bool,
}

impl LpPool2d {
    pub fn new(norm_type: f64, kernel_size: [i64; 2]) -> Self {
        Self { norm_type, kernel_size, stride: None, ceil_mode: false }
    }
}

impl Module for LpPool2d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        let stride = self.stride.unwrap_or(self.kernel_size);
        let zero = [0; 2];
        if self.norm_type.is_infinite() {
            let sign = self.norm_type.signum();
            return (xs.abs() * sign).max_pool2d(
                self.kernel_size,
                stride,
                zero,
                [1; 2],
                self.ceil_mode,
            ) * sign;
        }
        let avg = xs.pow_tensor_scalar(self.norm_type).avg_pool2d(
            self.kernel_size,
            stride,
            zero,
            self.ceil_mode,
            true,
            None,
        );
        lp_result(avg, self.kernel_size.iter().product::<i64>(), self.norm_type)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxUnpool2d {
    pub kernel_size: [i64; 2],
    pub stride: Option<[i64; 2]>,
    pub padding: [i64; 2],
}

impl MaxUnpool2d {
    pub fn new(kernel_size: [i64; 2]) -> Self {
        Self { kernel_size, stride: None, padding: [0; 2] }
    }

    /// Explicit output size can contain only spatial dimensions or the complete batched shape.
    pub fn try_forward(
        &self,
        xs: &Tensor,
        indices: &Tensor,
        output_size: Option<&[i64]>,
    ) -> Result<Tensor> {
        let stride = self.stride.unwrap_or(self.kernel_size);
        let size = unpool_size(xs, self.kernel_size, stride, self.padding, output_size)?;
        xs.f_max_unpool2d(indices, size)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct LpPool3d {
    pub norm_type: f64,
    pub kernel_size: [i64; 3],
    pub stride: Option<[i64; 3]>,
    pub ceil_mode: bool,
}

impl LpPool3d {
    pub fn new(norm_type: f64, kernel_size: [i64; 3]) -> Self {
        Self { norm_type, kernel_size, stride: None, ceil_mode: false }
    }
}

impl Module for LpPool3d {
    fn forward(&self, xs: &Tensor) -> Tensor {
        let stride = self.stride.unwrap_or(self.kernel_size);
        let zero = [0; 3];
        if self.norm_type.is_infinite() {
            let sign = self.norm_type.signum();
            return (xs.abs() * sign).max_pool3d(
                self.kernel_size,
                stride,
                zero,
                [1; 3],
                self.ceil_mode,
            ) * sign;
        }
        let avg = xs.pow_tensor_scalar(self.norm_type).avg_pool3d(
            self.kernel_size,
            stride,
            zero,
            self.ceil_mode,
            true,
            None,
        );
        lp_result(avg, self.kernel_size.iter().product::<i64>(), self.norm_type)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MaxUnpool3d {
    pub kernel_size: [i64; 3],
    pub stride: Option<[i64; 3]>,
    pub padding: [i64; 3],
}

impl MaxUnpool3d {
    pub fn new(kernel_size: [i64; 3]) -> Self {
        Self { kernel_size, stride: None, padding: [0; 3] }
    }

    /// Explicit output size can contain only spatial dimensions or the complete batched shape.
    pub fn try_forward(
        &self,
        xs: &Tensor,
        indices: &Tensor,
        output_size: Option<&[i64]>,
    ) -> Result<Tensor> {
        let stride = self.stride.unwrap_or(self.kernel_size);
        let size = unpool_size(xs, self.kernel_size, stride, self.padding, output_size)?;
        xs.f_max_unpool3d(indices, size, stride, self.padding)
    }
}

fn lp_result(avg: Tensor, volume: i64, norm: f64) -> Tensor {
    (avg.sign() * avg.abs().relu() * volume).pow_tensor_scalar(norm.recip())
}

fn unpool_size<const D: usize>(
    input: &Tensor,
    kernel: [i64; D],
    stride: [i64; D],
    padding: [i64; D],
    output_size: Option<&[i64]>,
) -> Result<[i64; D]> {
    let shape = input.size();
    if !(shape.len() == D + 1 || shape.len() == D + 2) {
        return Err(TchError::Shape(
            "max unpool input rank does not match spatial dimensions".into(),
        ));
    }
    let spatial = &shape[shape.len() - D..];
    let default =
        std::array::from_fn(|i| (spatial[i] - 1) * stride[i] + kernel[i] - 2 * padding[i]);
    let output_size = match output_size {
        Some(size) if size.len() == D + 2 => &size[2..],
        Some(size) => size,
        None => return Ok(default),
    };
    let explicit: [i64; D] = output_size.try_into().map_err(|_| {
        TchError::Shape("max unpool output size does not match spatial dimensions".into())
    })?;
    for i in 0..D {
        if explicit[i] < 0
            || explicit[i] <= default[i] - stride[i]
            || explicit[i] >= default[i] + stride[i]
        {
            return Err(TchError::Shape(
                "max unpool output size is outside the stride interval".into(),
            ));
        }
    }
    Ok(explicit)
}

#[derive(Debug, Clone, Copy)]
pub enum FractionalPoolOutput<const D: usize> {
    Size([i64; D]),
    Ratio([f64; D]),
}

impl<const D: usize> FractionalPoolOutput<D> {
    fn resolve(&self, input: &Tensor) -> Result<([i64; D], [i64; 3])> {
        let shape = input.size();
        let batched = shape.len() == D + 2;
        if !batched && shape.len() != D + 1 {
            return Err(TchError::Shape(
                "fractional max pooling input rank does not match spatial dimensions".into(),
            ));
        }
        let spatial = &shape[shape.len() - D..];
        let output = match self {
            Self::Size(sizes) => *sizes,
            Self::Ratio(ratios) => {
                if !ratios.iter().all(|&ratio| ratio > 0. && ratio < 1.) {
                    return Err(TchError::Shape(
                        "fractional pooling ratios must be in (0, 1)".into(),
                    ));
                }
                std::array::from_fn(|axis| (spatial[axis] as f64 * ratios[axis]) as i64)
            }
        };
        let batch = if batched { shape[0] } else { 1 };
        Ok((output, [batch, shape[usize::from(batched)], D as i64]))
    }
}

macro_rules! fractional_pool {
    ($name:ident, $method:ident, $dims:literal) => {
        #[derive(Debug)]
        pub struct $name {
            pub kernel_size: [i64; $dims],
            pub output: FractionalPoolOutput<$dims>,
            /// Optional fixed sampling tensor with shape (batch, channels, spatial rank).
            pub random_samples: Option<Tensor>,
        }

        impl $name {
            pub fn forward_with_indices(&self, xs: &Tensor) -> Result<(Tensor, Tensor)> {
                let (output, sample_shape) = self.output.resolve(xs)?;
                let samples = match &self.random_samples {
                    Some(samples) => samples.shallow_clone(),
                    None => Tensor::f_rand(sample_shape, (xs.f_kind()?, xs.device()))?,
                };
                xs.$method(self.kernel_size, output, &samples)
            }
        }

        impl Module for $name {
            fn forward(&self, xs: &Tensor) -> Tensor {
                self.forward_with_indices(xs).unwrap().0
            }
        }
    };
}

fractional_pool!(FractionalMaxPool2d, f_fractional_max_pool2d, 2);
fractional_pool!(FractionalMaxPool3d, f_fractional_max_pool3d, 3);
