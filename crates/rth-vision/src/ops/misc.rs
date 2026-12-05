//! Reusable layers for vision models.

use rth::{
    Result, Tensor,
    nn::{self, Module, ModuleT},
};

use super::{check_probability, invalid};

/// Affine and running statistics are registered as non-trainable buffers.
#[derive(Debug)]
pub struct FrozenBatchNorm2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub eps: f64,
}

impl FrozenBatchNorm2d {
    pub fn new(vs: &nn::Path<'_>, channels: i64, eps: f64) -> Result<Self> {
        if channels <= 0 || !eps.is_finite() || eps < 0.0 {
            return Err(invalid(
                "FrozenBatchNorm2d requires positive channels and nonnegative eps",
            ));
        }
        let options = (vs.kind(), vs.device());
        Ok(Self {
            weight: vs.add("weight", Tensor::f_ones([channels], options)?, false),
            bias: vs.add("bias", Tensor::f_zeros([channels], options)?, false),
            running_mean: vs.add("running_mean", Tensor::f_zeros([channels], options)?, false),
            running_var: vs.add("running_var", Tensor::f_ones([channels], options)?, false),
            eps,
        })
    }

    pub fn f_forward(&self, input: &Tensor) -> Result<Tensor> {
        if !matches!(input.size().as_slice(), [_, c, _, _] if *c == self.weight.numel() as i64) {
            return Err(invalid(
                "FrozenBatchNorm2d expects NCHW input with its configured channels",
            ));
        }
        let dims = [1, -1, 1, 1];
        let scale = self
            .weight
            .f_reshape(dims)?
            .f_mul(&self.running_var.f_reshape(dims)?.f_add_scalar(self.eps)?.f_rsqrt()?)?;
        let bias =
            self.bias.f_reshape(dims)?.f_sub(&self.running_mean.f_reshape(dims)?.f_mul(&scale)?)?;
        input.f_mul(&scale)?.f_add(&bias)
    }
}

impl Module for FrozenBatchNorm2d {
    fn forward(&self, input: &Tensor) -> Tensor {
        self.f_forward(input).expect("FrozenBatchNorm2d")
    }
}

/// Factory for a normalization layer registered under the supplied path.
pub type NormFactory<'a> = dyn Fn(&nn::Path<'_>, i64) -> Box<dyn ModuleT> + 'a;

#[derive(Debug, Clone, Copy)]
pub struct ConvNormActivationConfig<const N: usize> {
    pub stride: [i64; N],
    /// Defaults to `((kernel_size - 1) / 2) * dilation` per axis.
    pub padding: Option<[i64; N]>,
    pub dilation: [i64; N],
    pub groups: i64,
    /// Defaults to enabled only when the block has no normalization.
    pub bias: Option<bool>,
    pub activation: Option<fn(&Tensor) -> Tensor>,
}

impl<const N: usize> Default for ConvNormActivationConfig<N> {
    fn default() -> Self {
        Self {
            stride: [1; N],
            padding: None,
            dilation: [1; N],
            groups: 1,
            bias: None,
            activation: Some(Tensor::relu),
        }
    }
}

#[derive(Debug)]
pub struct ConvNormActivation<const N: usize> {
    pub conv: nn::Conv<[i64; N]>,
    pub norm: Option<Box<dyn ModuleT>>,
    pub out_channels: i64,
    activation: Option<fn(&Tensor) -> Tensor>,
}

pub type Conv2dNormActivation = ConvNormActivation<2>;
pub type Conv3dNormActivation = ConvNormActivation<3>;

impl<const N: usize> ConvNormActivation<N>
where
    nn::Conv<[i64; N]>: Module,
{
    /// Constructs the block using the appropriate batch normalization layer.
    pub fn new(
        vs: &nn::Path<'_>,
        in_channels: i64,
        out_channels: i64,
        kernel: [i64; N],
        config: ConvNormActivationConfig<N>,
    ) -> Result<Self> {
        let norm = |path: &nn::Path<'_>, channels| -> Box<dyn ModuleT> {
            let config =
                nn::BatchNormConfig { ws_init: nn::Init::Const(1.0), ..Default::default() };
            match N {
                1 => Box::new(nn::batch_norm1d(path, channels, config)),
                2 => Box::new(nn::batch_norm2d(path, channels, config)),
                3 => Box::new(nn::batch_norm3d(path, channels, config)),
                _ => unreachable!("the Module bound restricts convolution dimensionality"),
            }
        };
        Self::with_norm(vs, in_channels, out_channels, kernel, config, Some(&norm))
    }

    /// Constructs a block with a custom normalization or no normalization.
    pub fn with_norm(
        vs: &nn::Path<'_>,
        in_channels: i64,
        out_channels: i64,
        kernel: [i64; N],
        config: ConvNormActivationConfig<N>,
        norm: Option<&NormFactory<'_>>,
    ) -> Result<Self> {
        let groups = config.groups;
        if in_channels <= 0
            || out_channels <= 0
            || groups <= 0
            || in_channels % groups != 0
            || out_channels % groups != 0
            || kernel.iter().chain(&config.stride).chain(&config.dilation).any(|&v| v <= 0)
            || config.padding.as_ref().is_some_and(|p| p.iter().any(|&v| v < 0))
        {
            return Err(invalid(
                "invalid ConvNormActivation channels, kernel, stride, dilation, padding or groups",
            ));
        }
        let padding = match config.padding {
            Some(padding) => padding,
            None => {
                let mut padding = [0; N];
                for axis in 0..N {
                    padding[axis] = ((kernel[axis] - 1) / 2)
                        .checked_mul(config.dilation[axis])
                        .ok_or_else(|| invalid("convolution padding overflow"))?;
                }
                padding
            }
        };
        let init = uniform_init(
            kernel.iter().fold((in_channels / groups) as f64, |fan, &size| fan * size as f64),
        );
        let conv = nn::conv(
            vs / "0",
            in_channels,
            out_channels,
            kernel,
            nn::ConvConfigND {
                stride: config.stride,
                padding,
                dilation: config.dilation,
                groups,
                bias: config.bias.unwrap_or(norm.is_none()),
                ws_init: init,
                bs_init: init,
                padding_mode: nn::PaddingMode::Zeros,
            },
        );
        Ok(Self {
            conv,
            norm: norm.map(|factory| factory(&(vs / "1"), out_channels)),
            out_channels,
            activation: config.activation,
        })
    }
}

impl<const N: usize> ModuleT for ConvNormActivation<N>
where
    nn::Conv<[i64; N]>: Module,
{
    fn forward_t(&self, input: &Tensor, training: bool) -> Tensor {
        let mut output = self.conv.forward(input);
        if let Some(norm) = &self.norm {
            output = norm.forward_t(&output, training);
        }
        if let Some(activation) = self.activation {
            output = activation(&output);
        }
        output
    }
}

#[derive(Debug)]
pub struct SqueezeExcitation {
    pub fc1: nn::Conv2D,
    pub fc2: nn::Conv2D,
    pub activation: fn(&Tensor) -> Tensor,
    pub scale_activation: fn(&Tensor) -> Tensor,
}

impl SqueezeExcitation {
    pub fn new(vs: &nn::Path<'_>, input_channels: i64, squeeze_channels: i64) -> Result<Self> {
        Self::with_activations(vs, input_channels, squeeze_channels, Tensor::relu, Tensor::sigmoid)
    }

    pub fn with_activations(
        vs: &nn::Path<'_>,
        input_channels: i64,
        squeeze_channels: i64,
        activation: fn(&Tensor) -> Tensor,
        scale_activation: fn(&Tensor) -> Tensor,
    ) -> Result<Self> {
        if input_channels <= 0 || squeeze_channels <= 0 {
            return Err(invalid("squeeze/excitation channels must be positive"));
        }
        let layer = |name, input, output| {
            let init = uniform_init(input as f64);
            nn::conv2d(
                vs / name,
                input,
                output,
                1,
                nn::ConvConfig { ws_init: init, bs_init: init, ..Default::default() },
            )
        };
        Ok(Self {
            fc1: layer("fc1", input_channels, squeeze_channels),
            fc2: layer("fc2", squeeze_channels, input_channels),
            activation,
            scale_activation,
        })
    }
}

impl Module for SqueezeExcitation {
    fn forward(&self, input: &Tensor) -> Tensor {
        let pooled = input.adaptive_avg_pool2d([1, 1]);
        let squeezed = (self.activation)(&self.fc1.forward(&pooled));
        let scale = (self.scale_activation)(&self.fc2.forward(&squeezed));
        input * scale
    }
}

#[derive(Debug, Clone, Copy)]
pub struct MlpConfig {
    pub bias: bool,
    pub dropout: f64,
    pub activation: fn(&Tensor) -> Tensor,
}

impl Default for MlpConfig {
    fn default() -> Self {
        Self { bias: true, dropout: 0.0, activation: Tensor::relu }
    }
}

/// Linear layers with optional normalization and dropout, applied along the last axis.
#[derive(Debug)]
pub struct Mlp {
    layers: nn::SequentialT,
}

impl Mlp {
    pub fn new(
        vs: &nn::Path<'_>,
        in_channels: i64,
        channels: &[i64],
        config: MlpConfig,
    ) -> Result<Self> {
        Self::with_norm(vs, in_channels, channels, config, None)
    }

    pub fn with_norm(
        vs: &nn::Path<'_>,
        in_channels: i64,
        channels: &[i64],
        config: MlpConfig,
        norm: Option<&NormFactory<'_>>,
    ) -> Result<Self> {
        check_probability(config.dropout)?;
        if in_channels <= 0 || channels.is_empty() || channels.iter().any(|&v| v <= 0) {
            return Err(invalid("an MLP requires positive input and output dimensions"));
        }
        let mut layers = nn::seq_t();
        let mut input = in_channels;
        for (index, &output) in channels.iter().enumerate() {
            let init = uniform_init(input as f64);
            let layer = nn::linear(
                vs / layers.len(),
                input,
                output,
                nn::LinearConfig { ws_init: init, bs_init: Some(init), bias: config.bias },
            );
            layers = layers.add(layer);
            if index + 1 < channels.len() {
                if let Some(factory) = norm {
                    let norm = factory(&(vs / layers.len()), output);
                    layers = layers.add_fn_t(move |t, train| norm.forward_t(t, train));
                }
                layers = layers.add_fn(config.activation);
            }
            let p = config.dropout;
            layers = layers.add_fn_t(move |t, train| t.dropout(p, train));
            input = output;
        }
        Ok(Self { layers })
    }
}

impl ModuleT for Mlp {
    fn forward_t(&self, input: &Tensor, training: bool) -> Tensor {
        self.layers.forward_t(input, training)
    }
}

pub use Mlp as MLP;

/// A parameter-free axis permutation for sequential models.
#[derive(Debug, Clone)]
pub struct Permute(pub Vec<i64>);

impl Module for Permute {
    fn forward(&self, input: &Tensor) -> Tensor {
        input.permute(self.0.as_slice())
    }
}

fn uniform_init(fan_in: f64) -> nn::Init {
    let bound = 1.0 / fan_in.sqrt();
    nn::Init::Uniform { lo: -bound, up: bound }
}
