//! Layers that infer their input feature or channel count on first use.

use super::{
    batch_norm1d, batch_norm2d, batch_norm3d, conv1d, conv2d, conv3d, conv_transpose1d,
    conv_transpose2d, conv_transpose3d, instance_norm1d, instance_norm2d, instance_norm3d, linear,
    BatchNorm, BatchNormConfig, Conv1D, Conv2D, Conv3D, ConvConfig, ConvTranspose1D,
    ConvTranspose2D, ConvTranspose3D, ConvTransposeConfig, InstanceNorm, InstanceNormConfig,
    Linear, LinearConfig, ModuleT,
};
use crate::nn::var_store::DeferredPath;
use crate::{nn::Path, Result, TchError, Tensor};
use std::borrow::Borrow;
use std::sync::Mutex;

type Factory<M> = Box<dyn Fn(&Path<'_>, &Tensor) -> Result<M> + Send>;

enum LazyState<M> {
    Pending(DeferredPath, Factory<M>),
    Initialized(M),
}

/// A module that registers its parameters once, using the first input shape.
/// Call `materialize` with a representative input before loading a checkpoint.
pub struct Lazy<M> {
    state: Mutex<LazyState<M>>,
}

impl<M> std::fmt::Debug for Lazy<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lazy").field("initialized", &self.is_initialized()).finish()
    }
}

impl<M> Lazy<M> {
    fn new(
        path: &Path<'_>,
        factory: impl Fn(&Path<'_>, &Tensor) -> Result<M> + Send + 'static,
    ) -> Self {
        Self { state: Mutex::new(LazyState::Pending(path.deferred(), Box::new(factory))) }
    }

    pub fn is_initialized(&self) -> bool {
        self.state.lock().is_ok_and(|state| matches!(&*state, LazyState::Initialized(_)))
    }

    pub fn materialize(&self, sample: &Tensor) -> Result<()> {
        self.with_initialized(sample, |_| ())
    }

    fn with_initialized<T>(&self, input: &Tensor, f: impl FnOnce(&M) -> T) -> Result<T> {
        let mut state =
            self.state.lock().map_err(|_| TchError::Torch("lazy layer lock poisoned".into()))?;
        if let LazyState::Pending(path, factory) = &*state {
            *state = LazyState::Initialized(factory(&path.path(), input)?);
        }
        match &*state {
            LazyState::Initialized(module) => Ok(f(module)),
            LazyState::Pending(..) => unreachable!(),
        }
    }

    /// Inspects the materialized layer, if any.
    pub fn with_layer<T>(&self, f: impl FnOnce(&M) -> T) -> Option<T> {
        let state = self.state.lock().ok()?;
        match &*state {
            LazyState::Initialized(layer) => Some(f(layer)),
            LazyState::Pending(..) => None,
        }
    }
}

impl<M: ModuleT> Lazy<M> {
    pub fn try_forward_t(&self, input: &Tensor, train: bool) -> Result<Tensor> {
        self.with_initialized(input, |module| module.forward_t(input, train))
    }
}

impl<M: ModuleT> ModuleT for Lazy<M> {
    fn forward_t(&self, xs: &Tensor, train: bool) -> Tensor {
        self.try_forward_t(xs, train).unwrap()
    }
}

pub type LazyLinear = Lazy<Linear>;

pub fn lazy_linear<'a>(
    vs: impl Borrow<Path<'a>>,
    out_features: i64,
    config: LinearConfig,
) -> LazyLinear {
    assert!(out_features > 0, "lazy linear output size must be positive");
    Lazy::new(vs.borrow(), move |path, input| {
        let features = input.size().last().copied().filter(|&size| size > 0).ok_or_else(|| {
            TchError::Shape("lazy linear requires a nonempty feature dimension".into())
        })?;
        Ok(linear(path, features, out_features, config))
    })
}

fn spatial_channels(input: &Tensor, dims: usize) -> Result<i64> {
    let shape = input.size();
    match shape.len().checked_sub(dims) {
        Some(1) => Ok(shape[0]),
        Some(2) => Ok(shape[1]),
        _ => Err(TchError::Shape(
            "invalid lazy convolution or instance normalization input rank".into(),
        )),
    }
}

macro_rules! lazy_conv {
    ($name:ident, $ctor:ident, $eager:ident, $layer:ty, $config:ty, $dims:literal) => {
        pub type $name = Lazy<$layer>;

        pub fn $ctor<'a>(
            vs: impl Borrow<Path<'a>>,
            out_channels: i64,
            kernel: i64,
            config: $config,
        ) -> $name {
            assert!(
                config.groups > 0
                    && out_channels > 0
                    && kernel > 0
                    && out_channels % config.groups == 0,
                "invalid lazy convolution configuration"
            );
            Lazy::new(vs.borrow(), move |path, input| {
                let channels = spatial_channels(input, $dims)?;
                if channels <= 0 || channels % config.groups != 0 {
                    return Err(TchError::Shape(
                        "lazy convolution channels must be positive and divisible by groups".into(),
                    ));
                }
                Ok($eager(path, channels, out_channels, kernel, config))
            })
        }
    };
}

lazy_conv!(LazyConv1D, lazy_conv1d, conv1d, Conv1D, ConvConfig, 1);
lazy_conv!(LazyConv2D, lazy_conv2d, conv2d, Conv2D, ConvConfig, 2);
lazy_conv!(LazyConv3D, lazy_conv3d, conv3d, Conv3D, ConvConfig, 3);
lazy_conv!(
    LazyConvTranspose1D,
    lazy_conv_transpose1d,
    conv_transpose1d,
    ConvTranspose1D,
    ConvTransposeConfig,
    1
);
lazy_conv!(
    LazyConvTranspose2D,
    lazy_conv_transpose2d,
    conv_transpose2d,
    ConvTranspose2D,
    ConvTransposeConfig,
    2
);
lazy_conv!(
    LazyConvTranspose3D,
    lazy_conv_transpose3d,
    conv_transpose3d,
    ConvTranspose3D,
    ConvTransposeConfig,
    3
);

pub type LazyBatchNorm = Lazy<BatchNorm>;
pub type LazyInstanceNorm = Lazy<InstanceNorm>;

macro_rules! lazy_norm {
    ($ctor:ident, $eager:ident, $layer:ty, $config:ty, $channels:expr) => {
        pub fn $ctor<'a>(vs: impl Borrow<Path<'a>>, config: $config) -> $layer {
            Lazy::new(vs.borrow(), move |path, input| {
                let channels = ($channels)(input)?;
                if channels <= 0 {
                    return Err(TchError::Shape(
                        "lazy normalization requires positive channels".into(),
                    ));
                }
                Ok($eager(path, channels, config))
            })
        }
    };
}

fn batch_channels(input: &Tensor, dims: usize) -> Result<i64> {
    let shape = input.size();
    if shape.len() == dims + 2 || (dims == 1 && shape.len() == 2) {
        Ok(shape[1])
    } else {
        Err(TchError::Shape("invalid lazy batch normalization input rank".into()))
    }
}

lazy_norm!(lazy_batch_norm1d, batch_norm1d, LazyBatchNorm, BatchNormConfig, |x| batch_channels(
    x, 1
));
lazy_norm!(lazy_batch_norm2d, batch_norm2d, LazyBatchNorm, BatchNormConfig, |x| batch_channels(
    x, 2
));
lazy_norm!(lazy_batch_norm3d, batch_norm3d, LazyBatchNorm, BatchNormConfig, |x| batch_channels(
    x, 3
));
lazy_norm!(lazy_instance_norm1d, instance_norm1d, LazyInstanceNorm, InstanceNormConfig, |x| {
    spatial_channels(x, 1)
});
lazy_norm!(lazy_instance_norm2d, instance_norm2d, LazyInstanceNorm, InstanceNormConfig, |x| {
    spatial_channels(x, 2)
});
lazy_norm!(lazy_instance_norm3d, instance_norm3d, LazyInstanceNorm, InstanceNormConfig, |x| {
    spatial_channels(x, 3)
});
