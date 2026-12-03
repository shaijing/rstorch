//! Top-down feature pyramid networks and extra pyramid levels.

use std::collections::HashSet;

use rth::{nn, Result, RthError, Tensor};

type Features = Vec<(String, Tensor)>;

fn invalid(message: impl Into<String>) -> RthError {
    RthError::Shape(message.into())
}

/// Extends the end of an FPN with additional levels.
pub trait ExtraFpnBlock: std::fmt::Debug + Send {
    fn forward_t(
        &self,
        results: &mut Vec<(String, Tensor)>,
        backbone: &[&Tensor],
        train: bool,
    ) -> Result<()>;
}

#[derive(Debug)]
struct PyramidConv {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: i64,
    padding: i64,
}

impl PyramidConv {
    fn new(
        path: &nn::Path<'_>,
        input_channels: i64,
        output_channels: i64,
        kernel: i64,
        stride: i64,
        padding: i64,
        bias: bool,
    ) -> Result<Self> {
        // torchvision uses Kaiming uniform with a=1, i.e. gain=1.
        let bound = (3.0 / (input_channels as f64 * (kernel * kernel) as f64)).sqrt();
        let weight = path.f_var(
            "weight",
            &[output_channels, input_channels, kernel, kernel],
            nn::Init::Uniform { lo: -bound, up: bound },
        )?;
        let bias = bias
            .then(|| path.f_var("bias", &[output_channels], nn::Init::Const(0.0)))
            .transpose()?;
        Ok(Self { weight, bias, stride, padding })
    }

    fn forward(&self, input: &Tensor) -> Result<Tensor> {
        input.f_conv2d(
            &self.weight,
            self.bias.as_ref(),
            [self.stride; 2],
            [self.padding; 2],
            [1; 2],
            1,
        )
    }
}

#[derive(Debug)]
struct Projection {
    conv: PyramidConv,
    norm: Option<Box<dyn nn::ModuleT>>,
}

impl Projection {
    fn forward_t(&self, input: &Tensor, train: bool) -> Result<Tensor> {
        let result = self.conv.forward(input)?;
        Ok(if let Some(norm) = &self.norm { norm.forward_t(&result, train) } else { result })
    }
}

/// Lateral 1×1 projections with top-down nearest-neighbor fusion followed
/// by 3×3 output projections. Feature names and order are retained.
///
/// Inputs are ordered from shallow to deep, with the highest-resolution
/// feature first. Every level has NCHW layout and the same batch size.
#[derive(Debug)]
pub struct FeaturePyramidNetwork {
    inner_blocks: Vec<Projection>,
    layer_blocks: Vec<Projection>,
    in_channels: Vec<i64>,
    extra: Option<Box<dyn ExtraFpnBlock>>,
}

type NormFactory<'a> = dyn Fn(&nn::Path<'_>, i64) -> Box<dyn nn::ModuleT> + 'a;

impl FeaturePyramidNetwork {
    pub fn new(path: &nn::Path<'_>, in_channels: &[i64], out_channels: i64) -> Result<Self> {
        Self::build(path, in_channels, out_channels, None)
    }

    /// Builds the projections with a normalization layer after each convolution.
    /// Convolution bias is disabled, matching torchvision.
    pub fn new_with_norm<M: nn::ModuleT + 'static>(
        path: &nn::Path<'_>,
        in_channels: &[i64],
        out_channels: i64,
        norm: impl Fn(&nn::Path<'_>, i64) -> M,
    ) -> Result<Self> {
        Self::build(path, in_channels, out_channels, Some(&|path, c| Box::new(norm(path, c))))
    }

    fn build(
        path: &nn::Path<'_>,
        in_channels: &[i64],
        out_channels: i64,
        norm: Option<&NormFactory<'_>>,
    ) -> Result<Self> {
        if in_channels.is_empty()
            || in_channels.iter().any(|&value| value <= 0)
            || out_channels <= 0
        {
            return Err(invalid("an FPN needs nonempty, positive input and output channel counts"));
        }

        let projection = |path: &nn::Path<'_>, input, kernel, padding| -> Result<Projection> {
            Ok(Projection {
                conv: PyramidConv::new(
                    &(path / "0"),
                    input,
                    out_channels,
                    kernel,
                    1,
                    padding,
                    norm.is_none(),
                )?,
                norm: norm.map(|make| make(&(path / "1"), out_channels)),
            })
        };
        let mut inner_blocks = Vec::with_capacity(in_channels.len());
        let mut layer_blocks = Vec::with_capacity(in_channels.len());
        for (index, &channels) in in_channels.iter().enumerate() {
            inner_blocks.push(projection(&(path / "inner_blocks" / index), channels, 1, 0)?);
            layer_blocks.push(projection(&(path / "layer_blocks" / index), out_channels, 3, 1)?);
        }
        Ok(Self { inner_blocks, layer_blocks, in_channels: in_channels.to_vec(), extra: None })
    }

    pub fn with_extra_block(mut self, extra: impl ExtraFpnBlock + 'static) -> Self {
        self.extra = Some(Box::new(extra));
        self
    }

    /// Runs the pyramid with normalization in evaluation mode.
    pub fn forward<S: AsRef<str>>(&self, features: &[(S, Tensor)]) -> Result<Features> {
        self.forward_t(features, false)
    }

    pub fn forward_t<S: AsRef<str>>(
        &self,
        features: &[(S, Tensor)],
        train: bool,
    ) -> Result<Features> {
        if features.len() != self.in_channels.len() {
            return Err(invalid(format!(
                "expected {} FPN levels, got {}",
                self.in_channels.len(),
                features.len()
            )));
        }
        let mut names = HashSet::with_capacity(features.len());
        let mut batch = None;
        for ((name, tensor), &expected) in features.iter().zip(&self.in_channels) {
            let name = name.as_ref();
            if !names.insert(name) {
                return Err(invalid(format!("duplicate FPN feature name {name:?}")));
            }
            let [n, c, h, w]: [i64; 4] = tensor
                .size()
                .try_into()
                .map_err(|_| invalid(format!("FPN feature {name:?} must have NCHW shape")))?;
            if c != expected || h <= 0 || w <= 0 || batch.is_some_and(|prev| prev != n) {
                return Err(invalid(format!("unexpected shape for FPN feature {name:?}")));
            }
            batch = Some(n);
        }

        let mut inner = None::<Tensor>;
        let mut results = Vec::with_capacity(features.len());
        for (index, (name, feature)) in features.iter().enumerate().rev() {
            let lateral = self.inner_blocks[index].forward_t(feature, train)?;
            let fused = if let Some(top_down) = inner {
                let size = lateral.size();
                lateral.f_add(&top_down.f_upsample_nearest2d([size[2], size[3]], None, None)?)?
            } else {
                lateral
            };
            results.push((
                name.as_ref().to_owned(),
                self.layer_blocks[index].forward_t(&fused, train)?,
            ));
            inner = Some(fused);
        }
        results.reverse();
        if let Some(extra) = &self.extra {
            let backbone: Vec<_> = features.iter().map(|(_, feature)| feature).collect();
            extra.forward_t(&mut results, &backbone, train)?;
            names.clear();
            if let Some((name, _)) = results.iter().find(|(name, _)| !names.insert(name.as_str())) {
                return Err(invalid(format!(
                    "extra FPN block produced a duplicate level {name:?}"
                )));
            }
        }
        Ok(results)
    }
}

/// Adds a `pool` level by subsampling the last pyramid map with stride two.
#[derive(Debug, Default, Clone, Copy)]
pub struct LastLevelMaxPool;

impl ExtraFpnBlock for LastLevelMaxPool {
    fn forward_t(&self, results: &mut Features, _: &[&Tensor], _: bool) -> Result<()> {
        let last = &results.last().ok_or_else(|| invalid("missing FPN level for max pooling"))?.1;
        let pooled = last.f_max_pool2d([1, 1], [2, 2], [0, 0], [1, 1], false)?;
        results.push(("pool".to_owned(), pooled));
        Ok(())
    }
}

/// Adds RetinaNet's learned `p6` and `p7` levels.
///
/// Use the last FPN level as the input to P6 when its channel count equals
/// the requested output channel count, or the last backbone level otherwise.
#[derive(Debug)]
pub struct LastLevelP6P7 {
    p6: PyramidConv,
    p7: PyramidConv,
    use_p5: bool,
}

impl LastLevelP6P7 {
    pub fn new(path: &nn::Path<'_>, in_channels: i64, out_channels: i64) -> Result<Self> {
        if in_channels <= 0 || out_channels <= 0 {
            return Err(invalid("P6/P7 channels must be positive"));
        }
        Ok(Self {
            p6: PyramidConv::new(&(path / "p6"), in_channels, out_channels, 3, 2, 1, true)?,
            p7: PyramidConv::new(&(path / "p7"), out_channels, out_channels, 3, 2, 1, true)?,
            use_p5: in_channels == out_channels,
        })
    }
}

impl ExtraFpnBlock for LastLevelP6P7 {
    fn forward_t(&self, results: &mut Features, backbone: &[&Tensor], _: bool) -> Result<()> {
        let input = if self.use_p5 {
            &results.last().ok_or_else(|| invalid("missing FPN level P5"))?.1
        } else {
            backbone.last().copied().ok_or_else(|| invalid("missing backbone level C5"))?
        };
        let p6 = self.p6.forward(input)?;
        let p7 = self.p7.forward(&p6.f_relu()?)?;
        results.extend([("p6".to_owned(), p6), ("p7".to_owned(), p7)]);
        Ok(())
    }
}
