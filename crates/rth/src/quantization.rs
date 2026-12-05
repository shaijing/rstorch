//! Eager calibration, quantization-aware training and CPU quantized linear inference.

use crate::{Device, Kind, Result, RthError, Tensor, nn::Linear};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizedDType {
    I8,
    U8,
}

impl QuantizedDType {
    pub fn kind(self) -> Kind {
        match self {
            Self::I8 => Kind::QInt8,
            Self::U8 => Kind::QUInt8,
        }
    }

    fn bounds(self) -> (i64, i64) {
        match self {
            Self::I8 => (-128, 127),
            Self::U8 => (0, 255),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantizationScheme {
    PerTensorAffine,
    PerTensorSymmetric,
    PerChannelAffine { axis: i64 },
    PerChannelSymmetric { axis: i64 },
}

impl QuantizationScheme {
    fn axis(self) -> Option<i64> {
        match self {
            Self::PerChannelAffine { axis } | Self::PerChannelSymmetric { axis } => Some(axis),
            _ => None,
        }
    }

    fn symmetric(self) -> bool {
        matches!(self, Self::PerTensorSymmetric | Self::PerChannelSymmetric { .. })
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ObserverConfig {
    pub dtype: QuantizedDType,
    pub scheme: QuantizationScheme,
    /// Optional reduced range, inclusive at both ends.
    pub range: Option<(i64, i64)>,
    pub eps: f64,
}

impl Default for ObserverConfig {
    fn default() -> Self {
        Self {
            dtype: QuantizedDType::U8,
            scheme: QuantizationScheme::PerTensorAffine,
            range: None,
            eps: f32::EPSILON as f64,
        }
    }
}

impl ObserverConfig {
    fn checked_range(self) -> Result<(i64, i64)> {
        let (low, high) = self.dtype.bounds();
        let (qmin, qmax) = self.range.unwrap_or((low, high));
        if qmin < low
            || qmax > high
            || qmin >= qmax
            || qmin > 0
            || qmax < 0
            || !self.eps.is_finite()
            || self.eps <= 0.
        {
            return Err(error("invalid quantization range or epsilon"));
        }
        Ok((qmin, qmax))
    }
}

#[derive(Debug)]
pub struct QuantizationParams {
    pub scales: Tensor,
    pub zero_points: Tensor,
    pub dtype: QuantizedDType,
    pub axis: Option<i64>,
    pub range: (i64, i64),
}

impl QuantizationParams {
    fn to_cpu(self) -> Result<Self> {
        Ok(Self {
            scales: self.scales.f_to_device(Device::Cpu)?,
            zero_points: self.zero_points.f_to_device(Device::Cpu)?,
            ..self
        })
    }

    fn per_tensor(&self) -> Result<(f64, i64)> {
        if self.axis.is_some() {
            return Err(error("expected per-tensor quantization parameters"));
        }
        Ok((self.scales.f_double_value(&[])?, self.zero_points.f_int64_value(&[])?))
    }

    /// Applies the fake-quantized forward with ATen's straight-through gradient.
    pub fn fake_quantize(&self, input: &Tensor) -> Result<Tensor> {
        let (lo, hi) = self.range;
        if let Some(axis) = self.axis {
            input.f_fake_quantize_per_channel_affine(
                &self.scales,
                &self.zero_points.f_to_kind(Kind::Int)?,
                axis,
                lo,
                hi,
            )
        } else {
            let (scale, zero_point) = self.per_tensor()?;
            input.f_fake_quantize_per_tensor_affine(scale, zero_point, lo, hi)
        }
    }

    pub fn quantize(&self, input: &Tensor) -> Result<Tensor> {
        let _guard = crate::no_grad_guard();
        let input = if self.range == self.dtype.bounds() {
            input.shallow_clone()
        } else {
            self.fake_quantize(input)?
        };
        if let Some(axis) = self.axis {
            input.f_quantize_per_channel(&self.scales, &self.zero_points, axis, self.dtype.kind())
        } else {
            let (scale, zero_point) = self.per_tensor()?;
            input.f_quantize_per_tensor(scale, zero_point, self.dtype.kind())
        }
    }
}

#[derive(Debug)]
struct Statistics {
    min: Tensor,
    max: Tensor,
    axis: Option<i64>,
}

/// Accumulates min/max calibration statistics across observations.
#[derive(Debug)]
pub struct MinMaxObserver {
    config: ObserverConfig,
    range: (i64, i64),
    stats: Option<Statistics>,
}

impl MinMaxObserver {
    pub fn new(config: ObserverConfig) -> Result<Self> {
        Ok(Self { config, range: config.checked_range()?, stats: None })
    }

    pub fn reset(&mut self) {
        self.stats = None;
    }

    pub fn observe(&mut self, input: &Tensor) -> Result<()> {
        if !input.f_is_floating_point()? {
            return Err(error("observers require floating-point input"));
        }
        if input.numel() == 0 {
            return Ok(());
        }
        let _guard = crate::no_grad_guard();
        let input = input.f_to_kind(Kind::Float)?;
        if input.f_isfinite()?.f_all()?.f_int64_value(&[])? == 0 {
            return Err(error("cannot calibrate non-finite input"));
        }
        let rank = input.dim() as i64;
        let axis = self
            .config
            .scheme
            .axis()
            .map(|axis| {
                if (-rank..rank).contains(&axis) {
                    Ok(if axis < 0 { axis + rank } else { axis })
                } else {
                    Err(error("quantization axis is out of range"))
                }
            })
            .transpose()?;
        let (mut min, mut max) = match axis {
            Some(_) if rank == 1 => {
                (input.f_clone_with_memory_format(None)?, input.f_clone_with_memory_format(None)?)
            }
            Some(axis) => {
                let dims: Vec<_> = (0..rank).filter(|&d| d != axis).collect();
                (input.f_amin(&dims[..], false)?, input.f_amax(&dims[..], false)?)
            }
            None => (input.f_min()?, input.f_max()?),
        };
        if let Some(stats) = &self.stats {
            if stats.axis != axis
                || stats.min.size() != min.size()
                || stats.min.device() != min.device()
            {
                return Err(error("observer inputs have incompatible channel shape or device"));
            }
            min = min.f_minimum(&stats.min)?;
            max = max.f_maximum(&stats.max)?;
        }
        self.stats = Some(Statistics { min, max, axis });
        Ok(())
    }

    pub fn calculate_qparams(&self) -> Result<QuantizationParams> {
        let stats = self.stats.as_ref().ok_or_else(|| error("observer has no calibration data"))?;
        let (qmin, qmax) = self.range;
        let min = stats.min.f_clamp_max(0.)?;
        let max = stats.max.f_clamp_min(0.)?;
        let width = (qmax - qmin) as f64;
        let (scales, zero_points) = if self.config.scheme.symmetric() {
            let scales = min
                .f_neg()?
                .f_maximum(&max)?
                .f_div_scalar(width / 2.)?
                .f_clamp_min(self.config.eps)?;
            let zero = match (self.config.dtype, self.config.range) {
                (QuantizedDType::I8, _) => 0,
                (QuantizedDType::U8, None) => 128,
                (QuantizedDType::U8, Some(_)) => (qmin + qmax) / 2,
            };
            let zero_points = Tensor::f_full(scales.size(), zero, (Kind::Int64, scales.device()))?;
            (scales, zero_points)
        } else {
            let scales = max.f_sub(&min)?.f_div_scalar(width)?.f_clamp_min(self.config.eps)?;
            let zero_points = min
                .f_div(&scales)?
                .f_round()?
                .f_neg()?
                .f_add_scalar(qmin)?
                .f_clamp(qmin, qmax)?
                .f_to_kind(Kind::Int64)?;
            (scales, zero_points)
        };
        Ok(QuantizationParams {
            scales,
            zero_points,
            dtype: self.config.dtype,
            axis: stats.axis,
            range: self.range,
        })
    }
}

/// A controllable QAT fake-quantizer. Freeze statistics by disabling observation.
#[derive(Debug)]
pub struct FakeQuantizer {
    pub observer: MinMaxObserver,
    pub observer_enabled: bool,
    pub fake_quant_enabled: bool,
}

impl FakeQuantizer {
    pub fn new(config: ObserverConfig) -> Result<Self> {
        Ok(Self {
            observer: MinMaxObserver::new(config)?,
            observer_enabled: true,
            fake_quant_enabled: true,
        })
    }

    pub fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        if self.observer_enabled {
            self.observer.observe(input)?;
        }
        if self.fake_quant_enabled && input.numel() != 0 {
            self.observer.calculate_qparams()?.fake_quantize(input)
        } else {
            Ok(input.shallow_clone())
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum QuantizationMode {
    Calibration,
    Qat,
}

#[derive(Debug, Clone, Copy)]
pub struct LinearQuantizationConfig {
    pub input: ObserverConfig,
    pub weight: ObserverConfig,
    pub output: ObserverConfig,
}

impl Default for LinearQuantizationConfig {
    fn default() -> Self {
        Self {
            input: ObserverConfig::default(),
            weight: ObserverConfig {
                dtype: QuantizedDType::I8,
                scheme: QuantizationScheme::PerChannelSymmetric { axis: 0 },
                ..Default::default()
            },
            output: ObserverConfig::default(),
        }
    }
}

#[derive(Debug)]
pub struct PreparedLinear {
    linear: Linear,
    pub input: FakeQuantizer,
    pub weight: FakeQuantizer,
    pub output: FakeQuantizer,
}

/// Prepares a linear layer for calibration or QAT. The shared weights still
/// belong to the original VarStore and are visible to its optimizer.
pub fn prepare_linear(
    linear: &Linear,
    config: LinearQuantizationConfig,
    mode: QuantizationMode,
) -> Result<PreparedLinear> {
    if config.input.dtype != QuantizedDType::U8
        || config.output.dtype != QuantizedDType::U8
        || config.weight.dtype != QuantizedDType::I8
        || config.input.scheme.axis().is_some()
        || config.output.scheme.axis().is_some()
        || !matches!(config.weight.scheme.axis(), None | Some(0) | Some(-2))
        || config.output.range.is_some_and(|range| range != (0, 255))
    {
        return Err(error(
            "quantized linear requires per-tensor U8 activations with full output range and I8 weights, per-tensor or per-output-channel",
        ));
    }
    let make = |config| -> Result<_> {
        let mut quantizer = FakeQuantizer::new(config)?;
        quantizer.fake_quant_enabled = matches!(mode, QuantizationMode::Qat);
        Ok(quantizer)
    };
    Ok(PreparedLinear {
        linear: Linear {
            ws: linear.ws.shallow_clone(),
            bs: linear.bs.as_ref().map(Tensor::shallow_clone),
        },
        input: make(config.input)?,
        weight: make(config.weight)?,
        output: make(config.output)?,
    })
}

impl PreparedLinear {
    pub fn forward(&mut self, input: &Tensor) -> Result<Tensor> {
        let input = self.input.forward(input)?;
        let weight = self.weight.forward(&self.linear.ws)?;
        self.output.forward(&input.f_linear(&weight, self.linear.bs.as_ref())?)
    }

    /// Packs CPU QInt8 weights for the native quantized linear operator.
    /// Requires observed input, weight and output statistics.
    pub fn convert(&self) -> Result<QuantizedLinear> {
        let _guard = crate::no_grad_guard();
        let input = self.input.observer.calculate_qparams()?.to_cpu()?;
        let (output_scale, output_zero) = self.output.observer.calculate_qparams()?.per_tensor()?;
        let weight = self
            .weight
            .observer
            .calculate_qparams()?
            .to_cpu()?
            .quantize(&self.linear.ws.f_to_device(Device::Cpu)?.f_to_kind(Kind::Float)?)?;
        let bias = self
            .linear
            .bs
            .as_ref()
            .map(|bias| bias.f_to_device(Device::Cpu)?.f_to_kind(Kind::Float))
            .transpose()?;
        let packed = unsafe_torch_err!(rth_sys::nn::quantization::at_quantized_linear_prepack(
            weight.c_tensor,
            bias.as_ref().map_or(std::ptr::null_mut(), |bias| bias.c_tensor),
        ));
        Ok(QuantizedLinear { input, output_scale, output_zero, packed })
    }
}

pub struct QuantizedLinear {
    input: QuantizationParams,
    output_scale: f64,
    output_zero: i64,
    packed: *mut rth_sys::CIValue,
}

impl Drop for QuantizedLinear {
    fn drop(&mut self) {
        unsafe { rth_sys::ati_free(self.packed) };
    }
}

impl QuantizedLinear {
    /// Runs native CPU inference and returns a QUInt8 output.
    pub fn forward_quantized(&self, input: &Tensor) -> Result<Tensor> {
        if input.device() != Device::Cpu {
            return Err(error("quantized linear requires CPU input"));
        }
        let input = self.input.quantize(&input.f_to_kind(Kind::Float)?)?;
        let c_tensor = unsafe_torch_err!(rth_sys::nn::quantization::at_quantized_linear(
            input.c_tensor,
            self.packed,
            self.output_scale,
            self.output_zero,
        ));
        Ok(Tensor { c_tensor })
    }

    pub fn forward(&self, input: &Tensor) -> Result<Tensor> {
        self.forward_quantized(input)?.f_dequantize()
    }
}

fn error(message: &str) -> RthError {
    RthError::Torch(message.into())
}
