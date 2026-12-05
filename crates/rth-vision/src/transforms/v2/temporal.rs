use rand::RngCore;
use rth::{Result, Tensor};

use crate::transforms::{Transform, functional as f};

/// Selects evenly spaced temporal indices from `[..., T, C, H, W]`.
/// Repeats frames if the requested sample count exceeds the input length.
pub fn uniform_temporal_subsample(input: &Tensor, samples: i64) -> Result<Tensor> {
    let size = input.size();
    let [.., time, channels, height, width] = size.as_slice() else {
        return Err(f::invalid("temporal subsample expects [..., T, C, H, W]"));
    };
    if samples <= 0 || *time <= 0 || *channels <= 0 || *height <= 0 || *width <= 0 {
        return Err(f::invalid("video dimensions and temporal sample count must be positive"));
    }
    let denominator = (samples - 1).max(1) as i128;
    let mut indices = Vec::new();
    indices.try_reserve_exact(samples as usize).map_err(std::io::Error::other)?;
    indices
        .extend((0..samples).map(|i| (i128::from(i) * i128::from(time - 1) / denominator) as i64));
    input.f_index_select(-4, &Tensor::f_from_slice(&indices)?.f_to_device(input.device())?)
}

#[derive(Debug, Clone, Copy)]
pub struct UniformTemporalSubsample {
    pub num_samples: i64,
}

impl Transform for UniformTemporalSubsample {
    fn apply_with_rng(&self, input: &Tensor, _: &mut dyn RngCore) -> Result<Tensor> {
        uniform_temporal_subsample(input, self.num_samples)
    }
}

impl Transform<crate::tv_tensors::Video> for UniformTemporalSubsample {
    fn apply_with_rng(
        &self,
        input: &crate::tv_tensors::Video,
        _: &mut dyn RngCore,
    ) -> Result<crate::tv_tensors::Video> {
        crate::tv_tensors::Video::new(uniform_temporal_subsample(input.tensor(), self.num_samples)?)
    }
}
