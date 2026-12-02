use crate::{nn::Path, Result, RthError, Tensor};
use std::num::NonZeroUsize;
use std::sync::Mutex;

/// A trainable magnitude and direction. Compute the effective weight on
/// each forward so gradients reach both registered parameters.
#[derive(Debug)]
pub struct WeightNorm {
    pub magnitude: Tensor,
    pub direction: Tensor,
    dim: i64,
}

/// Registers weight-normalized parameters under the given path. Supply an
/// initial weight rather than registering a separate unnormalized parameter.
/// With `dim = None`, one magnitude is used for the entire weight.
pub fn weight_norm(path: &Path<'_>, weight: &Tensor, dim: Option<i64>) -> Result<WeightNorm> {
    check_weight(weight)?;
    let dim = dim.map(|dim| axis(weight, dim)).transpose()?.unwrap_or(-1);
    let _guard = crate::no_grad_guard();
    let direction = weight.f_detach()?.f_clone_with_memory_format(None)?;
    let magnitude = Tensor::f_norm_except_dim(&direction, 2, dim)?;
    Ok(WeightNorm {
        magnitude: path.add("magnitude", magnitude, true),
        direction: path.add("direction", direction, true),
        dim,
    })
}

impl WeightNorm {
    pub fn weight(&self) -> Result<Tensor> {
        if self.direction.f_is_complex()? {
            let norm = Tensor::f_norm_except_dim(&self.direction, 2, self.dim)?;
            return self.direction.f_mul(&self.magnitude.f_div(&norm)?);
        }
        Tensor::f_internal_weight_norm(&self.direction, &self.magnitude, self.dim)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SpectralNormOptions {
    /// Output axis. Set this to 1 for an ungrouped transposed convolution.
    pub dim: i64,
    pub power_iterations: NonZeroUsize,
    pub eps: f64,
}

impl Default for SpectralNormOptions {
    fn default() -> Self {
        Self { dim: 0, power_iterations: NonZeroUsize::MIN, eps: 1e-12 }
    }
}

/// A weight parametrization with persistent singular-vector estimates.
#[derive(Debug)]
pub struct SpectralNorm {
    pub original: Tensor,
    vectors: Option<Mutex<(Tensor, Tensor)>>,
    options: SpectralNormOptions,
}

/// Registers the trainable original weight and non-trainable power iteration
/// buffers under `path`. Use [SpectralNorm::weight] in the forward pass.
pub fn spectral_norm(
    path: &Path<'_>,
    weight: &Tensor,
    mut options: SpectralNormOptions,
) -> Result<SpectralNorm> {
    check_weight(weight)?;
    options.dim = axis(weight, options.dim)?;
    if !options.eps.is_finite() || options.eps <= 0. {
        return Err(RthError::Torch("spectral norm epsilon must be finite and positive".into()));
    }
    let _guard = crate::no_grad_guard();
    let original = weight.f_detach()?.f_clone_with_memory_format(None)?;
    let vectors = if original.dim() == 1 {
        None
    } else {
        let matrix = matrix(&original, options.dim)?;
        let (rows, cols) = matrix.size2()?;
        let tensor_options = (matrix.kind(), matrix.device());
        let u = unit(&Tensor::f_randn([rows], tensor_options)?, options.eps)?;
        let v = unit(&Tensor::f_randn([cols], tensor_options)?, options.eps)?;
        let (u, v) = iterate(&matrix, u, v, 15, options.eps)?;
        Some(Mutex::new((path.add("u", u, false), path.add("v", v, false))))
    };
    Ok(SpectralNorm { original: path.add("original", original, true), vectors, options })
}

impl SpectralNorm {
    /// Computes the effective weight. Training updates the power iteration
    /// buffers. Evaluation reuses the saved estimates.
    pub fn weight(&self, train: bool) -> Result<Tensor> {
        let Some(vectors) = &self.vectors else {
            return unit(&self.original, self.options.eps);
        };
        let matrix = matrix(&self.original, self.options.dim)?;
        let (u, v) = {
            let _guard = crate::no_grad_guard();
            let mut vectors = vectors
                .lock()
                .map_err(|_| RthError::Torch("spectral norm buffer lock poisoned".into()))?;
            if train {
                let (u, v) = iterate(
                    &matrix,
                    vectors.0.shallow_clone(),
                    vectors.1.shallow_clone(),
                    self.options.power_iterations.get(),
                    self.options.eps,
                )?;
                vectors.0.f_copy_(&u)?;
                vectors.1.f_copy_(&v)?;
                (u, v)
            } else {
                // Backward must survive a subsequent forward updating the buffers.
                (
                    vectors.0.f_clone_with_memory_format(None)?,
                    vectors.1.f_clone_with_memory_format(None)?,
                )
            }
        };
        self.original.f_div(&u.f_vdot(&matrix.f_mv(&v)?)?)
    }
}

fn matrix(weight: &Tensor, dim: i64) -> Result<Tensor> {
    weight.f_movedim_int(dim, 0)?.f_flatten(1, -1)
}

fn iterate(
    matrix: &Tensor,
    mut u: Tensor,
    mut v: Tensor,
    count: usize,
    eps: f64,
) -> Result<(Tensor, Tensor)> {
    let adjoint = matrix.f_adjoint()?;
    for _ in 0..count {
        u = unit(&matrix.f_mv(&v)?, eps)?;
        v = unit(&adjoint.f_mv(&u)?, eps)?;
    }
    Ok((u, v))
}

fn unit(vector: &Tensor, eps: f64) -> Result<Tensor> {
    vector.f_div(&vector.f_linalg_vector_norm(2., None::<&[i64]>, false, None)?.f_clamp_min(eps)?)
}

fn check_weight(weight: &Tensor) -> Result<()> {
    if !weight.defined()
        || weight.dim() == 0
        || weight.numel() == 0
        || (!weight.f_is_floating_point()? && !weight.f_is_complex()?)
    {
        Err(RthError::Shape(
            "normalization requires a nonempty floating-point or complex weight tensor".into(),
        ))
    } else {
        Ok(())
    }
}

fn axis(weight: &Tensor, dim: i64) -> Result<i64> {
    let rank = weight.dim() as i64;
    if !(-rank..rank).contains(&dim) {
        return Err(RthError::Shape("normalization axis is out of bounds".into()));
    }
    Ok(if dim < 0 { dim + rank } else { dim })
}
