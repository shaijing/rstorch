use rth::optim::OptimizerConfig;
use rth::{Result, RthError, Tensor};

/// A custom Adam update rule for dense gradients and row-sparse COO gradients.
#[derive(Clone, Copy)]
pub struct SparseAdam {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub force_sparse: bool,
}

impl Default for SparseAdam {
    fn default() -> Self {
        Self { beta1: 0.9, beta2: 0.999, eps: 1e-8, force_sparse: false }
    }
}

#[derive(Default)]
pub struct State {
    moments: Option<(Tensor, Tensor)>,
    step: u64,
}

impl OptimizerConfig for SparseAdam {
    type State = State;

    fn validate(&self) -> Result<()> {
        if !(0.0..1.0).contains(&self.beta1) || !(0.0..1.0).contains(&self.beta2) {
            return Err(RthError::Torch("Adam betas must be in [0, 1)".into()));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(RthError::Torch("Adam epsilon must be finite and positive".into()));
        }
        Ok(())
    }

    fn update(&self, lr: f64, param: &mut Tensor, grad: &Tensor, state: &mut State) -> Result<()> {
        if state.moments.is_none() {
            state.moments = Some((param.f_zeros_like()?, param.f_zeros_like()?));
        }
        let (mean, variance) = state.moments.as_mut().unwrap();
        let step = state.step + 1;
        let step_size = -lr / (1.0 - self.beta1.powf(step as f64));
        let variance_correction = 1.0 - self.beta2.powf(step as f64);

        if grad.is_sparse() || self.force_sparse {
            let grad = if grad.is_sparse() {
                grad.f_coalesce()?
            } else {
                grad.f_to_sparse_sparse_dim(1)?.f_coalesce()?
            };
            let indices = grad.f_indices()?;
            if indices.size()[0] != 1 {
                return Err(RthError::Torch(
                    "Sparse Adam requires row-sparse COO gradients".into(),
                ));
            }
            let rows = indices.f_squeeze_dim(0)?;
            let values = grad.f_values()?;
            let next_mean = mean
                .f_index_select(0, &rows)?
                .f_mul_scalar(self.beta1)?
                .f_add(&values.f_mul_scalar(1.0 - self.beta1)?)?;
            let next_variance = variance
                .f_index_select(0, &rows)?
                .f_mul_scalar(self.beta2)?
                .f_add(&values.f_square()?.f_mul_scalar(1.0 - self.beta2)?)?;
            let denom = next_variance
                .f_div_scalar(variance_correction)?
                .f_sqrt()?
                .f_add_scalar(self.eps)?;
            let delta = next_mean.f_div(&denom)?.f_mul_scalar(step_size)?;
            let _ = param.f_index_add_(0, &rows, &delta)?;
            let _ = mean.f_index_copy_(0, &rows, &next_mean)?;
            let _ = variance.f_index_copy_(0, &rows, &next_variance)?;
        } else {
            let next_mean =
                mean.f_mul_scalar(self.beta1)?.f_add(&grad.f_mul_scalar(1.0 - self.beta1)?)?;
            let scaled_grad = grad.f_mul_scalar((1.0 - self.beta2).sqrt())?;
            let next_variance =
                variance.f_mul_scalar(self.beta2)?.f_addcmul(&scaled_grad, &scaled_grad)?;
            let denom = next_variance
                .f_div_scalar(variance_correction)?
                .f_sqrt()?
                .f_add_scalar(self.eps)?;
            let _ = param.f_addcdiv_(&next_mean.f_mul_scalar(step_size)?, &denom)?;
            *mean = next_mean;
            *variance = next_variance;
        }
        state.step = step;
        Ok(())
    }
}
