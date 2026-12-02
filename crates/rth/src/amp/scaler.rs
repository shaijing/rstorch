use crate::{optim::OptimizerStep, Device, Kind, Result, RthError, Tensor};
use std::collections::HashMap;
use std::ops::{Deref, DerefMut};
use std::sync::Mutex;

/// A stable identity for an optimizer across moves. Borrow the optimizer through
/// this wrapper for zeroing gradients, scheduling, and accessing its state.
pub struct ScaledOptimizer<O> {
    optimizer: O,
    id: u64,
}

impl<O> ScaledOptimizer<O> {
    pub fn new(optimizer: O) -> Self {
        static NEXT_ID: Mutex<u64> = Mutex::new(0);
        let mut next = NEXT_ID.lock().expect("GradScaler optimizer ID lock poisoned");
        let id = *next;
        *next = id.checked_add(1).expect("GradScaler optimizer IDs exhausted");
        Self { optimizer, id }
    }

    pub fn into_inner(self) -> O {
        self.optimizer
    }
}

impl<O> Deref for ScaledOptimizer<O> {
    type Target = O;
    fn deref(&self) -> &O {
        &self.optimizer
    }
}

impl<O> DerefMut for ScaledOptimizer<O> {
    fn deref_mut(&mut self) -> &mut O {
        &mut self.optimizer
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradScalerConfig {
    pub initial_scale: f32,
    pub growth_factor: f64,
    pub backoff_factor: f64,
    pub growth_interval: i32,
    pub enabled: bool,
}

impl Default for GradScalerConfig {
    fn default() -> Self {
        Self {
            initial_scale: 65536.0,
            growth_factor: 2.0,
            backoff_factor: 0.5,
            growth_interval: 2000,
            enabled: true,
        }
    }
}

/// Persistent state at an iteration boundary.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradScalerState {
    pub config: GradScalerConfig,
    pub scale: f32,
    pub growth_tracker: i32,
}

#[derive(Debug, Clone, Copy)]
enum Stage {
    Unscaled(bool),
    Stepped(bool),
    Failed,
}

/// Dynamic loss scaling for CPU and CUDA.
///
/// Scale the loss and run backward. Call [Self::unscale] before clipping, or let
/// [Self::step] unscale automatically. Call [Self::update] once after processing
/// all optimizers that used this scale. For gradient accumulation, defer
/// unscaling and stepping until all microbatches have run backward.
///
/// ```
/// use rth::{Kind, Tensor, amp::{GradScaler, ScaledOptimizer}, optim::{Optimizer, Sgd}};
///
/// # fn main() -> rth::Result<()> {
/// let weight = Tensor::from(2.0f32).set_requires_grad(true);
/// let optimizer = Optimizer::new([weight.shallow_clone()], Sgd::default(), 0.1)?;
/// let mut optimizer = ScaledOptimizer::new(optimizer);
/// let mut scaler = GradScaler::default();
/// let loss = weight.square().sum(Kind::Float);
/// scaler.scale(&loss)?.f_backward()?;
/// let stepped = scaler.step(&mut optimizer)?;
/// scaler.update()?;
/// assert!(stepped);
/// # Ok(())
/// # }
/// ```
#[derive(Debug)]
pub struct GradScaler {
    state: GradScalerState,
    scaled: bool,
    optimizers: HashMap<u64, Stage>,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::new(GradScalerConfig::default()).expect("valid default GradScaler configuration")
    }
}

impl GradScaler {
    pub fn new(config: GradScalerConfig) -> Result<Self> {
        let state = GradScalerState { config, scale: config.initial_scale, growth_tracker: 0 };
        validate(state)?;
        Ok(Self { state, scaled: false, optimizers: HashMap::new() })
    }

    pub fn is_enabled(&self) -> bool {
        self.state.config.enabled
    }

    pub fn get_scale(&self) -> f32 {
        if self.is_enabled() {
            self.state.scale
        } else {
            1.0
        }
    }

    /// Scales one loss using the current iteration's scale.
    pub fn scale(&mut self, loss: &Tensor) -> Result<Tensor> {
        if !self.is_enabled() {
            return Ok(loss.shallow_clone());
        }
        if !matches!(loss.device(), Device::Cpu | Device::Cuda(_)) {
            return Err(error("GradScaler supports CPU and CUDA losses"));
        }
        let scale = Tensor::f_full([], f64::from(self.state.scale), (Kind::Float, loss.device()))?;
        let scaled = loss.f_mul(&scale)?;
        self.scaled = true;
        Ok(scaled)
    }

    /// Unscales an optimizer's gradients and returns whether overflow was found.
    /// Call at most once per optimizer per iteration.
    pub fn unscale(&mut self, optimizer: &mut ScaledOptimizer<impl OptimizerStep>) -> Result<bool> {
        if !self.is_enabled() {
            return Ok(false);
        }
        if !self.scaled {
            return Err(error("call GradScaler::scale before unscaling"));
        }
        if self.optimizers.contains_key(&optimizer.id) {
            return Err(error("optimizer has already been unscaled or stepped this iteration"));
        }
        let parameters = optimizer.trainable_variables();
        let pointers: Vec<_> = parameters.iter().map(|p| p.c_tensor).collect();
        let _guard = crate::no_grad_guard();
        let inverse_scale = f64::from(self.state.scale).recip() as f32;
        // A native failure may occur after some gradients have been unscaled.
        self.optimizers.insert(optimizer.id, Stage::Failed);
        let result = unsafe_torch_err!(rth_sys::amp::grad_scaling::at_amp_unscale_gradients(
            pointers.as_ptr(),
            pointers.len(),
            inverse_scale
        ));
        if result == 0 {
            self.optimizers.remove(&optimizer.id);
            return Err(error("optimizer has no gradients to unscale"));
        }
        let overflow = result == 2;
        self.optimizers.insert(optimizer.id, Stage::Unscaled(overflow));
        Ok(overflow)
    }

    /// Returns true when the optimizer ran, or false when overflow skipped it.
    pub fn step(&mut self, optimizer: &mut ScaledOptimizer<impl OptimizerStep>) -> Result<bool> {
        if !self.is_enabled() {
            optimizer.f_step()?;
            return Ok(true);
        }
        let overflow = match self.optimizers.get(&optimizer.id) {
            Some(Stage::Unscaled(overflow)) => *overflow,
            Some(Stage::Stepped(_)) => {
                return Err(error("optimizer has already stepped this iteration"))
            }
            Some(Stage::Failed) => {
                return Err(error("discard the failed GradScaler iteration before retrying"))
            }
            None => self.unscale(optimizer)?,
        };
        self.optimizers.insert(optimizer.id, Stage::Failed);
        if !overflow {
            optimizer.f_step()?;
        }
        self.optimizers.insert(optimizer.id, Stage::Stepped(overflow));
        Ok(!overflow)
    }

    /// Updates the shared scale using the overflow checks from all optimizers.
    pub fn update(&mut self) -> Result<()> {
        if !self.is_enabled() {
            return Ok(());
        }
        if self.optimizers.is_empty() {
            return Err(error("no optimizer gradients were checked this iteration"));
        }
        let mut overflow = false;
        for stage in self.optimizers.values() {
            match *stage {
                Stage::Unscaled(found) | Stage::Stepped(found) => overflow |= found,
                Stage::Failed => {
                    return Err(error("discard the failed GradScaler iteration before updating"))
                }
            }
        }
        let config = self.state.config;
        let mut scale = Tensor::from(self.state.scale);
        let mut tracker = Tensor::from(self.state.growth_tracker);
        let found_inf = Tensor::from(if overflow { 1.0f32 } else { 0.0f32 });
        let _ = scale.f_internal_amp_update_scale_(
            &mut tracker,
            &found_inf,
            config.growth_factor,
            config.backoff_factor,
            i64::from(config.growth_interval),
        )?;
        let next = GradScalerState {
            scale: scale.f_double_value(&[])? as f32,
            growth_tracker: tracker.f_int64_value(&[])? as i32,
            ..self.state
        };
        validate(next)?;
        self.state = next;
        self.discard_iteration();
        Ok(())
    }

    /// Clears per-optimizer bookkeeping after an aborted iteration. Clear the
    /// optimizers' gradients before starting the next iteration.
    pub fn discard_iteration(&mut self) {
        self.optimizers.clear();
        self.scaled = false;
    }

    pub fn state_dict(&self) -> Result<GradScalerState> {
        if self.scaled {
            return Err(error("save GradScaler state at an iteration boundary"));
        }
        Ok(self.state)
    }

    pub fn load_state_dict(&mut self, state: &GradScalerState) -> Result<()> {
        if self.scaled {
            return Err(error("restore GradScaler state at an iteration boundary"));
        }
        validate(*state)?;
        self.state = *state;
        Ok(())
    }
}

fn validate(state: GradScalerState) -> Result<()> {
    let config = state.config;
    if !config.initial_scale.is_finite()
        || config.initial_scale <= 0.0
        || !state.scale.is_finite()
        || state.scale <= 0.0
        || !config.growth_factor.is_finite()
        || config.growth_factor <= 1.0
        || !(0.0 < config.backoff_factor && config.backoff_factor < 1.0)
        || config.growth_interval <= 0
        || !(0..config.growth_interval).contains(&state.growth_tracker)
    {
        return Err(error("invalid GradScaler state or configuration"));
    }
    Ok(())
}

fn error(message: &str) -> RthError {
    RthError::Torch(message.into())
}
