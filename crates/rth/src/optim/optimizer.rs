use crate::nn::{VarStore, Variables};
use crate::{Device, Kind, Result, RthError, Tensor};
use std::collections::{BTreeMap, HashSet};
use std::sync::{Arc, Mutex};

/// Updates parameters using gradients produced by the caller.
pub trait OptimizerStep {
    fn f_zero_grad(&mut self) -> Result<()>;
    /// Applies an in-place update. An error may occur after earlier parameters were updated.
    fn f_step(&mut self) -> Result<()>;
    fn trainable_variables(&self) -> Vec<Tensor>;

    fn f_backward_step(&mut self, loss: &Tensor) -> Result<()> {
        self.f_zero_grad()?;
        loss.f_backward()?;
        self.f_step()
    }
}

/// A step that asks the caller to recompute a loss. Implementations can call it repeatedly.
pub trait OptimizerClosureStep {
    fn f_step_with_closure(&mut self, loss: &mut dyn FnMut() -> Result<Tensor>) -> Result<Tensor>;
}

/// Learning-rate controls shared by optimizers and schedulers.
pub trait ParameterGroups {
    fn group_ids(&self) -> Result<Vec<usize>>;
    fn group_lr(&self, group: usize) -> Result<f64>;
    fn set_group_lr(&mut self, group: usize, lr: f64) -> Result<()>;

    /// Momentum or the first beta, when supported by this parameter group.
    fn group_momentum(&self, _group: usize) -> Result<Option<f64>> {
        Ok(None)
    }

    fn set_group_momentum(&mut self, _group: usize, _momentum: f64) -> Result<()> {
        Err(error("this optimizer has no momentum setting"))
    }
}

/// In-memory snapshots of optimizer state.
/// Use [crate::checkpoint] to persist model, optimizer and scheduler together.
pub trait OptimizerState {
    type State;

    fn state_dict(&mut self) -> Result<Self::State>;
    fn load_state_dict(&mut self, state: &Self::State) -> Result<()>;
}

/// A parameter state that can be copied without sharing mutable tensor storage.
pub trait OptimizerParameterState {
    fn copy_state(&self) -> Result<Self>
    where
        Self: Sized;
}

/// Selects how an optimizer dispatches ATen updates.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OptimizerExecution {
    /// Uses foreach on CUDA for supported algorithms and eager updates otherwise.
    #[default]
    Auto,
    /// Updates parameters individually.
    Eager,
    /// Uses ATen tensor-list operations.
    Foreach,
    /// Uses an algorithm-specific ATen fused kernel.
    Fused,
}

/// A parameter with a defined gradient and its mutable algorithm state.
pub struct OptimizerParameter<'a, S> {
    pub parameter: &'a mut Tensor,
    pub gradient: Tensor,
    pub state: &'a mut S,
}

/// Per-group configuration and update rules for an optimizer.
pub trait OptimizerConfig: Clone {
    type State: Default;

    fn validate(&self) -> Result<()> {
        Ok(())
    }

    /// Updates a parameter that has a gradient. Gradient tracking is disabled.
    fn update(
        &self,
        lr: f64,
        param: &mut Tensor,
        grad: &Tensor,
        state: &mut Self::State,
    ) -> Result<()>;

    /// Reports the execution modes accepted by this algorithm.
    fn supports_execution(&self, execution: OptimizerExecution) -> bool {
        matches!(execution, OptimizerExecution::Auto | OptimizerExecution::Eager)
    }

    /// Updates the parameters with defined gradients in one group. Gradient
    /// tracking is disabled. Override this method for foreach or fused updates.
    fn update_batch(
        &self,
        lr: f64,
        execution: OptimizerExecution,
        parameters: &mut [OptimizerParameter<'_, Self::State>],
    ) -> Result<()> {
        if !matches!(execution, OptimizerExecution::Auto | OptimizerExecution::Eager) {
            return Err(error("optimizer does not implement this batch update"));
        }
        for entry in parameters {
            self.update(lr, entry.parameter, &entry.gradient, entry.state)?;
        }
        Ok(())
    }

    fn momentum(&self) -> Option<f64> {
        None
    }

    fn set_momentum(&mut self, _momentum: f64) -> Result<()> {
        Err(error("this optimizer has no momentum setting"))
    }

    fn set_weight_decay(&mut self, _decay: f64) -> Result<()> {
        Err(error("this optimizer has no weight decay setting"))
    }

    /// Tracks current and subsequently registered trainable variables in the store.
    fn build(self, vs: &VarStore, lr: f64) -> Result<Optimizer<Self>> {
        let mut optimizer = Optimizer::empty(self, lr)?;
        optimizer.variables = Some(Arc::clone(&vs.variables_));
        optimizer.sync_variables()?;
        Ok(optimizer)
    }
}

struct Group<A: OptimizerConfig> {
    config: A,
    lr: f64,
    params: Vec<(Tensor, A::State)>,
}

/// Applies a Rust update rule to ordered parameter groups.
pub struct Optimizer<A: OptimizerConfig> {
    default_config: A,
    default_lr: f64,
    groups: BTreeMap<usize, Group<A>>,
    identities: HashSet<usize>,
    variables: Option<Arc<Mutex<Variables>>>,
    registered: usize,
    execution: OptimizerExecution,
}

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct ParameterSpec {
    shape: Vec<i64>,
    kind: Kind,
    #[serde(deserialize_with = "crate::checkpoint::tensor::deserialize_device")]
    device: Device,
}

impl ParameterSpec {
    fn new(tensor: &Tensor) -> Self {
        Self { shape: tensor.size(), kind: tensor.kind(), device: tensor.device() }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
struct GroupCheckpoint<A, S> {
    config: A,
    lr: f64,
    params: Vec<(ParameterSpec, S)>,
}

/// An independent optimizer snapshot, matched by group ID and position within each group.
#[derive(serde::Serialize, serde::Deserialize)]
#[serde(bound(
    serialize = "A: serde::Serialize, A::State: serde::Serialize",
    deserialize = "A: serde::Deserialize<'de>, A::State: serde::Deserialize<'de>"
))]
pub struct OptimizerCheckpoint<A: OptimizerConfig> {
    default_config: A,
    default_lr: f64,
    groups: BTreeMap<usize, GroupCheckpoint<A, A::State>>,
}

impl<A: OptimizerConfig> std::fmt::Debug for Optimizer<A> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Optimizer").field("group_ids", &self.groups.keys()).finish_non_exhaustive()
    }
}

pub(super) fn error(message: impl Into<String>) -> RthError {
    RthError::Torch(message.into())
}

pub(super) fn nonnegative(name: &str, value: f64) -> Result<()> {
    if value.is_finite() && value >= 0. {
        Ok(())
    } else {
        Err(error(format!("{name} must be finite and non-negative")))
    }
}

pub(super) fn identity(param: &Tensor) -> usize {
    unsafe { rth_sys::at_tensor_identity(param.c_tensor) }
}

impl<A: OptimizerConfig> Optimizer<A> {
    fn empty(config: A, lr: f64) -> Result<Self> {
        config.validate()?;
        nonnegative("learning rate", lr)?;
        Ok(Self {
            default_config: config,
            default_lr: lr,
            groups: BTreeMap::new(),
            identities: HashSet::new(),
            variables: None,
            registered: 0,
            execution: OptimizerExecution::default(),
        })
    }

    /// Builds an optimizer over explicit parameters, without a variable store.
    pub fn new(params: impl IntoIterator<Item = Tensor>, config: A, lr: f64) -> Result<Self> {
        let mut optimizer = Self::empty(config.clone(), lr)?;
        optimizer.add_param_group(params, config, lr)?;
        Ok(optimizer)
    }

    /// Appends a non-empty parameter group with its own configuration and learning rate.
    pub fn add_param_group(
        &mut self,
        params: impl IntoIterator<Item = Tensor>,
        config: A,
        lr: f64,
    ) -> Result<usize> {
        if self.variables.is_some() {
            return Err(error("add parameters to the optimizer's VarStore"));
        }
        config.validate()?;
        if !config.supports_execution(self.execution) {
            return Err(error("parameter group does not support the optimizer execution mode"));
        }
        nonnegative("learning rate", lr)?;
        let params: Vec<_> = params.into_iter().collect();
        if params.is_empty() {
            return Err(error("optimizer parameter group is empty"));
        }
        let mut new_ids = HashSet::new();
        for param in &params {
            validate_parameter(param)?;
            let id = identity(param);
            if self.identities.contains(&id) || !new_ids.insert(id) {
                return Err(error("duplicate optimizer parameter"));
            }
        }
        let id = match self.groups.last_key_value() {
            Some((&last, _)) => {
                last.checked_add(1).ok_or_else(|| error("parameter group ID overflow"))?
            }
            None => 0,
        };
        self.groups.insert(
            id,
            Group {
                config,
                lr,
                params: params.into_iter().map(|p| (p, A::State::default())).collect(),
            },
        );
        self.identities.extend(new_ids);
        Ok(id)
    }

    /// Returns the execution mode used for all parameter groups.
    pub fn execution(&self) -> OptimizerExecution {
        self.execution
    }

    /// Changes how updates are dispatched, using the existing optimizer state.
    ///
    /// Fused updates require supported tensors. An ineligible tensor is reported
    /// when a gradient becomes available to update it.
    pub fn set_execution(&mut self, execution: OptimizerExecution) -> Result<()> {
        if !self.default_config.supports_execution(execution)
            || !self.groups.values().all(|group| group.config.supports_execution(execution))
        {
            return Err(error(format!("optimizer does not support {execution:?} execution")));
        }
        self.execution = execution;
        Ok(())
    }

    /// Selects an execution mode while building an optimizer.
    pub fn with_execution(mut self, execution: OptimizerExecution) -> Result<Self> {
        self.set_execution(execution)?;
        Ok(self)
    }

    fn sync_variables(&mut self) -> Result<()> {
        let Some(variables) = &self.variables else { return Ok(()) };
        let variables = variables.lock().map_err(|_| error("VarStore lock poisoned"))?;
        let pending = variables
            .trainable_variables
            .get(self.registered..)
            .ok_or_else(|| error("VarStore removed registered optimizer parameters"))?;
        let mut new_ids = HashSet::new();
        for var in pending {
            validate_parameter(&var.tensor)?;
            let id = identity(&var.tensor);
            if self.identities.contains(&id) || !new_ids.insert(id) {
                return Err(error("duplicate optimizer parameter in VarStore"));
            }
        }
        for var in pending {
            let group = self.groups.entry(var.group).or_insert_with(|| Group {
                config: self.default_config.clone(),
                lr: self.default_lr,
                params: Vec::new(),
            });
            group.params.push((var.tensor.shallow_clone(), A::State::default()));
        }
        self.identities.extend(new_ids);
        self.registered += pending.len();
        Ok(())
    }

    fn groups_with_pending(&self) -> Result<BTreeMap<usize, f64>> {
        let mut groups: BTreeMap<_, _> =
            self.groups.iter().map(|(&id, group)| (id, group.lr)).collect();
        if let Some(variables) = &self.variables {
            let variables = variables.lock().map_err(|_| error("VarStore lock poisoned"))?;
            let pending = variables
                .trainable_variables
                .get(self.registered..)
                .ok_or_else(|| error("VarStore removed registered optimizer parameters"))?;
            for var in pending {
                groups.entry(var.group).or_insert(self.default_lr);
            }
        }
        Ok(groups)
    }

    pub fn f_zero_grad(&mut self) -> Result<()> {
        self.sync_variables()?;
        for group in self.groups.values_mut() {
            for (param, _) in &mut group.params {
                param.f_clear_grad()?;
            }
        }
        Ok(())
    }

    pub fn f_step(&mut self) -> Result<()> {
        self.sync_variables()?;
        let _guard = crate::no_grad_guard();
        for group in self.groups.values_mut() {
            if self.execution == OptimizerExecution::Eager {
                for (param, state) in &mut group.params {
                    let grad = param.f_grad()?;
                    if grad.defined() {
                        group.config.update(group.lr, param, &grad, state)?;
                    }
                }
                continue;
            }
            let mut active = Vec::new();
            for (parameter, state) in &mut group.params {
                let gradient = parameter.f_grad()?;
                if gradient.defined() {
                    active.push(OptimizerParameter { parameter, gradient, state });
                }
            }
            if !active.is_empty() {
                group.config.update_batch(group.lr, self.execution, &mut active)?;
            }
        }
        Ok(())
    }

    pub fn zero_grad(&mut self) {
        self.f_zero_grad().unwrap();
    }
    pub fn step(&mut self) {
        self.f_step().unwrap();
    }
    pub fn backward_step(&mut self, loss: &Tensor) {
        self.f_backward_step(loss).unwrap();
    }

    pub fn trainable_variables(&self) -> Vec<Tensor> {
        if let Some(variables) = &self.variables {
            return variables
                .lock()
                .unwrap()
                .trainable_variables
                .iter()
                .map(|var| var.tensor.shallow_clone())
                .collect();
        }
        self.groups
            .values()
            .flat_map(|group| &group.params)
            .map(|(param, _)| param.shallow_clone())
            .collect()
    }

    pub(super) fn parameter_states(
        &mut self,
    ) -> Result<impl Iterator<Item = (&Tensor, &A::State)>> {
        self.sync_variables()?;
        Ok(self
            .groups
            .values()
            .flat_map(|group| &group.params)
            .map(|(param, state)| (param, state)))
    }

    pub fn clip_grad_value(&self, max: f64) {
        let _guard = crate::no_grad_guard();
        for param in self.trainable_variables() {
            let mut grad = param.grad();
            if grad.defined() {
                let _ = grad.clamp_(-max, max);
            }
        }
    }

    pub fn clip_grad_norm(&self, max: f64) {
        let _guard = crate::no_grad_guard();
        let grads: Vec<_> =
            self.trainable_variables().iter().map(Tensor::grad).filter(Tensor::defined).collect();
        if let Some(first) = grads.first() {
            let norms: Vec<_> =
                grads.iter().map(|grad| grad.norm().to_device(first.device())).collect();
            let norm = f64::try_from(Tensor::stack(&norms, 0).norm()).unwrap();
            let scale = max / (norm + 1e-6);
            if scale < 1. {
                for mut grad in grads {
                    let _ = grad.g_mul_scalar_(scale);
                }
            }
        }
    }

    pub fn backward_step_clip(&mut self, loss: &Tensor, max: f64) {
        self.zero_grad();
        loss.backward();
        self.clip_grad_value(max);
        self.step();
    }

    pub fn backward_step_clip_norm(&mut self, loss: &Tensor, max: f64) {
        self.zero_grad();
        loss.backward();
        self.clip_grad_norm(max);
        self.step();
    }

    pub fn set_lr(&mut self, lr: f64) {
        nonnegative("learning rate", lr).unwrap();
        self.default_lr = lr;
        for group in self.groups.values_mut() {
            group.lr = lr;
        }
    }

    pub fn set_lr_group(&mut self, group: usize, lr: f64) {
        self.set_group_lr(group, lr).unwrap();
    }

    pub fn set_momentum(&mut self, momentum: f64) {
        self.change_configs(|config| config.set_momentum(momentum)).unwrap();
    }

    pub fn set_momentum_group(&mut self, group: usize, momentum: f64) {
        self.set_group_momentum(group, momentum).unwrap();
    }

    pub fn set_weight_decay(&mut self, decay: f64) {
        self.change_configs(|config| config.set_weight_decay(decay)).unwrap();
    }

    pub fn set_weight_decay_group(&mut self, group: usize, decay: f64) {
        self.change_group_config(group, |config| config.set_weight_decay(decay)).unwrap();
    }

    fn change_configs(&mut self, change: impl Fn(&mut A) -> Result<()>) -> Result<()> {
        let mut default = self.default_config.clone();
        change(&mut default)?;
        default.validate()?;
        let configs = self
            .groups
            .values()
            .map(|group| {
                let mut config = group.config.clone();
                change(&mut config)?;
                config.validate()?;
                Ok(config)
            })
            .collect::<Result<Vec<_>>>()?;
        for (group, config) in self.groups.values_mut().zip(configs) {
            group.config = config;
        }
        self.default_config = default;
        Ok(())
    }

    fn change_group_config(
        &mut self,
        id: usize,
        change: impl FnOnce(&mut A) -> Result<()>,
    ) -> Result<()> {
        self.sync_variables()?;
        let group = self
            .groups
            .get_mut(&id)
            .ok_or_else(|| error(format!("unknown parameter group {id}")))?;
        let mut config = group.config.clone();
        change(&mut config)?;
        config.validate()?;
        group.config = config;
        Ok(())
    }
}

fn validate_parameter(param: &Tensor) -> Result<()> {
    if param.defined() && param.f_is_leaf()? {
        Ok(())
    } else {
        Err(error("optimizer parameters must be defined leaf tensors"))
    }
}

impl<A: OptimizerConfig> OptimizerStep for Optimizer<A> {
    fn f_zero_grad(&mut self) -> Result<()> {
        Optimizer::f_zero_grad(self)
    }
    fn f_step(&mut self) -> Result<()> {
        Optimizer::f_step(self)
    }
    fn trainable_variables(&self) -> Vec<Tensor> {
        Optimizer::trainable_variables(self)
    }
}

impl<A: OptimizerConfig> OptimizerClosureStep for Optimizer<A> {
    fn f_step_with_closure(&mut self, loss: &mut dyn FnMut() -> Result<Tensor>) -> Result<Tensor> {
        self.f_zero_grad()?;
        let loss = crate::with_grad(|| {
            let loss = loss()?;
            loss.f_backward()?;
            loss.f_detach()
        })?;
        self.f_step()?;
        Ok(loss)
    }
}

impl<A: OptimizerConfig> ParameterGroups for Optimizer<A> {
    fn group_ids(&self) -> Result<Vec<usize>> {
        Ok(self.groups_with_pending()?.into_keys().collect())
    }

    fn group_lr(&self, group: usize) -> Result<f64> {
        self.groups_with_pending()?
            .get(&group)
            .copied()
            .ok_or_else(|| error(format!("unknown parameter group {group}")))
    }

    fn group_momentum(&self, id: usize) -> Result<Option<f64>> {
        if let Some(group) = self.groups.get(&id) {
            return Ok(group.config.momentum());
        }
        if self.groups_with_pending()?.contains_key(&id) {
            return Ok(self.default_config.momentum());
        }
        Err(error(format!("unknown parameter group {id}")))
    }

    fn set_group_momentum(&mut self, id: usize, momentum: f64) -> Result<()> {
        self.change_group_config(id, |config| config.set_momentum(momentum))
    }

    fn set_group_lr(&mut self, id: usize, lr: f64) -> Result<()> {
        nonnegative("learning rate", lr)?;
        self.sync_variables()?;
        let group = self
            .groups
            .get_mut(&id)
            .ok_or_else(|| error(format!("unknown parameter group {id}")))?;
        group.lr = lr;
        Ok(())
    }
}

impl<A: OptimizerConfig> OptimizerState for Optimizer<A>
where
    A::State: OptimizerParameterState,
{
    type State = OptimizerCheckpoint<A>;

    fn state_dict(&mut self) -> Result<Self::State> {
        self.sync_variables()?;
        let mut groups = BTreeMap::new();
        for (&id, group) in &self.groups {
            let params = group
                .params
                .iter()
                .map(|(param, state)| Ok((ParameterSpec::new(param), state.copy_state()?)))
                .collect::<Result<_>>()?;
            groups
                .insert(id, GroupCheckpoint { config: group.config.clone(), lr: group.lr, params });
        }
        Ok(OptimizerCheckpoint {
            default_config: self.default_config.clone(),
            default_lr: self.default_lr,
            groups,
        })
    }

    fn load_state_dict(&mut self, checkpoint: &Self::State) -> Result<()> {
        self.sync_variables()?;
        checkpoint.default_config.validate()?;
        nonnegative("saved default learning rate", checkpoint.default_lr)?;
        for group in checkpoint.groups.values() {
            group.config.validate()?;
            nonnegative("saved group learning rate", group.lr)?;
        }
        if !checkpoint.default_config.supports_execution(self.execution)
            || !checkpoint
                .groups
                .values()
                .all(|group| group.config.supports_execution(self.execution))
        {
            return Err(error("optimizer checkpoint does not support the current execution mode"));
        }
        if self.groups.len() != checkpoint.groups.len() {
            return Err(error("optimizer checkpoint group count differs"));
        }
        let mut states = Vec::new();
        for (&id, group) in &self.groups {
            let saved = checkpoint
                .groups
                .get(&id)
                .ok_or_else(|| error(format!("optimizer checkpoint missing group {id}")))?;
            if group.params.len() != saved.params.len() {
                return Err(error(format!(
                    "optimizer checkpoint parameter count differs in group {id}"
                )));
            }
            for ((param, _), (spec, state)) in group.params.iter().zip(&saved.params) {
                if ParameterSpec::new(param) != *spec {
                    return Err(error(format!(
                        "optimizer checkpoint parameter shape, kind or device differs in group {id}"
                    )));
                }
                states.push(state.copy_state()?);
            }
        }
        self.default_config = checkpoint.default_config.clone();
        self.default_lr = checkpoint.default_lr;
        let mut states = states.into_iter();
        for ((_, group), saved) in self.groups.iter_mut().zip(checkpoint.groups.values()) {
            group.config = saved.config.clone();
            group.lr = saved.lr;
            for (_, state) in &mut group.params {
                *state = states.next().unwrap();
            }
        }
        Ok(())
    }
}
