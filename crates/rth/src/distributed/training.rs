use super::{error, ProcessGroup, ReduceOp};
use crate::{
    func::NamedTensors,
    nn::{ModuleT, VarStore},
    optim::OptimizerStep,
    Kind, Result, Tensor,
};
use rth_sys::distributed as ffi;
use std::collections::{HashMap, HashSet};

struct Entry {
    name: String,
    tensor: Tensor,
    group: Option<usize>,
}

fn entries(store: &VarStore, group: &ProcessGroup) -> Result<Vec<Entry>> {
    let variables = store.variables_.lock().map_err(|_| error("model VarStore lock poisoned"))?;
    let groups: HashMap<_, _> = variables
        .trainable_variables
        .iter()
        .map(|var| (identity(&var.tensor), var.group))
        .collect();
    let mut entries: Vec<_> = variables
        .named_variables
        .iter()
        .map(|(name, tensor)| Entry {
            name: name.clone(),
            tensor: tensor.shallow_clone(),
            group: groups.get(&identity(tensor)).copied(),
        })
        .collect();
    drop(variables);
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    let valid = entries.iter().all(|e| {
        e.tensor.defined()
            && e.tensor.device() == group.device()
            && !e.tensor.is_sparse()
            && !e.tensor.is_mkldnn()
    });
    agree(
        group,
        if valid {
            Ok(())
        } else {
            Err(error("model tensors must be defined dense tensors on the group's device"))
        },
    )?;
    let layout = entries
        .iter()
        .map(|e| (&e.name, e.tensor.size(), e.tensor.kind(), e.group, e.tensor.requires_grad()))
        .collect::<Vec<_>>();
    let bytes = serde_json::to_vec(&layout)
        .map_err(|_| error("could not encode distributed parameter layout"))?;
    let length = agree_length(group, bytes.len() as i64)?;
    let payload = Tensor::f_zeros([length], (Kind::Uint8, group.device()))?;
    if !bytes.is_empty() {
        payload
            .f_narrow(0, 0, bytes.len() as i64)?
            .f_copy_(&Tensor::f_from_slice(&bytes)?.f_to_device(group.device())?)?;
    }
    let reference = group.broadcast(&payload, 0)?;
    let compatible = payload.f_equal(&reference)?;
    agree(
        group,
        if compatible {
            Ok(())
        } else {
            Err(error("model parameter layout or device differs across ranks"))
        },
    )?;
    Ok(entries)
}

fn agree_length(group: &ProcessGroup, length: i64) -> Result<i64> {
    let n = Tensor::f_full([], length, (Kind::Int64, group.device()))?;
    group.all_reduce(&n, ReduceOp::Max)?.f_int64_value(&[])
}

pub(super) fn agree<T>(group: &ProcessGroup, local: Result<T>) -> Result<T> {
    let flag = Tensor::f_full([], i64::from(local.is_err()), (Kind::Int64, group.device()))?;
    let failed = group.all_reduce(&flag, ReduceOp::Sum)?.f_int64_value(&[])?;
    if failed == 0 {
        local
    } else {
        local.and_then(|_| Err(error("distributed operation failed on another rank")))
    }
}

fn identity(tensor: &Tensor) -> usize {
    unsafe { rth_sys::at_tensor_identity(tensor.c_tensor) }
}

fn set_grad(parameter: &Tensor, grad: &Tensor) -> Result<()> {
    unsafe_torch_err!(ffi::at_dist_set_grad(parameter.c_tensor, grad.c_tensor));
    Ok(())
}

fn dense_grad(group: &ProcessGroup, parameter: &Tensor) -> Result<Option<Tensor>> {
    let grad = parameter.f_grad()?;
    let present = grad.defined();
    let unsupported = present && (grad.is_sparse() || grad.is_mkldnn());
    let info = Tensor::f_from_slice(&[
        i64::from(present),
        i64::from(unsupported),
        i64::from(parameter.requires_grad()),
    ])?
    .f_to_device(group.device())?;
    let info = group.all_reduce(&info, ReduceOp::Sum)?;
    if info.f_int64_value(&[1])? != 0 {
        return Err(error("distributed training expects dense gradients"));
    }
    let trainable = info.f_int64_value(&[2])?;
    if trainable != 0 && trainable != i64::from(group.size()) {
        return Err(error("parameter requires_grad differs across ranks"));
    }
    if trainable == 0 || info.f_int64_value(&[0])? == 0 {
        return Ok(None);
    }
    if present {
        Ok(Some(grad))
    } else {
        Ok(Some(parameter.f_zeros_like()?))
    }
}

fn broadcast_entries(entries: &[Entry], group: &ProcessGroup, buffers_only: bool) -> Result<()> {
    let _guard = crate::no_grad_guard();
    for entry in entries.iter().filter(|e| !buffers_only || e.group.is_none()) {
        entry.tensor.shallow_clone().f_copy_(&group.broadcast(&entry.tensor, 0)?)?;
    }
    Ok(())
}

/// Replicated data parallel training with explicit gradient synchronization.
/// Call [Self::sync_gradients] once after accumulating local gradients and
/// before the optimizer step, or use [Self::backward_step].
#[derive(Debug)]
pub struct DistributedDataParallel<M> {
    pub model: M,
    group: ProcessGroup,
    entries: Vec<Entry>,
}

impl std::fmt::Debug for Entry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Entry").field("name", &self.name).field("group", &self.group).finish()
    }
}

impl<M> DistributedDataParallel<M> {
    /// Broadcasts parameters and buffers from rank zero. Construct the entire
    /// model before wrapping it, using the same named layout on every rank.
    pub fn new(model: M, store: &VarStore, group: ProcessGroup) -> Result<Self> {
        let entries = entries(store, &group)?;
        broadcast_entries(&entries, &group, false)?;
        Ok(Self { model, group, entries })
    }

    /// Broadcasts replicated buffers from rank zero before a forward pass.
    pub fn broadcast_buffers(&self) -> Result<()> {
        broadcast_entries(&self.entries, &self.group, true)
    }

    pub fn sync_gradients(&self) -> Result<()> {
        let _guard = crate::no_grad_guard();
        let mut updates = Vec::new();
        for entry in &self.entries {
            if entry.group.is_some() {
                if let Some(grad) = dense_grad(&self.group, &entry.tensor)? {
                    updates.push((&entry.tensor, self.group.all_reduce(&grad, ReduceOp::Average)?));
                }
            }
        }
        for (parameter, grad) in updates {
            set_grad(parameter, &grad)?;
        }
        Ok(())
    }

    /// Clears prior gradients, runs backward, averages gradients and updates parameters.
    pub fn backward_step(&self, optimizer: &mut impl OptimizerStep, loss: &Tensor) -> Result<()> {
        agree(&self.group, optimizer.f_zero_grad())?;
        agree(&self.group, loss.f_backward())?;
        self.sync_gradients()?;
        agree(&self.group, optimizer.f_step())
    }
}

impl<M: ModuleT> ModuleT for DistributedDataParallel<M> {
    fn forward_t(&self, input: &Tensor, train: bool) -> Tensor {
        self.model.forward_t(input, train)
    }
}

struct Shard {
    name: String,
    local: Tensor,
    shape: Vec<i64>,
    elements: i64,
    width: i64,
}

/// Fully sharded training for stateless Rust forward functions. Parameters and
/// optimizer states reside on their local rank between iterations. Forward and
/// backward materialize parameters for the callback.
pub struct FullyShardedDataParallel {
    group: ProcessGroup,
    store: VarStore,
    params: Vec<Shard>,
    buffers: NamedTensors,
}

impl FullyShardedDataParallel {
    /// Initializes local shards from rank zero's model. The template store can
    /// be dropped after construction; build the optimizer on [Self::local_store].
    pub fn new(template: &VarStore, group: ProcessGroup) -> Result<Self> {
        let entries = entries(template, &group)?;
        let mut seen = HashSet::new();
        let distinct = entries
            .iter()
            .filter(|entry| entry.group.is_some())
            .all(|entry| seen.insert(identity(&entry.tensor)));
        agree(
            &group,
            if distinct {
                Ok(())
            } else {
                Err(error("FSDP requires unique registered parameters"))
            },
        )?;
        let _guard = crate::no_grad_guard();
        let mut store = VarStore::new(group.device());
        store.set_kind(template.kind());
        let mut params = Vec::new();
        let mut buffers = NamedTensors::new();
        for entry in entries {
            let full = group.broadcast(&entry.tensor, 0)?;
            if let Some(id) = entry.group {
                let elements = full.numel() as i64;
                let width = super::dtensor::chunk_width(elements, group.size() as usize);
                let local = pad(&full.f_reshape([-1])?, width * i64::from(group.size()))?
                    .f_narrow(0, width * i64::from(group.rank()), width)?
                    .f_clone_with_memory_format(None)?;
                let local = register(&store, &entry.name, local, Some(id));
                let _ = local.f_set_requires_grad(entry.tensor.requires_grad())?;
                params.push(Shard { name: entry.name, local, shape: full.size(), elements, width });
            } else {
                let local = register(&store, &entry.name, full, None);
                buffers.insert(entry.name, local);
            }
        }
        Ok(Self { group, store, params, buffers })
    }

    /// Stores local padded parameter shards, replicated buffers and their original group IDs.
    pub fn local_store(&self) -> &VarStore {
        &self.store
    }

    /// Gathers the parameter values for a no-grad forward pass.
    pub fn forward<T>(&self, f: impl FnOnce(&NamedTensors) -> Result<T>) -> Result<T> {
        let _guard = crate::no_grad_guard();
        f(&self.materialize(false)?)
    }

    /// Materializes weights, evaluates a scalar loss, then reduce-scatters its
    /// gradients into the local parameter shards.
    pub fn backward(&self, f: impl FnOnce(&NamedTensors) -> Result<Tensor>) -> Result<Tensor> {
        let values = self.materialize(true)?;
        let loss = agree(&self.group, f(&values))?;
        agree(&self.group, loss.f_backward())?;
        let _guard = crate::no_grad_guard();
        let mut updates = Vec::new();
        for param in &self.params {
            if let Some(grad) = dense_grad(&self.group, &values[&param.name])? {
                let grad = pad(&grad.f_reshape([-1])?, param.width * i64::from(self.group.size()))?;
                let chunks = (0..self.group.size())
                    .map(|i| grad.f_narrow(0, i64::from(i) * param.width, param.width))
                    .collect::<Result<Vec<_>>>()?;
                let grad = self.group.reduce_scatter(&chunks, ReduceOp::Average)?;
                let existing = param.local.f_grad()?;
                let grad = if existing.defined() { existing.f_add(&grad)? } else { grad };
                updates.push((&param.local, grad));
            }
        }
        for (param, grad) in updates {
            set_grad(param, &grad)?;
        }
        loss.f_detach()
    }

    pub fn backward_step(
        &self,
        optimizer: &mut impl OptimizerStep,
        f: impl FnOnce(&NamedTensors) -> Result<Tensor>,
    ) -> Result<Tensor> {
        let mut expected: Vec<_> = self.params.iter().map(|param| identity(&param.local)).collect();
        let mut actual: Vec<_> = optimizer.trainable_variables().iter().map(identity).collect();
        expected.sort_unstable();
        actual.sort_unstable();
        agree(
            &self.group,
            if expected == actual {
                Ok(())
            } else {
                Err(error("FSDP optimizer must own this model's local parameter shards"))
            },
        )?;
        agree(&self.group, optimizer.f_zero_grad())?;
        let loss = self.backward(f)?;
        agree(&self.group, optimizer.f_step())?;
        Ok(loss)
    }

    fn materialize(&self, train: bool) -> Result<NamedTensors> {
        let _guard = crate::no_grad_guard();
        let mut values: NamedTensors =
            self.buffers.iter().map(|(name, t)| (name.clone(), t.shallow_clone())).collect();
        for param in &self.params {
            let gathered = self.group.all_gather(&param.local)?;
            let value = Tensor::f_cat(&gathered, 0)?
                .f_narrow(0, 0, param.elements)?
                .f_reshape(&param.shape[..])?
                .f_detach()?
                .f_set_requires_grad(train && param.local.requires_grad())?;
            values.insert(param.name.clone(), value);
        }
        Ok(values)
    }
}

fn register(store: &VarStore, name: &str, tensor: Tensor, group: Option<usize>) -> Tensor {
    let mut path = store.root().set_group(group.unwrap_or(0));
    let (parents, name) = name.rsplit_once('.').unwrap_or(("", name));
    for parent in parents.split('.').filter(|part| !part.is_empty()) {
        path = path.sub(parent);
    }
    path.add(name, tensor, group.is_some())
}

fn pad(tensor: &Tensor, size: i64) -> Result<Tensor> {
    let remaining = size - tensor.size()[0];
    if remaining == 0 {
        Ok(tensor.shallow_clone())
    } else {
        tensor.f_constant_pad_nd([0, remaining])
    }
}
