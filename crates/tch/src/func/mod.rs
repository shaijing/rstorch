//! Composable tensor function transformations. Functions take tensor slices
//! and return tensor vectors, preserving the ordering of inputs and outputs.

mod differentiation;
mod module_call;

pub use differentiation::{hessian, jacfwd, jacobian, jacrev, jvp, vjp, Vjp};
pub use module_call::{functional_call, FunctionalCallOptions, NamedTensors};

use crate::{Result, TchError, Tensor};
use torch_sys::func as ffi;

struct Layer(i64);

impl Drop for Layer {
    fn drop(&mut self) {
        unsafe { ffi::at_func_pop_layer() };
    }
}

#[derive(Debug, Clone, Copy, Default)]
#[repr(i32)]
pub enum Randomness {
    #[default]
    Error,
    Same,
    Different,
}

/// Runs the function once with vectorized operators. Each mapped input must
/// have the same batch size. Use `None` to share an input or to require an
/// unmapped output. Negative dimensions count from the end.
pub fn vmap(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
    in_dims: &[Option<i64>],
    out_dims: &[Option<i64>],
    randomness: Randomness,
) -> Result<Vec<Tensor>> {
    if in_dims.len() != inputs.len() {
        return Err(error("vmap requires one input dimension per tensor"));
    }
    let mut size = None;
    let mut dims = Vec::with_capacity(inputs.len());
    for (input, &dim) in inputs.iter().zip(in_dims) {
        if !input.defined() {
            return Err(error("vmap requires defined inputs"));
        }
        let dim = dim.map(|dim| normalize_dim(dim, input.dim())).transpose()?;
        if let Some(dim) = dim {
            let batch = input.size()[dim as usize];
            if size.is_some_and(|size| size != batch) {
                return Err(error("vmap mapped dimensions have different sizes"));
            }
            size = Some(batch);
        }
        dims.push(dim);
    }
    let size = size.ok_or_else(|| error("vmap requires at least one mapped input"))?;
    let layer = Layer(unsafe_torch_err!(ffi::at_func_push_vmap(size, randomness as i32)));
    let args = inputs
        .iter()
        .zip(dims)
        .map(|(input, dim)| match dim {
            Some(dim) => {
                let ptr =
                    unsafe_torch_err!(ffi::at_func_add_batch_dim(input.c_tensor, dim, layer.0));
                Ok(unsafe { Tensor::from_ptr(ptr) })
            }
            None => Ok(input.shallow_clone()),
        })
        .collect::<Result<Vec<_>>>()?;
    let outputs = f(&args)?;
    if outputs.len() != out_dims.len() {
        return Err(error("vmap requires one output dimension per tensor"));
    }
    outputs
        .iter()
        .zip(out_dims)
        .map(|(output, &dim)| {
            let ptr = unsafe_torch_err!(ffi::at_func_remove_batch_dim(
                output.c_tensor,
                layer.0,
                size,
                dim.is_some(),
                dim.unwrap_or_default(),
            ));
            Ok(unsafe { Tensor::from_ptr(ptr) })
        })
        .collect()
}

#[derive(Debug, Clone, Copy, Default)]
pub enum Functionalize {
    /// Replay views as views while replacing in-place operators.
    #[default]
    Mutations,
    /// Replace view operators with their non-aliasing counterparts as well.
    MutationsAndViews,
}

/// Executes the function through ATen's functionalization interpreter.
/// Input mutations are replayed after the callback succeeds, matching eager
/// semantics. Only mutations through the supplied arguments are tracked.
/// An error during replay may occur after an earlier input was updated.
pub fn functionalize(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
    remove: Functionalize,
) -> Result<Vec<Tensor>> {
    let views = matches!(remove, Functionalize::Mutations);
    let layer = Layer(unsafe_torch_err!(ffi::at_func_push_functionalize(views)));
    let mut unique = std::collections::HashMap::<usize, Tensor>::new();
    let mut args = Vec::with_capacity(inputs.len());
    for input in inputs {
        if !input.defined() {
            return Err(error("functionalize requires defined inputs"));
        }
        let id = unsafe { torch_sys::at_tensor_identity(input.c_tensor) };
        let wrapped = match unique.entry(id) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let raw = unsafe_torch_err!(ffi::at_func_wrap_functional(input.c_tensor, layer.0));
                entry.insert(unsafe { Tensor::from_ptr(raw) })
            }
        };
        args.push(wrapped.shallow_clone());
    }
    let outputs = f(&args)?;
    let outputs = outputs
        .iter()
        .map(|output| {
            let raw = unsafe_torch_err!(ffi::at_func_unwrap_functional(output.c_tensor, views));
            Ok(unsafe { Tensor::from_ptr(raw) })
        })
        .collect::<Result<Vec<_>>>()?;
    for input in inputs {
        let id = unsafe { torch_sys::at_tensor_identity(input.c_tensor) };
        if let Some(wrapped) = unique.remove(&id) {
            unsafe_torch_err!(ffi::at_func_propagate_mutation(
                input.c_tensor,
                wrapped.c_tensor,
                views
            ));
        }
    }
    Ok(outputs)
}

fn normalize_dim(dim: i64, rank: usize) -> Result<i64> {
    let rank = rank as i64;
    if (-rank..rank).contains(&dim) {
        Ok(if dim < 0 { dim + rank } else { dim })
    } else {
        Err(error(format!("vmap dimension {dim} is out of range for rank {rank}")))
    }
}

fn error(message: impl Into<String>) -> TchError {
    TchError::Torch(message.into())
}
