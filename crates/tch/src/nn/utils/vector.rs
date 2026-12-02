use crate::{Device, Kind, Result, TchError, Tensor};
use std::borrow::Borrow;

/// Flattens and concatenates parameters in slice order, preserving gradients.
/// Parameters must be strided tensors on the same device and of the same kind.
pub fn parameters_to_vector(parameters: &[impl Borrow<Tensor>]) -> Result<Tensor> {
    let Some(first) = parameters.first() else {
        return Tensor::f_zeros([0], (Kind::Float, Device::Cpu));
    };
    let first = first.borrow();
    let flat = parameters
        .iter()
        .map(|parameter| {
            let parameter = parameter.borrow();
            validate(parameter, first)?;
            parameter.f_reshape([-1])
        })
        .collect::<Result<Vec<_>>>()?;
    Tensor::f_cat(&flat, 0)
}

/// Copies a flat vector into parameters in slice order without changing their
/// storage or autograd identity. The vector must contain exactly all elements.
pub fn vector_to_parameters(vector: &Tensor, parameters: &[impl Borrow<Tensor>]) -> Result<()> {
    if !vector.defined() || vector.dim() != 1 || (vector.is_sparse() || vector.is_mkldnn()) {
        return Err(TchError::Shape("expected a strided one-dimensional parameter vector".into()));
    }
    let _guard = crate::no_grad_guard();
    // Snapshot once so a vector that aliases a destination can be used safely.
    let source = vector.f_clone_with_memory_format(None)?;
    let mut offset = 0i64;
    let mut copies = Vec::with_capacity(parameters.len());
    for parameter in parameters {
        let parameter = parameter.borrow();
        validate(parameter, vector)?;
        // Reject unsupported layouts and broadcasted destinations before copying.
        if parameter.f_internal_debug_has_internal_overlap()? == 1 {
            return Err(TchError::Shape("parameter storage overlaps itself".into()));
        }
        let count = i64::try_from(parameter.numel()).map_err(|_| size_error())?;
        let end = offset.checked_add(count).ok_or_else(size_error)?;
        let slice = source.f_narrow(0, offset, count)?.f_reshape(parameter.size())?;
        copies.push((parameter.shallow_clone(), slice));
        offset = end;
    }
    if offset != vector.size()[0] {
        return Err(size_error());
    }
    for (mut parameter, slice) in copies {
        parameter.f_copy_(&slice)?;
    }
    Ok(())
}

fn validate(parameter: &Tensor, reference: &Tensor) -> Result<()> {
    if !parameter.defined()
        || (parameter.is_sparse() || parameter.is_mkldnn())
        || parameter.device() != reference.device()
        || parameter.kind() != reference.kind()
    {
        return Err(TchError::Shape(
            "parameters and vector must be strided and share a device and kind".into(),
        ));
    }
    Ok(())
}

fn size_error() -> TchError {
    TchError::Shape("vector length must match the total parameter size".into())
}
