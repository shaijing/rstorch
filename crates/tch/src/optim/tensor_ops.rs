use super::optimizer::error;
use crate::{Result, Tensor};

pub(super) fn copy_tensor(value: &Option<Tensor>) -> Result<Option<Tensor>> {
    value.as_ref().map(|tensor| tensor.f_clone_with_memory_format(None)).transpose()
}

pub(super) fn reject_sparse(grad: &Tensor, algorithm: &str) -> Result<()> {
    if grad.is_sparse() {
        Err(error(format!("{algorithm} does not support sparse gradients")))
    } else {
        Ok(())
    }
}

pub(super) fn coupled_decay(param: &Tensor, grad: &Tensor, decay: f64) -> Result<Tensor> {
    if decay == 0. {
        Ok(grad.shallow_clone())
    } else {
        grad.f_add_tensor_with_alpha(param, decay)
    }
}

pub(super) fn real_view(tensor: &Tensor) -> Result<Tensor> {
    if tensor.f_is_complex()? {
        tensor.f_view_as_real()
    } else {
        Ok(tensor.shallow_clone())
    }
}

pub(super) fn zeros_state<'a>(
    state: &'a mut Option<Tensor>,
    like: &Tensor,
) -> Result<&'a mut Tensor> {
    Ok(match state {
        Some(value) => value,
        slot @ None => slot.insert(like.f_zeros_like()?),
    })
}
