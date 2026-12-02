use crate::{TchError, Tensor};
use libc::c_int;
use std::borrow::Borrow;
use torch_sys::{at_backward, at_run_backward};

impl Tensor {
    /// Clears the attached gradient, leaving it undefined until the next backward pass.
    pub fn f_clear_grad(&mut self) -> crate::Result<()> {
        unsafe_torch_err!(torch_sys::at_clear_grad(self.c_tensor));
        Ok(())
    }

    /// Clears the attached gradient.
    pub fn clear_grad(&mut self) {
        self.f_clear_grad().unwrap();
    }

    /// Zeroes the gradient tensor attached to this tensor if defined.
    pub fn zero_grad(&mut self) {
        let mut grad = self.grad();
        if grad.defined() {
            let _ = grad.detach_().zero_();
        }
    }

    /// Runs the backward pass, populating the gradient tensors for tensors
    /// which gradients are tracked.
    ///
    /// Gradients tracking can be turned on via `set_requires_grad`.
    pub fn f_backward(&self) -> Result<(), TchError> {
        unsafe_torch_err!(at_backward(self.c_tensor, 0, 0));
        Ok(())
    }

    /// Runs the backward pass, populating the gradient tensors for tensors
    /// which gradients are tracked.
    ///
    /// Gradients tracking can be turned on via `set_requires_grad`.
    /// Panics if the C++ api returns an exception.
    pub fn backward(&self) {
        self.f_backward().unwrap()
    }

    pub fn f_run_backward<T1, T2>(
        tensors: &[T1],
        inputs: &[T2],
        keep_graph: bool,
        create_graph: bool,
    ) -> Result<Vec<Tensor>, TchError>
    where
        T1: Borrow<Tensor>,
        T2: Borrow<Tensor>,
    {
        let mut outputs = vec![std::ptr::null_mut(); inputs.len()];
        let tensors: Vec<_> = tensors.iter().map(|x| x.borrow().c_tensor).collect();
        let inputs: Vec<_> = inputs.iter().map(|x| x.borrow().c_tensor).collect();
        unsafe_torch_err!(at_run_backward(
            tensors.as_ptr(),
            tensors.len() as c_int,
            inputs.as_ptr(),
            inputs.len() as c_int,
            outputs.as_mut_ptr(),
            keep_graph as c_int,
            create_graph as c_int,
        ));
        Ok(outputs.into_iter().map(|c_tensor| Tensor { c_tensor }).collect())
    }

    pub fn run_backward<T1, T2>(
        tensors: &[T1],
        inputs: &[T2],
        keep_graph: bool,
        create_graph: bool,
    ) -> Vec<Tensor>
    where
        T1: Borrow<Tensor>,
        T2: Borrow<Tensor>,
    {
        Tensor::f_run_backward(tensors, inputs, keep_graph, create_graph).unwrap()
    }
}

/// Options for [grad]. By default the graph is retained when constructing a
/// higher-order gradient graph.
#[derive(Debug, Clone, Copy, Default)]
pub struct GradOptions {
    pub retain_graph: Option<bool>,
    pub create_graph: bool,
    pub allow_unused: bool,
    /// Return differentiable zeros for disconnected inputs. This requires
    /// `allow_unused` to be true.
    pub materialize_grads: bool,
}

/// Computes vector-Jacobian products without accumulating into `.grad()`.
///
/// Provide one upstream gradient per output, with `None` for an implicit
/// scalar gradient. An empty slice requests implicit gradients for all outputs.
/// The returned entries follow the input order. Disconnected inputs return
/// `None` when allowed and not materialized.
pub fn grad(
    outputs: &[&Tensor],
    inputs: &[&Tensor],
    grad_outputs: &[Option<&Tensor>],
    options: GradOptions,
) -> crate::Result<Vec<Option<Tensor>>> {
    if outputs.is_empty() || inputs.is_empty() {
        return Err(TchError::Torch("grad requires at least one output and one input".into()));
    }
    if !grad_outputs.is_empty() && grad_outputs.len() != outputs.len() {
        return Err(TchError::Shape("provide one upstream gradient per output".into()));
    }
    if options.materialize_grads && !options.allow_unused {
        return Err(TchError::Torch("materialize_grads requires allow_unused".into()));
    }
    let output_ptrs: Vec<_> = outputs.iter().map(|tensor| tensor.c_tensor).collect();
    let input_ptrs: Vec<_> = inputs.iter().map(|tensor| tensor.c_tensor).collect();
    let upstream: Vec<_> = grad_outputs
        .iter()
        .map(|grad| grad.map_or(std::ptr::null_mut(), |tensor| tensor.c_tensor))
        .collect();
    let mut results = vec![std::ptr::null_mut(); inputs.len()];
    unsafe_torch_err!(torch_sys::at_autograd_grad(
        output_ptrs.as_ptr(),
        output_ptrs.len(),
        input_ptrs.as_ptr(),
        input_ptrs.len(),
        upstream.as_ptr(),
        !upstream.is_empty(),
        results.as_mut_ptr(),
        options.retain_graph.map_or(-1, i32::from),
        options.create_graph,
        options.allow_unused,
    ));
    let gradients: Vec<_> = results
        .into_iter()
        .map(|ptr| (!ptr.is_null()).then(|| unsafe { Tensor::from_ptr(ptr) }))
        .collect();
    gradients
        .into_iter()
        .zip(inputs)
        .map(|(gradient, input)| {
            if gradient.is_none() && options.materialize_grads {
                Ok(Some(input.f_zeros_like()?.f_set_requires_grad(true)?))
            } else {
                Ok(gradient)
            }
        })
        .collect()
}
