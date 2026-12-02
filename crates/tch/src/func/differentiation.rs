use super::{error, Layer};
use crate::autograd::{grad, inference_mode, is_inference_mode_enabled, with_grad, GradOptions};
use crate::{Result, Tensor};
use torch_sys::func as ffi;

struct DualLevel(i64);

impl Drop for DualLevel {
    fn drop(&mut self) {
        unsafe { ffi::at_func_exit_dual() };
    }
}

struct ForwardGrad(*mut libc::c_void);

impl Drop for ForwardGrad {
    fn drop(&mut self) {
        unsafe { ffi::at_func_restore_forward_grad(self.0) };
    }
}

/// Evaluates a function and its Jacobian-vector product in one forward pass.
/// Disconnected outputs have zero tangents. LibTorch permits one active
/// forward AD level process-wide; nested calls on the same thread share it.
pub fn jvp(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    primals: &[Tensor],
    tangents: &[Tensor],
) -> Result<(Vec<Tensor>, Vec<Tensor>)> {
    if primals.is_empty() || primals.len() != tangents.len() {
        return Err(error("jvp requires one tangent per input and at least one input"));
    }
    with_inference_disabled(|| {
        let layer = Layer(unsafe_torch_err!(ffi::at_func_push_jvp()));
        let _mode = ForwardGrad(unsafe_torch_err!(ffi::at_func_enable_forward_grad()));
        let dual = DualLevel(unsafe_torch_err!(ffi::at_func_enter_dual()));
        let args = primals
            .iter()
            .zip(tangents)
            .map(|(primal, tangent)| Tensor::f_internal_make_dual(primal, tangent, dual.0))
            .collect::<Result<Vec<_>>>()?;
        let outputs = f(&args)?;
        check_outputs(&outputs)?;
        outputs
            .iter()
            .map(|output| {
                let (primal, tangent) = Tensor::f_internal_unpack_dual(output, dual.0)?;
                let tangent = if tangent.defined() { tangent } else { primal.f_zeros_like()? };
                Ok((unwrap_grad(&primal, layer.0)?, unwrap_grad(&tangent, layer.0)?))
            })
            .collect()
    })
}

/// A reusable pullback returned by [vjp]. Each evaluation retains the graph.
pub struct Vjp {
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
}

impl Vjp {
    pub fn apply(&self, cotangents: &[Tensor]) -> Result<Vec<Tensor>> {
        self.apply_with_graph(cotangents, true)
    }

    pub fn apply_with_graph(
        &self,
        cotangents: &[Tensor],
        create_graph: bool,
    ) -> Result<Vec<Tensor>> {
        if cotangents.len() != self.outputs.len() {
            return Err(error("vjp requires one cotangent per output"));
        }
        for (output, tangent) in self.outputs.iter().zip(cotangents) {
            if output.size() != tangent.size() {
                return Err(error("vjp cotangent shape differs from its output"));
            }
        }
        with_inference_disabled(|| {
            let (outputs, upstream): (Vec<_>, Vec<_>) = self
                .outputs
                .iter()
                .zip(cotangents)
                .filter(|(output, _)| output.requires_grad())
                .map(|(output, tangent)| (output, Some(tangent)))
                .unzip();
            let gradients = if outputs.is_empty() {
                (0..self.inputs.len()).map(|_| None).collect()
            } else {
                let inputs: Vec<_> = self.inputs.iter().collect();
                grad(
                    &outputs,
                    &inputs,
                    &upstream,
                    GradOptions {
                        retain_graph: Some(true),
                        create_graph,
                        allow_unused: true,
                        ..Default::default()
                    },
                )?
            };
            gradients
                .into_iter()
                .zip(&self.inputs)
                .map(|(g, input)| match g {
                    Some(g) => Ok(g),
                    None => input.f_zeros_like(),
                })
                .collect()
        })
    }
}

/// Evaluates the function once and returns its outputs and a reusable VJP.
/// The derivative is taken independently with respect to each argument slot.
pub fn vjp(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    primals: &[Tensor],
) -> Result<(Vec<Tensor>, Vjp)> {
    if primals.is_empty() {
        return Err(error("vjp requires at least one input"));
    }
    with_inference_disabled(|| {
        let layer = Layer(unsafe_torch_err!(ffi::at_func_push_grad()));
        with_grad(|| {
            let inputs = primals
                .iter()
                .map(|input| {
                    let ptr = unsafe_torch_err!(ffi::at_func_grad_input(input.c_tensor, layer.0));
                    Ok(unsafe { Tensor::from_ptr(ptr) })
                })
                .collect::<Result<Vec<_>>>()?;
            let outputs = f(&inputs)?;
            check_outputs(&outputs)?;
            for output in &outputs {
                if !output.f_is_floating_point()? && !output.f_is_complex()? {
                    return Err(error("vjp outputs must have floating-point or complex dtype"));
                }
            }
            let values = outputs.iter().map(|t| unwrap_grad(t, layer.0)).collect::<Result<_>>()?;
            Ok((values, Vjp { inputs, outputs }))
        })
    })
}

/// Reverse-mode Jacobian. Blocks are indexed as `[output][input]`, and
/// each block has shape `output.shape + input.shape`.
pub fn jacrev(
    f: impl FnOnce(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
) -> Result<Vec<Vec<Tensor>>> {
    reject_complex(inputs)?;
    let (outputs, pullback) = vjp(f, inputs)?;
    reject_complex(&outputs)?;
    outputs
        .iter()
        .enumerate()
        .map(|(out_index, output)| {
            let mut rows: Vec<Vec<Tensor>> = inputs.iter().map(|_| Vec::new()).collect();
            for index in 0..output.numel() {
                let cotangents = outputs
                    .iter()
                    .enumerate()
                    .map(|(i, t)| if i == out_index { basis(t, index) } else { t.f_zeros_like() })
                    .collect::<Result<Vec<_>>>()?;
                for (rows, row) in rows.iter_mut().zip(pullback.apply(&cotangents)?) {
                    rows.push(row);
                }
            }
            rows.into_iter()
                .zip(inputs)
                .map(|(rows, input)| {
                    let shape = block_shape(output, input);
                    if rows.is_empty() {
                        Tensor::f_zeros(shape, (input.kind(), input.device()))
                    } else {
                        Tensor::f_stack(&rows, 0)?.f_reshape(shape)
                    }
                })
                .collect()
        })
        .collect()
}

/// Alias for the reverse-mode Jacobian.
pub use jacrev as jacobian;

/// Forward-mode Jacobian with the same block layout as [jacrev]. The function
/// is evaluated to determine output shapes, then once per input basis direction.
/// It should be deterministic across evaluations.
pub fn jacfwd(
    f: impl Fn(&[Tensor]) -> Result<Vec<Tensor>>,
    inputs: &[Tensor],
) -> Result<Vec<Vec<Tensor>>> {
    if inputs.is_empty() {
        return Err(error("jacfwd requires at least one input"));
    }
    reject_complex(inputs)?;
    let zeros = inputs.iter().map(Tensor::f_zeros_like).collect::<Result<Vec<_>>>()?;
    let (outputs, _) = jvp(&f, inputs, &zeros)?;
    reject_complex(&outputs)?;
    let mut blocks: Vec<Vec<Tensor>> = outputs.iter().map(|_| Vec::new()).collect();
    for (in_index, input) in inputs.iter().enumerate() {
        let mut columns: Vec<Vec<Tensor>> = outputs.iter().map(|_| Vec::new()).collect();
        for index in 0..input.numel() {
            let mut tangents: Vec<_> = zeros.iter().map(Tensor::shallow_clone).collect();
            tangents[in_index] = basis(input, index)?;
            let (_, derivatives) = jvp(&f, inputs, &tangents)?;
            if derivatives.len() != outputs.len()
                || derivatives.iter().zip(&outputs).any(|(a, b)| a.size() != b.size())
            {
                return Err(error("jacfwd output structure changed between evaluations"));
            }
            for (columns, column) in columns.iter_mut().zip(derivatives) {
                columns.push(column);
            }
        }
        for ((blocks, columns), output) in blocks.iter_mut().zip(columns).zip(&outputs) {
            let shape = block_shape(output, input);
            blocks.push(if columns.is_empty() {
                Tensor::f_zeros(shape, (output.kind(), output.device()))?
            } else {
                Tensor::f_stack(&columns, -1)?.f_reshape(shape)?
            });
        }
    }
    Ok(blocks)
}

/// Hessian of a scalar function, computed by composing reverse-mode Jacobians.
/// Block `[i][j]` has shape `inputs[i].shape + inputs[j].shape`.
pub fn hessian(
    f: impl FnOnce(&[Tensor]) -> Result<Tensor>,
    inputs: &[Tensor],
) -> Result<Vec<Vec<Tensor>>> {
    jacrev(
        |args| {
            let mut rows = jacrev(
                |args| {
                    let output = f(args)?;
                    if output.dim() != 0 {
                        return Err(error("hessian requires a scalar output"));
                    }
                    Ok(vec![output])
                },
                args,
            )?;
            Ok(rows.remove(0))
        },
        inputs,
    )
}

fn basis(t: &Tensor, index: usize) -> Result<Tensor> {
    let flat = Tensor::f_zeros([t.numel() as i64], (t.kind(), t.device()))?;
    let _ = flat.f_narrow(0, index as i64, 1)?.f_fill_(1.0)?;
    flat.f_reshape(t.size())
}

fn block_shape(output: &Tensor, input: &Tensor) -> Vec<i64> {
    let mut shape = output.size();
    shape.extend(input.size());
    shape
}

fn check_outputs(outputs: &[Tensor]) -> Result<()> {
    if outputs.is_empty() || outputs.iter().any(|t| !t.defined()) {
        Err(error("differentiation requires at least one output and all outputs must be defined"))
    } else {
        Ok(())
    }
}

fn reject_complex(tensors: &[Tensor]) -> Result<()> {
    for tensor in tensors {
        if tensor.f_is_complex()? {
            return Err(error("jacobian and hessian require real tensors"));
        }
    }
    Ok(())
}

fn unwrap_grad(tensor: &Tensor, level: i64) -> Result<Tensor> {
    let ptr = unsafe_torch_err!(ffi::at_func_unwrap_grad(tensor.c_tensor, level));
    Ok(unsafe { Tensor::from_ptr(ptr) })
}

fn with_inference_disabled<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    if is_inference_mode_enabled() {
        inference_mode(false, f)?
    } else {
        f()
    }
}
