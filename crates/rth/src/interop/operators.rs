//! Boxed custom operators composed from rth tensor operations.

use crate::autograd::callback::{release, run_callback};
use crate::{jit::OwnedIValue, IValue, Result, RthError};
use libc::c_void;
use rth_sys::{interop as ffi, CIValue};
use std::{
    ffi::CString,
    ptr::{self, NonNull},
};

/// Keeps an operator registered until the handle is dropped.
pub struct OperatorRegistration(NonNull<c_void>);

impl Drop for OperatorRegistration {
    fn drop(&mut self) {
        unsafe { ffi::at_unregister_rust_operator(self.0.as_ptr()) }
    }
}

/// Registers a qualified schema and a CompositeImplicitAutograd kernel.
/// Tensor operations inside the callback use ordinary ATen dispatch and can
/// record gradients. Use a schema such as `example::scale(Tensor x, float k = 2.) -> Tensor`.
///
/// # Safety
/// The Rust kernel must honor its schema, including aliasing and mutation
/// annotations. Drop the registration only after all callers, including
/// external LibTorch users, have stopped using the operator. Serialize
/// registration and deregistration of the same qualified operator.
pub unsafe fn register<F>(schema: &str, kernel: F) -> Result<OperatorRegistration>
where
    F: Fn(&[IValue]) -> Result<Vec<IValue>> + Send + Sync + 'static,
{
    let schema = CString::new(schema)?;
    let context = Box::into_raw(Box::new(kernel)).cast();
    let handle = unsafe_torch_err!(ffi::at_register_rust_operator(
        schema.as_ptr(),
        context,
        invoke::<F>,
        release::<F>,
    ));
    NonNull::new(handle)
        .map(OperatorRegistration)
        .ok_or_else(|| RthError::Torch("Rust operator registration failed".into()))
}

/// Dispatches a registered operator by qualified name with positional arguments.
/// The dispatcher fills in schema defaults. Use an empty overload string for the default overload.
pub fn call(name: &str, overload: &str, args: &[IValue]) -> Result<Vec<IValue>> {
    let name = CString::new(name)?;
    let overload = CString::new(overload)?;
    let args = args.iter().map(|arg| arg.to_c().map(OwnedIValue)).collect::<Result<Vec<_>>>()?;
    let pointers: Vec<_> = args.iter().map(|arg| arg.0).collect();
    let mut output: Vec<OwnedIValue> = Vec::new();
    unsafe_torch_err!(ffi::at_call_operator(
        name.as_ptr(),
        overload.as_ptr(),
        pointers.as_ptr(),
        pointers.len(),
        ptr::from_mut(&mut output).cast(),
        receive,
    ));
    output.into_iter().map(OwnedIValue::into_value).collect()
}

unsafe extern "C" fn receive(output: *mut c_void, value: *mut CIValue) -> bool {
    let output = unsafe { &mut *output.cast::<Vec<OwnedIValue>>() };
    if output.try_reserve(1).is_err() {
        return false;
    }
    output.push(OwnedIValue(value));
    true
}

unsafe extern "C" fn invoke<F>(
    context: *mut c_void,
    args: *const *mut CIValue,
    count: usize,
    output: *mut c_void,
    error: *mut c_void,
) -> bool
where
    F: Fn(&[IValue]) -> Result<Vec<IValue>>,
{
    run_callback(error, || {
        let kernel = unsafe { &*context.cast::<F>() };
        let args =
            if count == 0 { &[] } else { unsafe { std::slice::from_raw_parts(args, count) } };
        let values = args
            .iter()
            .map(|&value| {
                let raw = unsafe_torch_err!(rth_sys::ati_clone(value));
                OwnedIValue(raw).into_value()
            })
            .collect::<Result<Vec<_>>>()?;
        for result in kernel(&values)? {
            let raw = result.to_c()?;
            if !unsafe { ffi::at_operator_append_value(output, raw, error) } {
                return Err(RthError::Torch("could not append Rust operator output".into()));
            }
        }
        Ok(())
    })
    .is_some()
}
