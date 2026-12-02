use crate::{Result, TchError, Tensor};
use libc::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use torch_sys::CTensor;

pub(super) fn run_callback<T>(error: *mut c_void, f: impl FnOnce() -> Result<T>) -> Option<T> {
    let message = match catch_unwind(AssertUnwindSafe(|| f().map_err(|error| error.to_string()))) {
        Ok(Ok(value)) => return Some(value),
        Ok(Err(message)) => message,
        Err(payload) => {
            let reason = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str));
            let message =
                format!("Rust autograd callback panicked: {}", reason.unwrap_or("unknown panic"));
            // A user-defined panic payload may itself panic when dropped.
            if let Err(secondary) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                std::mem::forget(secondary);
            }
            message
        }
    };
    unsafe { torch_sys::at_autograd_callback_error(error, message.as_ptr(), message.len()) };
    None
}

pub(super) unsafe extern "C" fn release<T>(context: *mut c_void) {
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(context.cast::<T>()));
    })) {
        std::mem::forget(payload);
    }
}

pub(super) fn clone_tensor(pointer: *mut CTensor) -> Result<Tensor> {
    let cloned = unsafe_torch_err!(torch_sys::at_shallow_clone(pointer));
    Ok(unsafe { Tensor::from_ptr(cloned) })
}

pub(super) fn take_tensor(tensor: Tensor) -> *mut CTensor {
    std::mem::ManuallyDrop::new(tensor).c_tensor
}

pub(super) unsafe extern "C" fn receive_tensor(output: *mut c_void, value: *mut CTensor) -> bool {
    let values = unsafe { &mut *output.cast::<Vec<Tensor>>() };
    if values.try_reserve(1).is_err() {
        return false;
    }
    values.push(unsafe { Tensor::from_ptr(value) });
    true
}

pub(super) fn error(message: impl Into<String>) -> TchError {
    TchError::Torch(message.into())
}
