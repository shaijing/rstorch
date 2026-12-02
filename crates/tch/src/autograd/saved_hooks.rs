use super::callback::{clone_tensor, error, release, run_callback, take_tensor};
use crate::{Result, Tensor};
use libc::c_void;
use std::ptr;
use std::sync::Mutex;
use torch_sys::CTensor;

struct Guard(*mut c_void);

impl Drop for Guard {
    fn drop(&mut self) {
        unsafe { torch_sys::at_saved_tensor_hooks_unguard(self.0) }
    }
}

struct Hooks<P, U>(P, U);

/// Replaces tensors saved for backward within the closure with a typed packed
/// value. Hooks apply to native operators and custom functions. Unpack may run
/// on an autograd worker thread, repeatedly, and after the closure returns.
/// Nested scopes use the innermost hook pair.
///
/// The unpacked tensor must have the same contents, size, dtype and device as
/// the original. Pack must not mutate or retain the original autograd tensor;
/// use a detached tensor if sharing its storage. This API requires the native
/// LibTorch engine, including when the crate was built with Python support.
pub fn saved_tensors_hooks<T, Packed, Pack, Unpack>(
    pack: Pack,
    unpack: Unpack,
    f: impl FnOnce() -> Result<T>,
) -> Result<T>
where
    Packed: Send + 'static,
    Pack: Fn(&Tensor) -> Result<Packed> + Send + Sync + 'static,
    Unpack: Fn(&Packed) -> Result<Tensor> + Send + Sync + 'static,
{
    let hooks = Box::new(Hooks(pack, unpack));
    let _guard = Guard(unsafe_torch_err!(torch_sys::at_saved_tensor_hooks_guard(
        Box::into_raw(hooks).cast(),
        pack_tensor::<Packed, Pack, Unpack>,
        unpack_tensor::<Packed, Pack, Unpack>,
        release::<Hooks<Pack, Unpack>>,
        release::<Mutex<Packed>>,
    )));
    f()
}

unsafe extern "C" fn pack_tensor<Packed, Pack, Unpack>(
    hooks: *mut c_void,
    value: *mut CTensor,
    error: *mut c_void,
) -> *mut c_void
where
    Pack: Fn(&Tensor) -> Result<Packed>,
{
    run_callback(error, || {
        let hooks = unsafe { &*hooks.cast::<Hooks<Pack, Unpack>>() };
        let value = clone_tensor(value)?;
        let packed = (hooks.0)(&value)?;
        Ok(Box::into_raw(Box::new(Mutex::new(packed))).cast())
    })
    .unwrap_or(ptr::null_mut())
}

unsafe extern "C" fn unpack_tensor<Packed, Pack, Unpack>(
    hooks: *mut c_void,
    packed: *const c_void,
    callback_error: *mut c_void,
) -> *mut CTensor
where
    Unpack: Fn(&Packed) -> Result<Tensor>,
{
    run_callback(callback_error, || {
        let hooks = unsafe { &*hooks.cast::<Hooks<Pack, Unpack>>() };
        let packed = unsafe { &*packed.cast::<Mutex<Packed>>() };
        let packed = packed.lock().map_err(|_| error("saved tensor payload lock poisoned"))?;
        Ok(take_tensor((hooks.1)(&packed)?))
    })
    .unwrap_or(ptr::null_mut())
}
