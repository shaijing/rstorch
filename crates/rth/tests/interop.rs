use rth::interop::{dlpack::*, operators};
use rth::{IValue, Kind, Result, RthError, Tensor};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn dlpack_round_trip_retains_strided_storage() -> Result<()> {
    let tensor = Tensor::from_slice(&[1.0f32, 2., 3., 4., 5., 6.]).reshape([2, 3]).transpose(0, 1);
    let raw = tensor.to_dlpack()?.into_raw();
    let imported = unsafe { DlpackTensor::from_raw(raw)? }.into_tensor()?;
    assert_eq!(tensor.data_ptr(), imported.data_ptr());
    assert_eq!(tensor.stride(), imported.stride());
    drop(tensor);
    assert_eq!(imported.double_value(&[2, 1]), 6.);

    let second = imported.to_dlpack_versioned()?.into_tensor()?;
    assert_eq!(imported.data_ptr(), second.data_ptr());
    assert!(imported.equal(&second));
    assert!(unsafe { DlpackTensor::from_raw(std::ptr::null_mut()) }.is_err());
    Ok(())
}

struct Producer {
    data: [f32; 2],
    shape: [i64; 1],
    strides: [i64; 1],
    drops: Arc<AtomicUsize>,
}

fn producer(drops: &Arc<AtomicUsize>) -> (DLTensor, *mut std::ffi::c_void) {
    let mut owner =
        Box::new(Producer { data: [2., 5.], shape: [2], strides: [1], drops: drops.clone() });
    let raw = DLTensor {
        data: owner.data.as_mut_ptr().cast(),
        device: DLDevice { device_type: 1, device_id: 0 }, // kDLCPU
        ndim: 1,
        dtype: DLDataType { code: 2, bits: 32, lanes: 1 }, // kDLFloat
        shape: owner.shape.as_mut_ptr(),
        strides: owner.strides.as_mut_ptr(),
        byte_offset: 0,
    };
    (raw, Box::into_raw(owner).cast())
}

unsafe extern "C" fn release(raw: *mut DLManagedTensor) {
    let raw = unsafe { Box::from_raw(raw) };
    let producer = unsafe { Box::from_raw(raw.manager_ctx.cast::<Producer>()) };
    producer.drops.fetch_add(1, Ordering::Relaxed);
}

unsafe extern "C" fn release_versioned(raw: *mut DLManagedTensorVersioned) {
    let raw = unsafe { Box::from_raw(raw) };
    let producer = unsafe { Box::from_raw(raw.manager_ctx.cast::<Producer>()) };
    producer.drops.fetch_add(1, Ordering::Relaxed);
}

#[test]
fn foreign_deleter_is_called_once_after_last_alias_or_failed_import() -> Result<()> {
    let count = Arc::new(AtomicUsize::new(0));
    let legacy = || -> Result<DlpackTensor> {
        let (dl_tensor, manager_ctx) = producer(&count);
        let raw = Box::new(DLManagedTensor { dl_tensor, manager_ctx, deleter: Some(release) });
        unsafe { DlpackTensor::from_raw(Box::into_raw(raw)) }
    };
    drop(legacy()?);
    assert_eq!(count.load(Ordering::Relaxed), 1);
    let tensor = legacy()?.into_tensor()?;
    let alias = tensor.shallow_clone();
    drop(tensor);
    assert_eq!(count.load(Ordering::Relaxed), 1);
    assert_eq!(alias.double_value(&[1]), 5.);
    drop(alias);
    assert_eq!(count.load(Ordering::Relaxed), 2);

    let (dl_tensor, manager_ctx) = producer(&count);
    let readonly = Box::new(DLManagedTensorVersioned {
        version: DLPackVersion { major: 1, minor: 0 },
        flags: 1,
        manager_ctx,
        deleter: Some(release_versioned),
        dl_tensor,
    });
    assert!(
        unsafe { VersionedDlpackTensor::from_raw(Box::into_raw(readonly))? }.into_tensor().is_err()
    );
    assert_eq!(count.load(Ordering::Relaxed), 3);
    Ok(())
}

#[test]
fn boxed_rust_operator_uses_schema_defaults_and_supports_backward() -> Result<()> {
    let schema = "rth_interop_test::scale(Tensor x, float factor=2.0) -> (Tensor, int)";
    let handle = unsafe {
        operators::register(schema, |args| match args {
            [IValue::Tensor(x), IValue::Double(factor)] => {
                Ok(vec![IValue::Tensor(x.f_mul_scalar(*factor)?), IValue::Int(x.numel() as i64)])
            }
            _ => Err(RthError::Torch("unexpected arguments".into())),
        })
    }?;
    assert!(unsafe { operators::register(schema, |_| Ok(vec![])) }.is_err());
    let input = Tensor::from_slice(&[2f32, 3.]).set_requires_grad(true);
    let values =
        operators::call("rth_interop_test::scale", "", &[IValue::Tensor(input.shallow_clone())])?;
    let [IValue::Tensor(scaled), IValue::Int(count)] = values.as_slice() else {
        panic!("unexpected operator output");
    };
    assert_eq!(*count, 2);
    assert!(scaled.equal(&Tensor::from_slice(&[4f32, 6.])));
    scaled.f_sum(Kind::Float)?.f_backward()?;
    assert!(input.grad().equal(&Tensor::from_slice(&[2f32, 2.])));
    assert!(operators::call("rth_interop_test::scale", "", &[IValue::Int(2)]).is_err());
    drop(handle);
    assert!(operators::call("rth_interop_test::scale", "", &[IValue::Tensor(input)]).is_err());
    Ok(())
}

#[test]
fn operator_errors_and_panics_cross_the_boundary_as_errors() -> Result<()> {
    let _error = unsafe {
        operators::register("rth_interop_test::error() -> int", |_| {
            Err(RthError::Torch("callback error".into()))
        })
    }?;
    let _panic = unsafe {
        operators::register("rth_interop_test::panic() -> int", |_| panic!("callback panic"))
    }?;
    let _wrong = unsafe {
        operators::register("rth_interop_test::wrong() -> int", |_| Ok(vec![IValue::Bool(false)]))
    }?;
    assert!(
        operators::call("rth_interop_test::error", "", &[])
            .unwrap_err()
            .to_string()
            .contains("callback error")
    );
    assert!(
        operators::call("rth_interop_test::panic", "", &[])
            .unwrap_err()
            .to_string()
            .contains("callback panic")
    );
    assert!(
        operators::call("rth_interop_test::wrong", "", &[])
            .unwrap_err()
            .to_string()
            .contains("incompatible")
    );
    Ok(())
}

#[cfg(feature = "cuda-tests")]
#[test]
fn dlpack_retains_cuda_storage() -> Result<()> {
    use rth::{Cuda, Device};
    let data = Tensor::from_slice(&[1f32, 3.]).to_device(Device::Cuda(0));
    Cuda::synchronize(0);
    let alias = data.to_dlpack_versioned()?.into_tensor()?;
    assert_eq!(alias.device(), Device::Cuda(0));
    assert_eq!(alias.data_ptr(), data.data_ptr());
    drop(data);
    assert!(alias.to_device(Device::Cpu).equal(&Tensor::from_slice(&[1f32, 3.])));
    Ok(())
}
