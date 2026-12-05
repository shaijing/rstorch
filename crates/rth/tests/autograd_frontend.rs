use rth::autograd::{
    AutogradFunction, BackwardContext, ForwardContext, GradOptions, apply, detect_anomaly, grad,
    inference_mode, is_inference_mode_enabled, saved_tensors_hooks,
};
use rth::{Result, RthError, Tensor};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn grad_accepts_upstream_and_preserves_higher_order_graph() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f64, 3.0]).set_requires_grad(true);
    let unused = Tensor::from(1.0f64).set_requires_grad(true);
    let square = &x * &x;
    assert!(grad(&[&square], &[&x], &[], GradOptions::default()).is_err());
    let result = grad(
        &[&square],
        &[&x, &unused],
        &[Some(&Tensor::from_slice(&[3.0f64, 5.0]))],
        GradOptions { create_graph: true, allow_unused: true, ..Default::default() },
    )?;
    let first = result[0].as_ref().unwrap();
    assert!(first.equal(&Tensor::from_slice(&[12.0f64, 30.0])));
    assert!(result[1].is_none());
    let second = grad(&[&first.sum(rth::Kind::Double)], &[&x], &[], GradOptions::default())?;
    assert!(second[0].as_ref().unwrap().equal(&Tensor::from_slice(&[6.0f64, 10.0])));
    assert!(!x.grad().defined());

    let loss = &unused * 2.0;
    let values = grad(
        &[&loss],
        &[&x],
        &[],
        GradOptions { allow_unused: true, materialize_grads: true, ..Default::default() },
    )?;
    let zero = values[0].as_ref().unwrap();
    assert!(zero.requires_grad() && zero.equal(&x.zeros_like()));
    Ok(())
}

#[test]
fn inference_mode_is_nested_and_restored_after_unwind() -> Result<()> {
    assert!(!is_inference_mode_enabled());
    let tensor = inference_mode(true, || -> Result<_> {
        assert!(is_inference_mode_enabled());
        let inner = inference_mode(false, || Tensor::from(3.0f32).set_requires_grad(true))?;
        assert!(!inner.is_inference() && inner.requires_grad());
        Ok(Tensor::from(1.0f32))
    })??;
    assert!(tensor.is_inference());
    assert!(!is_inference_mode_enabled());
    assert!(std::panic::catch_unwind(|| inference_mode(true, || panic!("test unwind"))).is_err());
    assert!(!is_inference_mode_enabled());
    Ok(())
}

struct Product;

impl AutogradFunction for Product {
    type State = f64;

    fn forward(&self, ctx: &mut ForwardContext, inputs: &[Tensor]) -> Result<(Vec<Tensor>, f64)> {
        ctx.save_for_backward(&[&inputs[0], &inputs[1]])?;
        Ok((vec![&inputs[0] * &inputs[1] * 2.0, &inputs[0] * 3.0], 2.0))
    }

    fn backward(
        &self,
        ctx: &BackwardContext<'_>,
        factor: &f64,
        grads: &[Tensor],
    ) -> Result<Vec<Option<Tensor>>> {
        let saved = ctx.saved_tensors()?;
        assert!(ctx.needs_input_grad(0)? && ctx.needs_input_grad(1)?);
        Ok(vec![
            Some(&grads[0] * &saved[1] * *factor + &grads[1] * 3.0),
            Some(&grads[0] * &saved[0] * *factor),
        ])
    }
}

#[test]
fn custom_function_uses_native_graph_for_multiple_inputs_and_outputs() -> Result<()> {
    let x = Tensor::from(3.0f64).set_requires_grad(true);
    let y = Tensor::from(5.0f64).set_requires_grad(true);
    let output = apply(Product, &[&x, &y])?;
    assert_eq!(output[0].double_value(&[]), 30.0);
    assert_eq!(output[1].double_value(&[]), 9.0);
    let grads = grad(
        &[&(&output[0] + &output[1])],
        &[&x, &y],
        &[],
        GradOptions { create_graph: true, ..Default::default() },
    )?;
    assert_eq!(grads[0].as_ref().unwrap().double_value(&[]), 13.0);
    assert_eq!(grads[1].as_ref().unwrap().double_value(&[]), 6.0);
    let mixed = grad(&[grads[0].as_ref().unwrap()], &[&y], &[], GradOptions::default())?;
    assert_eq!(mixed[0].as_ref().unwrap().double_value(&[]), 2.0);
    Ok(())
}

#[test]
fn saved_tensor_hooks_pack_nested_scopes_and_unpack_after_exit() -> Result<()> {
    let outer = Arc::new(AtomicUsize::new(0));
    let inner = Arc::new(AtomicUsize::new(0));
    let unpacked = Arc::new(AtomicUsize::new(0));
    let x = Tensor::from(3.0f64).set_requires_grad(true);
    let y = Tensor::from(4.0f64).set_requires_grad(true);
    let output = saved_tensors_hooks(
        {
            let outer = outer.clone();
            move |t: &Tensor| {
                outer.fetch_add(1, Ordering::Relaxed);
                t.f_detach()
            }
        },
        Tensor::f_detach,
        || {
            let a = x.f_mul(&x)?;
            let b = saved_tensors_hooks(
                {
                    let inner = inner.clone();
                    move |t: &Tensor| {
                        inner.fetch_add(1, Ordering::Relaxed);
                        t.f_double_value(&[])
                    }
                },
                {
                    let unpacked = unpacked.clone();
                    move |value: &f64| {
                        unpacked.fetch_add(1, Ordering::Relaxed);
                        Ok(Tensor::from(*value))
                    }
                },
                || Ok(apply(Product, &[&x, &y])?.remove(0)),
            )?;
            Ok(a + b + &y * &y)
        },
    )?;
    assert_eq!(outer.load(Ordering::Relaxed), 4);
    assert_eq!(inner.load(Ordering::Relaxed), 2);
    assert_eq!(unpacked.load(Ordering::Relaxed), 0);
    output.f_backward()?;
    assert_eq!(unpacked.load(Ordering::Relaxed), 2);
    assert_eq!(x.grad().double_value(&[]), 14.0);
    assert_eq!(y.grad().double_value(&[]), 14.0);
    Ok(())
}

#[test]
fn callback_errors_and_anomaly_checks_reach_rust() -> Result<()> {
    let x = Tensor::from(1.0f64).set_requires_grad(true);
    let failed = saved_tensors_hooks(
        |_| -> Result<()> { Err(RthError::Torch("pack failed intentionally".into())) },
        |_| Ok(Tensor::from(0.0f64)),
        || x.f_mul(&x),
    );
    assert!(failed.unwrap_err().to_string().contains("pack failed intentionally"));
    let panicked = saved_tensors_hooks(
        |_| -> Result<()> { panic!("pack panicked intentionally") },
        |_| Ok(Tensor::from(0.0f64)),
        || x.f_mul(&x),
    );
    assert!(panicked.unwrap_err().to_string().contains("pack panicked intentionally"));
    let failure = detect_anomaly(true, || {
        let x = Tensor::from(-1.0f64).set_requires_grad(true);
        x.f_sqrt()?.f_backward()
    })?;
    assert!(failure.unwrap_err().to_string().contains("nan"));
    let y = Tensor::from(2.0f64).set_requires_grad(true);
    (&y * &y).f_backward()?;
    assert_eq!(y.grad().double_value(&[]), 4.0);
    Ok(())
}
