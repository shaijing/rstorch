use rth::func::{
    FunctionalCallOptions, Functionalize, NamedTensors, Randomness, functional_call, functionalize,
    hessian, jacfwd, jacrev, jvp, vjp, vmap,
};
use rth::{Kind, Result, Tensor};

fn square(x: &[Tensor]) -> Result<Vec<Tensor>> {
    Ok(vec![x[0].f_square()?])
}

#[test]
fn forward_mode_and_nested_jvp() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f64, 3.0]);
    let tangent = Tensor::from_slice(&[5.0f64, 7.0]);
    let (value, derivative) = jvp(
        |args| Ok(vec![args[0].f_square()?, Tensor::from(9.0f64)]),
        &[x.shallow_clone()],
        &[tangent.shallow_clone()],
    )?;
    assert!(value[0].equal(&Tensor::from_slice(&[4.0f64, 9.0])));
    assert!(derivative[0].equal(&Tensor::from_slice(&[20.0f64, 42.0])));
    assert_eq!(derivative[1].double_value(&[]), 0.0);

    let (_, second) = jvp(
        |args| Ok(jvp(square, args, &[tangent.shallow_clone()])?.1),
        &[x.shallow_clone()],
        std::slice::from_ref(&tangent),
    )?;
    assert!(second[0].equal(&Tensor::from_slice(&[50.0f64, 98.0])));

    let forward = jacfwd(square, &[x])?;
    assert!(forward[0][0].equal(&Tensor::from_slice(&[4.0f64, 0.0, 0.0, 6.0]).reshape([2, 2])));
    Ok(())
}

#[test]
fn reverse_mode_pullback_and_hessian() -> Result<()> {
    let x = Tensor::from_slice(&[2.0f64, 3.0]);
    let unused = Tensor::from(4.0f64);
    let (value, pullback) = vjp(square, &[x.shallow_clone(), unused])?;
    assert!(value[0].equal(&Tensor::from_slice(&[4.0f64, 9.0])));
    let gradients = pullback.apply(&[Tensor::from_slice(&[5.0f64, 7.0])])?;
    assert!(gradients[0].equal(&Tensor::from_slice(&[20.0f64, 42.0])));
    assert_eq!(gradients[1].double_value(&[]), 0.0);
    assert!(pullback.apply(&[Tensor::from(0.0f64)]).is_err());
    let gradients = pullback.apply(&[Tensor::from_slice(&[1.0f64, 1.0])])?;
    assert!(gradients[0].equal(&Tensor::from_slice(&[4.0f64, 6.0])));
    assert!(!x.grad().defined() && !x.requires_grad());

    let h = hessian(|a| a[0].f_pow_tensor_scalar(3.0)?.f_sum(Kind::Double), &[x])?;
    assert!(h[0][0].equal(&Tensor::from_slice(&[12.0f64, 0.0, 0.0, 18.0]).reshape([2, 2])));
    Ok(())
}

#[test]
fn vmap_batches_operators_and_composes_with_jacrev() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0]).reshape([2, 2]);
    let mut calls = 0;
    let out = vmap(
        |args| {
            calls += 1;
            Ok(vec![args[0].f_sum(Kind::Double)?, args[1].shallow_clone()])
        },
        &[x.shallow_clone(), Tensor::from(5.0f64)],
        &[Some(-1), None],
        &[Some(0), Some(0)],
        Randomness::Error,
    )?;
    assert_eq!(calls, 1);
    assert!(out[0].equal(&Tensor::from_slice(&[4.0f64, 6.0])));
    assert!(out[1].equal(&Tensor::from_slice(&[5.0f64, 5.0])));
    let nested = vmap(
        |args| vmap(square, args, &[Some(0)], &[Some(0)], Randomness::Error),
        &[x.shallow_clone()],
        &[Some(0)],
        &[Some(0)],
        Randomness::Error,
    )?;
    assert!(nested[0].equal(&x.square()));
    let batched = vmap(
        |args| Ok(jacrev(square, args)?.remove(0)),
        &[x],
        &[Some(0)],
        &[Some(0)],
        Randomness::Error,
    )?;
    let expected =
        Tensor::from_slice(&[2.0f64, 0.0, 0.0, 4.0, 6.0, 0.0, 0.0, 8.0]).reshape([2, 2, 2]);
    assert!(batched[0].equal(&expected));
    Ok(())
}

#[test]
fn vmap_controls_randomness_and_restores_scope_on_error() -> Result<()> {
    let x = Tensor::zeros([4, 8], (Kind::Float, rth::Device::Cpu));
    let random = |args: &[Tensor]| Ok(vec![args[0].f_rand_like()?]);
    let run = |mode| vmap(random, &[x.shallow_clone()], &[Some(0)], &[Some(0)], mode);
    assert!(run(Randomness::Error).is_err());
    let same = run(Randomness::Same)?;
    assert!(same[0].get(0).equal(&same[0].get(1)));
    let different = run(Randomness::Different)?;
    assert!(!different[0].get(0).equal(&different[0].get(1)));
    assert!(vmap(square, &[x], &[Some(0)], &[None], Randomness::Error).is_err());
    Ok(())
}

#[test]
fn functionalize_eliminates_intermediate_mutations_and_replays_inputs() -> Result<()> {
    let x = Tensor::from_slice(&[1.0f64, 2.0, 3.0, 4.0]);
    let output = functionalize(
        |args| {
            let mut view = args[0].f_narrow(0, 1, 2)?;
            let _ = view.f_add_scalar_(10.0)?;
            Ok(vec![args[0].f_square()?, view])
        },
        &[x.shallow_clone()],
        Functionalize::MutationsAndViews,
    )?;
    assert!(x.equal(&Tensor::from_slice(&[1.0f64, 12.0, 13.0, 4.0])));
    assert!(output[0].equal(&x.square()));
    assert!(output[1].equal(&Tensor::from_slice(&[12.0f64, 13.0])));

    let x = Tensor::from_slice(&[1.0f64, 2.0]);
    let args = [x.shallow_clone(), x.shallow_clone()];
    let output = functionalize(
        |args| {
            let _ = args[0].shallow_clone().f_add_scalar_(2.0)?;
            args[1].f_square().map(|x| vec![x])
        },
        &args,
        Functionalize::Mutations,
    )?;
    assert!(output[0].equal(&Tensor::from_slice(&[9.0f64, 16.0])));

    let x = Tensor::from_slice(&[2.0f64, 3.0]).set_requires_grad(true);
    let squared = functionalize(
        |args| {
            let mut intermediate = args[0].f_mul_scalar(1.0)?;
            let _ = intermediate.f_mul_(&args[0])?;
            Ok(vec![intermediate])
        },
        std::slice::from_ref(&x),
        Functionalize::Mutations,
    )?;
    squared[0].sum(Kind::Double).f_backward()?;
    assert!(x.grad().equal(&Tensor::from_slice(&[4.0f64, 6.0])));
    Ok(())
}

#[test]
fn functional_call_uses_explicit_parameters_and_preserves_gradients() -> Result<()> {
    let original = NamedTensors::from([("weight".to_owned(), Tensor::from(2.0f64))]);
    let weight = Tensor::from(4.0f64).set_requires_grad(true);
    let replacement = NamedTensors::from([("weight".to_owned(), weight.shallow_clone())]);
    let options = FunctionalCallOptions { strict: true };
    let output = functional_call(
        |state| state["weight"].f_mul_scalar(3.0),
        &original,
        &replacement,
        options,
    )?;
    assert_eq!(output.double_value(&[]), 12.0);
    output.f_backward()?;
    assert_eq!(weight.grad().double_value(&[]), 3.0);
    assert_eq!(original["weight"].double_value(&[]), 2.0);
    assert!(functional_call(|_| Ok(()), &original, &NamedTensors::new(), options).is_err());
    Ok(())
}
