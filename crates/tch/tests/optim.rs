use tch::optim::{
    adam, adamw, rms_prop, sgd, Optimizer, OptimizerClosureStep, OptimizerConfig,
    OptimizerExecution, OptimizerState, OptimizerStep, ParameterGroups,
};
use tch::{Kind, Result, Tensor};

fn step(optimizer: &mut impl OptimizerStep, param: &Tensor, grad: [f64; 2]) -> Result<()> {
    let loss = param.f_mul(&Tensor::from_slice(&grad))?.f_sum(Kind::Double)?;
    optimizer.f_backward_step(&loss)
}

fn check_update(config: impl OptimizerConfig, expected: [f64; 2]) -> Result<()> {
    let param = Tensor::from_slice(&[1.0f64, -2.]).set_requires_grad(true);
    let mut optimizer = Optimizer::new([param.shallow_clone()], config, 0.05)?;
    for grad in [[0.4, -0.8], [-0.3, 0.1], [0.7, 0.5]] {
        step(&mut optimizer, &param, grad)?;
    }
    assert!(param.f_allclose(&Tensor::from_slice(&expected), 1e-12, 1e-12, false)?);
    Ok(())
}

// Reference values from PyTorch 2.13 with foreach disabled and float64 parameters.
#[test]
fn single_tensor_updates_match_pytorch() -> Result<()> {
    check_update(sgd(0.8, 0., 0.02, true), [0.907506981528, -1.925094963056])?;
    check_update(sgd(0.8, 0.1, 0.02, false), [0.9390966829899999, -1.92321361598])?;
    check_update(adam(0.8, 0.94, 0.02).amsgrad(true), [0.9153028259359608, -1.920834357445589])?;
    check_update(adamw(0.8, 0.94, 0.02).amsgrad(true), [0.9163892840322049, -1.920594372708632])?;
    check_update(rms_prop(0.93, 1e-8, 0.02, 0.8, true), [0.5550194091743249, -1.6462350336121525])
}

#[test]
fn checkpoint_is_independent_and_updates_skip_missing_gradients() -> Result<()> {
    let initial = [1.0f64, -2.];
    let config = adamw(0.8, 0.94, 0.02).amsgrad(true);
    let param = Tensor::from_slice(&initial).set_requires_grad(true);
    let other = Tensor::from_slice(&initial).set_requires_grad(true);
    let mut optimizer = Optimizer::new([param.shallow_clone()], config, 0.05)?;
    assert!(optimizer.add_param_group([param.shallow_clone()], config, 0.03).is_err());
    assert_eq!(optimizer.add_param_group([other.shallow_clone()], config, 0.03)?, 1);
    step(&mut optimizer, &param, [0.4, -0.8])?;
    assert!(other.f_equal(&Tensor::from_slice(&initial))?);
    optimizer.set_group_lr(0, 0.04)?;
    let snapshot = optimizer.state_dict()?;
    let copied = param.f_detach()?.f_clone_with_memory_format(None)?.set_requires_grad(true);
    let mut restored = Optimizer::new([copied.shallow_clone()], config, 1.0)?;
    assert!(restored.load_state_dict(&snapshot).is_err());
    restored.add_param_group(
        [Tensor::from_slice(&initial).set_requires_grad(true)],
        config,
        0.5,
    )?;
    step(&mut optimizer, &param, [-0.3, 0.1])?;
    restored.load_state_dict(&snapshot)?;
    assert_eq!(restored.group_ids()?, [0, 1]);
    assert_eq!(restored.group_lr(0)?, 0.04);
    let loss = restored.f_step_with_closure(&mut || {
        copied.f_mul(&Tensor::from_slice(&[-0.3f64, 0.1]))?.f_sum(Kind::Double)
    })?;
    assert!(!loss.requires_grad());
    assert!(param.f_equal(&copied)?);
    optimizer.f_zero_grad()?;
    assert!(!param.grad().defined());
    Ok(())
}

#[test]
fn sgd_reuses_sparse_momentum() -> Result<()> {
    let param = Tensor::from_slice(&[1.0f64, 2., 3., 4.]).reshape([2, 2]).set_requires_grad(true);
    let indices = Tensor::from_slice(&[1i64, 1]);
    let mut optimizer = Optimizer::new([param.shallow_clone()], sgd(0.5, 0., 0., false), 0.1)?;
    for _ in 0..2 {
        let loss = Tensor::f_embedding(&param, &indices, -1, false, true)?.f_sum(Kind::Double)?;
        optimizer.f_backward_step(&loss)?;
        assert!(param.grad().is_sparse());
    }
    let expected = Tensor::from_slice(&[1.0f64, 2., 2.5, 3.5]).reshape([2, 2]);
    assert!(param.f_allclose(&expected, 1e-12, 1e-12, false)?);
    Ok(())
}

fn compare_execution(
    config: impl OptimizerConfig,
    execution: OptimizerExecution,
    device: tch::Device,
) -> Result<()> {
    fn params(device: tch::Device) -> [Tensor; 3] {
        [
            Tensor::from_slice(&[1.0f64, -2.]).to_device(device).set_requires_grad(true),
            Tensor::from_slice(&[2.0f64, -3.]).to_device(device).set_requires_grad(true),
            Tensor::from_slice(&[3.0f32, -4.]).to_device(device).set_requires_grad(true),
        ]
    }
    fn run(opt: &mut impl OptimizerStep, params: &[Tensor; 3], step: usize) -> Result<()> {
        let mut loss = params[0].f_square()?.f_sum(Kind::Double)?;
        if step > 0 {
            loss = loss.f_add(&params[1].f_mul_scalar(-0.4)?.f_sum(Kind::Double)?)?;
        }
        if step != 1 {
            loss = loss.f_add(&params[2].f_mul_scalar(0.7)?.f_sum(Kind::Float)?)?;
        }
        opt.f_backward_step(&loss)
    }

    let expected = params(device);
    let actual = params(device);
    let mut eager =
        Optimizer::new(expected.each_ref().map(Tensor::shallow_clone), config.clone(), 0.05)?
            .with_execution(OptimizerExecution::Eager)?;
    let mut batch = Optimizer::new(actual.each_ref().map(Tensor::shallow_clone), config, 0.05)?
        .with_execution(execution)?;
    for step in 0..4 {
        run(&mut eager, &expected, step)?;
        run(&mut batch, &actual, step)?;
        for (actual, expected) in actual.iter().zip(&expected) {
            assert!(
                actual.f_allclose(expected, 1e-6, 1e-8, false)?,
                "{execution:?} at step {step}: {actual:?} vs {expected:?}"
            );
            let actual = actual.grad();
            let expected = expected.grad();
            assert_eq!(actual.defined(), expected.defined());
            if actual.defined() {
                assert!(actual.f_allclose(&expected, 1e-6, 1e-8, false)?);
            }
        }
    }
    Ok(())
}

#[test]
fn foreach_and_fused_match_eager_with_mixed_dtypes_and_staggered_gradients() -> Result<()> {
    let devices = std::iter::once(tch::Device::Cpu)
        .chain(tch::Cuda::is_available().then_some(tch::Device::Cuda(0)));
    for device in devices {
        for execution in
            [OptimizerExecution::Auto, OptimizerExecution::Foreach, OptimizerExecution::Fused]
        {
            compare_execution(sgd(0., 0., 0.02, false), execution, device)?;
            compare_execution(sgd(0.8, 0.1, 0.02, false), execution, device)?;
            compare_execution(sgd(0.8, 0., 0., true), execution, device)?;
            compare_execution(adam(0.8, 0.94, 0.02).amsgrad(true), execution, device)?;
            compare_execution(adamw(0.8, 0.94, 0.02).amsgrad(true), execution, device)?;
        }
        compare_execution(
            rms_prop(0.93, 1e-8, 0.02, 0.8, true),
            OptimizerExecution::Foreach,
            device,
        )?;
    }
    Ok(())
}

#[test]
fn fused_rejects_rmsprop_and_sparse_sgd() -> Result<()> {
    let initial = Tensor::from_slice(&[1.0f64, 2., 3., 4.]).reshape([2, 2]);
    let param = initial.f_clone_with_memory_format(None)?.set_requires_grad(true);
    assert!(Optimizer::new([param.shallow_clone()], rms_prop(0.9, 1e-8, 0., 0., false), 0.1)?
        .with_execution(OptimizerExecution::Fused)
        .is_err());
    let mut optimizer = Optimizer::new([param.shallow_clone()], sgd(0., 0., 0., false), 0.1)?
        .with_execution(OptimizerExecution::Fused)?;
    let indices = Tensor::from_slice(&[1i64, 1]);
    let loss = Tensor::f_embedding(&param, &indices, -1, false, true)?.f_sum(Kind::Double)?;
    assert!(optimizer.f_backward_step(&loss).is_err());
    assert!(param.f_equal(&initial)?);
    optimizer.set_execution(OptimizerExecution::Foreach)?;
    optimizer.f_step()?;
    assert!(param.f_allclose(
        &Tensor::from_slice(&[1.0f64, 2., 2.8, 3.8]).reshape([2, 2]),
        1e-12,
        1e-12,
        false
    )?);
    Ok(())
}
