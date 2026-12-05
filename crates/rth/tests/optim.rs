use rth::optim::{
    Optimizer, OptimizerClosureStep, OptimizerConfig, OptimizerExecution, OptimizerState,
    OptimizerStep, ParameterGroups, adam, adamw, rms_prop, sgd,
};
use rth::{Kind, Result, Tensor};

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
    device: rth::Device,
) -> Result<()> {
    fn params(device: rth::Device) -> [Tensor; 3] {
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
    let devices = std::iter::once(rth::Device::Cpu)
        .chain(rth::Cuda::is_available().then_some(rth::Device::Cuda(0)));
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
    assert!(
        Optimizer::new([param.shallow_clone()], rms_prop(0.9, 1e-8, 0., 0., false), 0.1)?
            .with_execution(OptimizerExecution::Fused)
            .is_err()
    );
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

#[test]
fn additional_optimizers_match_pytorch() -> Result<()> {
    use rth::optim::{Adadelta, Adafactor, Adagrad, Adamax, Asgd, Muon, NAdam, RAdam, Rprop};

    fn compare(
        config: impl OptimizerConfig,
        initial: &[f64],
        shape: &[i64],
        expected: &[f64],
    ) -> Result<()> {
        let param = Tensor::from_slice(initial).reshape(shape).set_requires_grad(true);
        let mut opt = Optimizer::new([param.shallow_clone()], config, 0.05)?;
        for grad in [
            [0.4, -0.8],
            [-0.3, 0.1],
            [0.7, 0.5],
            [0.2, -0.1],
            [-0.4, 0.7],
            [0.3, 0.6],
            [-0.4, -0.2],
        ] {
            step(&mut opt, &param, grad)?;
        }
        let expected = Tensor::from_slice(expected).reshape(shape);
        assert!(param.f_allclose(&expected, 1e-8, 1e-9, false)?, "{param:?} vs {expected:?}");
        Ok(())
    }
    fn vector(config: impl OptimizerConfig, expected: [f64; 2]) -> Result<()> {
        compare(config, &[1., -2.], &[2], &expected)
    }
    let wd = 0.02;
    vector(
        Adadelta { weight_decay: wd, ..Default::default() },
        [0.9998323647549259, -2.0001536266302407],
    )?;
    vector(
        Adagrad { weight_decay: wd, ..Default::default() },
        [0.9461022877925422, -2.011017203035931],
    )?;
    vector(
        Adamax { weight_decay: wd, ..Default::default() },
        [0.8813698725013265, -1.9441519834445937],
    )?;
    vector(
        Asgd { weight_decay: wd, t0: 1., ..Default::default() },
        [0.9681766758919377, -2.026001262125499],
    )?;
    vector(
        NAdam { weight_decay: wd, ..Default::default() },
        [0.9291785713960512, -2.0222089023772067],
    )?;
    vector(
        RAdam { weight_decay: wd, ..Default::default() },
        [0.9413424784374638, -1.9382793238324718],
    )?;
    vector(Rprop::default(), [0.8799999999999999, -2.0025])?;
    let matrix = [1., -2., 3., 4., 2., 1.];
    compare(
        Adafactor { weight_decay: wd, ..Default::default() },
        &matrix,
        &[3, 2],
        &[
            0.9039582807003919,
            -2.1801992009932483,
            2.890000210770349,
            3.777926589216626,
            1.8969792457353711,
            0.7988636941116883,
        ],
    )?;
    compare(
        Muon::default(),
        &matrix,
        &[3, 2],
        &[
            0.9057972003494651,
            -1.9577545166162273,
            2.836838493968434,
            3.8353693642406785,
            1.8713178471589493,
            0.9388074238122258,
        ],
    )
}

#[test]
fn sparse_adagrad_and_sparse_adam_match_pytorch() -> Result<()> {
    fn compare(config: impl OptimizerConfig, expected: [f64; 4]) -> Result<()> {
        let param =
            Tensor::from_slice(&[1.0f64, 2., 3., 4.]).reshape([2, 2]).set_requires_grad(true);
        let mut opt = Optimizer::new([param.shallow_clone()], config, 0.05)?;
        for ids in [[1i64, 1], [0, 1], [0, 0]] {
            let ids = Tensor::from_slice(&ids);
            let loss = Tensor::f_embedding(&param, &ids, -1, false, true)?.f_sum(Kind::Double)?;
            opt.f_backward_step(&loss)?;
        }
        let expected = Tensor::from_slice(&expected).reshape([2, 2]);
        assert!(param.f_allclose(&expected, 1e-10, 1e-10, false)?, "{param:?} vs {expected:?}");
        Ok(())
    }
    compare(
        rth::optim::Adagrad::default(),
        [0.9052786404570041, 1.9052786404570041, 2.927639320228502, 3.927639320228502],
    )?;
    compare(
        rth::optim::SparseAdam::default(),
        [0.921364545013669, 1.9213645450136692, 2.903391032559265, 3.903391032559265],
    )
}

#[test]
fn adagrad_foreach_and_fused_match_eager() -> Result<()> {
    let config = rth::optim::Adagrad {
        lr_decay: 0.08,
        weight_decay: 0.02,
        initial_accumulator_value: 0.1,
        maximize: true,
        ..Default::default()
    };
    let devices = std::iter::once(rth::Device::Cpu)
        .chain(rth::Cuda::is_available().then_some(rth::Device::Cuda(0)));
    for device in devices {
        for mode in [OptimizerExecution::Foreach, OptimizerExecution::Fused] {
            compare_execution(config, mode, device)?;
        }
    }
    Ok(())
}

#[test]
fn lbfgs_rechecks_loss_and_restores_parameters_on_error() -> Result<()> {
    use rth::optim::{Lbfgs, LbfgsConfig, LineSearch};

    for line_search in [None, Some(LineSearch::StrongWolfe)] {
        let param = Tensor::from_slice(&[4.0f64, -3.]).set_requires_grad(true);
        let mut opt =
            Lbfgs::new([param.shallow_clone()], LbfgsConfig { line_search, ..Default::default() })?;
        let target = Tensor::from_slice(&[1.0f64, 2.]);
        let objective = || param.f_sub(&target)?.f_square()?.f_sum(Kind::Double);
        let initial = param.f_detach()?.f_clone_with_memory_format(None)?;
        let mut evaluations = 0;
        let err = opt.step(|| {
            evaluations += 1;
            if evaluations > 1 {
                return Err(rth::RthError::Torch("test closure failure".into()));
            }
            objective()
        });
        assert!(err.is_err());
        assert!(param.f_equal(&initial)?);
        assert_eq!(opt.state_dict()?.evaluations, 0);
        let before = objective()?.f_double_value(&[])?;
        let loss = opt.step(objective)?;
        assert_eq!(loss.f_double_value(&[])?, before);
        assert!(param.f_allclose(&target, 1e-6, 1e-6, false)?);
        let state = opt.state_dict()?;
        assert!(state.evaluations > 1);
        opt.load_state_dict(&state)?;
    }
    Ok(())
}
