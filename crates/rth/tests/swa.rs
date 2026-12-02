use rth::nn::{self, ModuleT};
use rth::optim::lr_scheduler::{
    Annealing, CyclicMode, LrScheduler, MomentumBounds, OneCycleConfig, Schedule,
};
use rth::optim::swa_utils::{swa_lr, update_bn, AveragedModel, Averaging};
use rth::optim::{sgd, Adam, OptimizerConfig, ParameterGroups, Sgd};
use rth::{Device, Result, RthError, Tensor};
use std::collections::BTreeMap;

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 5e-8, "got {actual}, expected {expected}");
}

#[test]
fn averaging_matches_swa_and_ema_with_parameter_and_buffer_updates() -> Result<()> {
    fn variables() -> nn::VarStore {
        let store = nn::VarStore::new(Device::Cpu);
        let _ = store.root().zeros("parameter", &[1]);
        let _ = store.root().zeros_no_train("buffer", &[1]);
        let _ = store.root().add("counter", Tensor::from(0i64), false);
        store
    }

    let source = variables();
    let mut swa = AveragedModel::new((), variables(), Averaging::Swa, false)?;
    let mut ema = AveragedModel::new((), variables(), Averaging::Ema { decay: 0.75 }, true)?;
    let state = source.variables();
    for value in [2., 6., 10.] {
        rth::no_grad(|| -> Result<()> {
            let _ = state["parameter"].shallow_clone().f_fill_(value)?;
            let _ = state["buffer"].shallow_clone().f_fill_(value * 2.)?;
            let _ = state["counter"].shallow_clone().f_fill_(value as i64)?;
            Ok(())
        })?;
        swa.update_parameters(&source)?;
        ema.update_parameters(&source)?;
    }
    assert_eq!(swa.num_averaged(), 3);
    close(swa.var_store().variables()["parameter"].double_value(&[0]), 6.);
    close(swa.var_store().variables()["buffer"].double_value(&[0]), 20.);
    close(ema.var_store().variables()["parameter"].double_value(&[0]), 4.75);
    close(ema.var_store().variables()["buffer"].double_value(&[0]), 9.5);
    assert_eq!(ema.var_store().variables()["counter"].int64_value(&[]), 4);
    assert!(ema.update_parameters(&nn::VarStore::new(Device::Cpu)).is_err());
    assert_eq!(ema.num_averaged(), 3);
    Ok(())
}

#[test]
fn update_bn_uses_cumulative_batch_statistics_and_restores_regular_momentum() -> Result<()> {
    let store = nn::VarStore::new(Device::Cpu);
    let bn = nn::batch_norm1d(
        store.root(),
        1,
        nn::BatchNormConfig { momentum: 0.25, ..Default::default() },
    );
    let batches = [
        Tensor::from_slice(&[1.0f32, 3.]).reshape([2, 1]),
        Tensor::from_slice(&[5.0f32, 9., 13.]).reshape([3, 1]),
    ];
    let failure = update_bn(&[&bn], &batches, None, |x| {
        let _ = bn.try_forward_t(x, true)?;
        Err(RthError::Torch("aborted calibration".into()))
    });
    assert!(failure.is_err());
    close(bn.running_mean.double_value(&[0]), 0.);
    close(bn.running_var.double_value(&[0]), 1.);
    update_bn(&[&bn], &batches, Some(Device::Cpu), |x| {
        assert!(!bn.try_forward_t(x, true)?.requires_grad());
        Ok(())
    })?;
    close(bn.running_mean.double_value(&[0]), 5.5);
    close(bn.running_var.double_value(&[0]), 9.);
    let _ = bn.forward_t(&batches[0], true);
    close(bn.running_mean.double_value(&[0]), 4.625);
    close(bn.running_var.double_value(&[0]), 7.25);
    Ok(())
}

fn groups() -> nn::VarStore {
    let store = nn::VarStore::new(Device::Cpu);
    let _ = store.root().set_group(3).zeros("first", &[1]);
    let _ = store.root().set_group(9).zeros("second", &[1]);
    store
}

fn assert_groups(
    scheduler: &LrScheduler,
    optimizer: &impl ParameterGroups,
    expected: [(f64, f64); 2],
) -> Result<()> {
    for (index, (id, (lr, momentum))) in [3, 9].into_iter().zip(expected).enumerate() {
        close(scheduler.last_lrs()[index], lr);
        close(scheduler.last_momenta()[index].unwrap(), momentum);
        close(optimizer.group_lr(id)?, lr);
        close(optimizer.group_momentum(id)?.unwrap(), momentum);
    }
    Ok(())
}

#[test]
fn cyclic_uses_sparse_group_ids_and_cycles_sgd_momentum() -> Result<()> {
    let store = groups();
    let mut optimizer = Sgd::default().build(&store, 0.1)?;
    let policy = |base_lr, max_lr, base, max| {
        Schedule::Cyclic {
            base_lr,
            max_lr,
            up_steps: 2,
            down_steps: 1,
            mode: CyclicMode::Triangular2,
        }
        .with_momentum(MomentumBounds { base, max })
    };
    let mut scheduler = LrScheduler::new(
        &mut optimizer,
        Schedule::PerGroup(BTreeMap::from([
            (3, policy(0.01, 0.05, 0.8, 0.9)),
            (9, policy(0.02, 0.08, 0.7, 0.95)),
        ])),
    )?;
    // Reference values from torch.optim.lr_scheduler.CyclicLR.
    let steps = [
        [(0.01, 0.9), (0.02, 0.95)],
        [(0.03, 0.85), (0.05, 0.825)],
        [(0.05, 0.8), (0.08, 0.7)],
        [(0.01, 0.9), (0.02, 0.95)],
        [(0.02, 0.875), (0.035, 0.8875)],
    ];
    for (step, expected) in steps.into_iter().enumerate() {
        if step > 0 {
            scheduler.step(&mut optimizer)?;
        }
        assert_groups(&scheduler, &optimizer, expected)?;
    }
    scheduler.set_step(&mut optimizer, 1)?;
    let snapshot = scheduler.clone();
    optimizer.set_lr(0.5);
    optimizer.set_momentum(0.5);
    snapshot.apply(&mut optimizer)?;
    assert_groups(&snapshot, &optimizer, steps[1])
}

#[test]
fn one_cycle_uses_per_group_bounds_and_cycles_adam_beta1() -> Result<()> {
    let store = groups();
    let mut optimizer = Adam::default().build(&store, 0.1)?;
    let policy = |lr, base, max| {
        let config =
            OneCycleConfig { pct_start: 0.375, three_phase: true, ..OneCycleConfig::new(lr, 8) };
        Schedule::OneCycle(config).with_momentum(MomentumBounds { base, max })
    };
    let mut scheduler = LrScheduler::new(
        &mut optimizer,
        Schedule::PerGroup(BTreeMap::from([
            (3, policy(0.1, 0.8, 0.9)),
            (9, policy(0.2, 0.7, 0.95)),
        ])),
    )?;
    // Reference values from torch.optim.lr_scheduler.OneCycleLR.
    for (step, expected) in [
        [(0.004, 0.9), (0.008, 0.95)],
        [(0.052, 0.85), (0.104, 0.825)],
        [(0.1, 0.8), (0.2, 0.7)],
        [(0.052, 0.85), (0.104, 0.825)],
        [(0.004, 0.9), (0.008, 0.95)],
        [(0.0030001, 0.9), (0.0060002, 0.95)],
        [(0.0010003, 0.9), (0.0020006, 0.95)],
        [(4e-7, 0.9), (8e-7, 0.95)],
    ]
    .into_iter()
    .enumerate()
    {
        if step > 0 {
            scheduler.step(&mut optimizer)?;
        }
        assert_groups(&scheduler, &optimizer, expected)?;
    }
    Ok(())
}

#[test]
fn swa_lr_anneals_and_rejected_momentum_restores_rates() -> Result<()> {
    let store = groups();
    let mut optimizer = sgd(0.9, 0., 0., true).build(&store, 0.2)?;
    let mut swa = swa_lr(&mut optimizer, 0.1, 4, Annealing::Cosine)?;
    for expected in [0.18535534, 0.15, 0.11464466, 0.1, 0.1] {
        swa.step(&mut optimizer)?;
        close(optimizer.group_lr(3)?, expected);
    }
    let mut cyclic = LrScheduler::new(
        &mut optimizer,
        Schedule::Cyclic {
            base_lr: 0.01,
            max_lr: 0.02,
            up_steps: 1,
            down_steps: 1,
            mode: CyclicMode::Triangular,
        }
        .with_momentum(MomentumBounds { base: 0., max: 0.9 }),
    )?;
    assert!(cyclic.step(&mut optimizer).is_err());
    assert_eq!(cyclic.step_index(), 0);
    assert_groups(&cyclic, &optimizer, [(0.01, 0.9), (0.01, 0.9)])
}
