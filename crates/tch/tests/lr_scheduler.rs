use tch::optim::lr_scheduler::{
    Cooldown, CyclicMode, LrFunction, LrScheduler, OneCycleConfig, PlateauConfig, PlateauThreshold,
    ReduceLrOnPlateau, Schedule,
};
use tch::optim::{OptimizerConfig, ParameterGroups, Sgd};
use tch::{nn::VarStore, Device, Result};

fn assert_rates(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (&actual, &expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() < 1e-11, "expected {expected}, got {actual}");
    }
}

#[test]
fn step_schedules_match_pytorch() -> Result<()> {
    // Reference rates from torch.optim.lr_scheduler in PyTorch 2.13.
    let cases: Vec<(Schedule, &[f64])> = vec![
        (Schedule::Step { step_size: 2, gamma: 0.5 }, &[0.1, 0.1, 0.05, 0.05, 0.025]),
        (
            Schedule::MultiStep { milestones: vec![0, 2, 2, 6], gamma: 0.5 },
            &[0.05, 0.05, 0.0125, 0.0125, 0.0125],
        ),
        (Schedule::Constant { factor: 0.25, steps: 3 }, &[0.025, 0.025, 0.025, 0.1, 0.1]),
        (
            Schedule::Linear { start_factor: 0.25, end_factor: 0.75, steps: 3 },
            &[0.025, 0.041666666667, 0.058333333333, 0.075, 0.075],
        ),
        (Schedule::Polynomial { steps: 4, power: 2.0 }, &[0.1, 0.05625, 0.025, 0.00625, 0.0, 0.0]),
        (
            Schedule::CosineAnnealing { steps: 3, min_lr: 0.02 },
            &[0.1, 0.08, 0.04, 0.02, 0.04, 0.08, 0.1],
        ),
        (
            Schedule::CosineWarmRestarts { first_cycle_steps: 2, cycle_mult: 2, min_lr: 0.02 },
            &[0.1, 0.06, 0.1, 0.088284271247, 0.06, 0.031715728753, 0.1],
        ),
        (
            Schedule::Cyclic {
                base_lr: 0.01,
                max_lr: 0.09,
                up_steps: 2,
                down_steps: 1,
                mode: CyclicMode::Triangular2,
            },
            &[0.01, 0.05, 0.09, 0.01, 0.03, 0.05, 0.01],
        ),
        (
            Schedule::OneCycle(OneCycleConfig::new(0.1, 10)),
            &[
                0.004,
                0.052,
                0.1,
                0.095048463201,
                0.081174565395,
                0.061126202194,
                0.038874197806,
                0.018825834605,
                0.004951936799,
                4e-7,
                0.004951936799,
            ],
        ),
        (
            Schedule::Sequential {
                schedules: vec![
                    Schedule::Linear { start_factor: 0.25, end_factor: 1.0, steps: 2 },
                    Schedule::Exponential { gamma: 0.5 },
                ],
                milestones: vec![3],
            },
            &[0.025, 0.0625, 0.1, 0.1, 0.05, 0.025],
        ),
        (
            Schedule::Chained(vec![
                Schedule::Constant { factor: 0.5, steps: 2 },
                Schedule::Exponential { gamma: 0.5 },
            ]),
            &[0.05, 0.025, 0.025, 0.0125, 0.00625],
        ),
    ];
    let store = VarStore::new(Device::Cpu);
    let _weight = store.root().zeros("weight", &[1]);
    for (policy, expected) in cases {
        let can_seek = !matches!(policy, Schedule::Chained(_));
        let mut optimizer = Sgd::default().build(&store, 0.1)?;
        let mut scheduler = LrScheduler::new(&mut optimizer, policy)?;
        for (step, &rate) in expected.iter().enumerate() {
            if step > 0 {
                optimizer.step();
                scheduler.step(&mut optimizer)?;
            }
            assert_rates(scheduler.last_lrs(), &[rate]);
            assert_rates(&[optimizer.group_lr(0)?], &[rate]);
        }
        if can_seek {
            for (step, &rate) in expected.iter().enumerate().rev() {
                assert_rates(scheduler.set_step(&mut optimizer, step as u64)?, &[rate]);
            }
        }
    }
    Ok(())
}

#[test]
fn custom_schedules_use_group_ids_and_can_resume() -> Result<()> {
    let store = VarStore::new(Device::Cpu);
    let _first = store.root().set_group(3).zeros("first", &[1]);
    let _second = store.root().set_group(9).zeros("second", &[1]);
    let mut optimizer = Sgd::default().build(&store, 0.1)?;
    optimizer.set_group_lr(9, 0.2)?;
    let mut scheduler = LrScheduler::new(
        &mut optimizer,
        Schedule::Multiplicative(LrFunction::new(|group, step| match (group, step) {
            (9, 2) => f64::NAN,
            (3, _) => 0.5,
            _ => 0.75,
        })),
    )?;
    assert_rates(scheduler.step(&mut optimizer)?, &[0.05, 0.15]);
    let snapshot = scheduler.clone();
    assert!(scheduler.step(&mut optimizer).is_err());
    assert_eq!(scheduler.step_index(), 1);
    assert_rates(&[optimizer.group_lr(3)?, optimizer.group_lr(9)?], &[0.05, 0.15]);
    optimizer.set_lr(0.3);
    snapshot.apply(&mut optimizer)?;
    assert_rates(&[optimizer.group_lr(3)?, optimizer.group_lr(9)?], &[0.05, 0.15]);

    let mut lambda = LrScheduler::new(
        &mut optimizer,
        Schedule::Lambda(LrFunction::new(|group, step| (group as u64 + step) as f64)),
    )?;
    assert_rates(lambda.set_step(&mut optimizer, 2)?, &[0.25, 1.65]);
    Ok(())
}

#[test]
fn warmup_and_plateau_handle_boundaries() -> Result<()> {
    let store = VarStore::new(Device::Cpu);
    let _first = store.root().set_group(3).zeros("first", &[1]);
    let _second = store.root().set_group(9).zeros("second", &[1]);
    let mut optimizer = Sgd::default().build(&store, 0.1)?;
    let mut warmup = LrScheduler::new(
        &mut optimizer,
        Schedule::WarmupStableDecay {
            warmup_steps: 2,
            stable_steps: 2,
            decay_steps: 2,
            min_lr_ratio: 0.2,
            cooldown: Cooldown::Linear,
        },
    )?;
    assert_rates(warmup.last_lrs(), &[0.0, 0.0]);
    assert_rates(warmup.set_step(&mut optimizer, 3)?, &[0.1, 0.1]);
    assert_rates(warmup.set_step(&mut optimizer, 5)?, &[0.06, 0.06]);
    assert_rates(warmup.step(&mut optimizer)?, &[0.02, 0.02]);

    optimizer.set_lr(0.1);
    optimizer.set_group_lr(9, 0.2)?;
    let mut plateau = ReduceLrOnPlateau::with_group_min_lrs(
        &optimizer,
        PlateauConfig {
            factor: 0.5,
            patience: 1,
            cooldown: 1,
            threshold: PlateauThreshold::Absolute(0.01),
            ..Default::default()
        },
        [0.04, 0.06],
    )?;
    for (metric, rates) in [
        (1.0, [0.1, 0.2]),
        (0.995, [0.1, 0.2]),
        (1.1, [0.05, 0.1]),
        (1.1, [0.05, 0.1]),
        (f64::NAN, [0.05, 0.1]),
        (1.1, [0.04, 0.06]),
        (0.8, [0.04, 0.06]),
    ] {
        assert_rates(plateau.step(&mut optimizer, metric)?, &rates);
        assert_rates(&[optimizer.group_lr(3)?, optimizer.group_lr(9)?], &rates);
    }
    Ok(())
}
