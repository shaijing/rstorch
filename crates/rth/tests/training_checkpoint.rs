use rth::checkpoint;
use rth::nn::VarStore;
use rth::optim::lr_scheduler::{
    CyclicMode, LrFunction, LrScheduler, MomentumBounds, PlateauConfig, ReduceLrOnPlateau, Schedule,
};
use rth::optim::{sgd, Adam, Lbfgs, LbfgsConfig, OptimizerConfig, OptimizerStep, ParameterGroups};
use rth::{Device, Kind, Result, Tensor};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

struct CheckpointFile(PathBuf);

impl CheckpointFile {
    fn new() -> Self {
        static ID: AtomicU64 = AtomicU64::new(0);
        let id = ID.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("rth-training-{}-{id}.ot", std::process::id())))
    }
}

impl Drop for CheckpointFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn step(optimizer: &mut impl OptimizerStep, param: &Tensor, target: f64) -> Result<()> {
    optimizer.f_backward_step(&param.f_sub_scalar(target)?.f_square()?.f_sum(None)?)
}

fn model(device: Device) -> (VarStore, Tensor, Tensor) {
    let mut store = VarStore::new(device);
    store.set_kind(Kind::Double);
    let weight = (store.root().set_group(7) / "layer").ones("weight", &[2]);
    let buffer = store.root().add("buffer", Tensor::from(3.0f64).to_device(device), false);
    (store, weight, buffer)
}

#[test]
fn training_resumes_with_adam_buffers_and_scheduler_momentum() -> Result<()> {
    let path = CheckpointFile::new();
    let (source, weight, buffer) = model(Device::Cpu);
    let mut optimizer = Adam::default().amsgrad(true).build(&source, 0.1)?;
    let mut scheduler = LrScheduler::new(
        &mut optimizer,
        Schedule::Cyclic {
            base_lr: 0.01,
            max_lr: 0.04,
            up_steps: 2,
            down_steps: 3,
            mode: CyclicMode::Triangular,
        }
        .with_momentum(MomentumBounds { base: 0.7, max: 0.9 }),
    )?;
    for target in [0.0, 2.0, -0.5] {
        step(&mut optimizer, &weight, target)?;
        scheduler.step(&mut optimizer)?;
    }
    checkpoint::save(&path.0, &source, &mut optimizer, &scheduler)?;

    let (destination, restored_weight, mut restored_buffer) = model(Device::Cpu);
    let _ = restored_buffer.f_fill_(0.)?;
    let mut restored = Adam::default().build(&destination, 0.4)?;
    let mut restored_scheduler =
        LrScheduler::new(&mut restored, Schedule::Step { step_size: 2, gamma: 0.3 })?;
    checkpoint::load(&path.0, &destination, &mut restored, &mut restored_scheduler)?;
    assert!(restored_weight.equal(&weight));
    assert!(restored_buffer.equal(&buffer));
    assert_eq!(restored_scheduler.step_index(), scheduler.step_index());
    assert_eq!(restored_scheduler.last_momenta(), scheduler.last_momenta());
    for target in [0.3, 0.9, -1.3, 4.1] {
        step(&mut optimizer, &weight, target)?;
        step(&mut restored, &restored_weight, target)?;
        assert_eq!(scheduler.step(&mut optimizer)?, restored_scheduler.step(&mut restored)?);
        assert_eq!(optimizer.group_momentum(7)?, restored.group_momentum(7)?);
        assert!(restored_weight.equal(&weight));
    }
    Ok(())
}

#[test]
fn restore_requires_matching_callbacks_and_leaves_state_on_error() -> Result<()> {
    let path = CheckpointFile::new();
    let (source, weight, _) = model(Device::Cpu);
    let mut optimizer = sgd(0.8, 0., 0., false).build(&source, 0.1)?;
    let policy = || Schedule::Lambda(LrFunction::new(|_, step| 0.9f64.powf(step as f64)));
    let mut scheduler = LrScheduler::new(&mut optimizer, policy())?;
    step(&mut optimizer, &weight, 0.)?;
    scheduler.step(&mut optimizer)?;
    checkpoint::save(&path.0, &source, &mut optimizer, &scheduler)?;

    let (destination, restored_weight, _) = model(Device::Cpu);
    let mut restored = sgd(0.8, 0., 0., false).build(&destination, 0.4)?;
    let mut wrong = LrScheduler::new(&mut restored, Schedule::Step { step_size: 2, gamma: 0.3 })?;
    let previous = restored_weight.f_clone_with_memory_format(None)?;
    assert!(checkpoint::load(&path.0, &destination, &mut restored, &mut wrong).is_err());
    assert!(restored_weight.equal(&previous));
    assert_eq!(restored.group_lr(7)?, 0.4);
    assert_eq!(wrong.step_index(), 0);

    let mut restored_scheduler = LrScheduler::new(&mut restored, policy())?;
    checkpoint::load(&path.0, &destination, &mut restored, &mut restored_scheduler)?;
    assert_eq!(scheduler.step(&mut optimizer)?, restored_scheduler.step(&mut restored)?);
    step(&mut optimizer, &weight, 0.5)?;
    step(&mut restored, &restored_weight, 0.5)?;
    assert!(restored_weight.equal(&weight));
    Ok(())
}

#[test]
fn plateau_restores_unobserved_best_and_metric_history() -> Result<()> {
    let path = CheckpointFile::new();
    let (source, _, _) = model(Device::Cpu);
    let mut optimizer = Adam::default().build(&source, 0.1)?;
    let config = PlateauConfig { patience: 1, factor: 0.5, ..Default::default() };
    let mut scheduler = ReduceLrOnPlateau::new(&optimizer, config, 0.)?;
    let (destination, _, _) = model(Device::Cpu);
    let mut restored = Adam::default().build(&destination, 0.2)?;
    let mut other = ReduceLrOnPlateau::new(&restored, Default::default(), 0.)?;

    for prefix in [vec![], vec![1.0, 1.1]] {
        for metric in prefix {
            scheduler.step(&mut optimizer, metric)?;
        }
        checkpoint::save(&path.0, &source, &mut optimizer, &scheduler)?;
        checkpoint::load_on_device(&path.0, &destination, &mut restored, &mut other, Device::Cpu)?;
        for metric in [1.2, 1.3, 1.4] {
            assert_eq!(scheduler.step(&mut optimizer, metric)?, other.step(&mut restored, metric)?);
        }
    }
    Ok(())
}

#[test]
fn lbfgs_history_and_optional_scheduler_round_trip() -> Result<()> {
    let path = CheckpointFile::new();
    let (source, weight, _) = model(Device::Cpu);
    let config = LbfgsConfig { max_iter: 1, lr: 0.2, ..Default::default() };
    let mut optimizer = Lbfgs::build(&source, config)?;
    let loss = |weight: &Tensor| -> Result<Tensor> {
        weight.f_sub_scalar(2.)?.f_pow_tensor_scalar(4.)?.f_sum(None)
    };
    for _ in 0..3 {
        let _ = optimizer.step(|| loss(&weight))?;
    }
    checkpoint::save(&path.0, &source, &mut optimizer, &())?;
    let (destination, restored_weight, _) = model(Device::Cpu);
    let mut restored = Lbfgs::build(&destination, LbfgsConfig::default())?;
    checkpoint::load(&path.0, &destination, &mut restored, &mut ())?;
    for _ in 0..3 {
        let _ = optimizer.step(|| loss(&weight))?;
        let _ = restored.step(|| loss(&restored_weight))?;
        assert!(weight.equal(&restored_weight));
    }
    Ok(())
}

#[test]
fn sparse_sgd_momentum_round_trips() -> Result<()> {
    let path = CheckpointFile::new();
    let build = || {
        let store = VarStore::new(Device::Cpu);
        let weight = store.root().ones("embedding", &[4, 2]);
        let optimizer = sgd(0.8, 0., 0., false).build(&store, 0.1)?;
        Ok::<_, rth::RthError>((store, weight, optimizer))
    };
    let (source, weight, mut optimizer) = build()?;
    let loss = |weight: &Tensor| {
        Tensor::f_embedding(weight, &Tensor::from_slice(&[0i64, 2, 0]), -1, false, true)?
            .f_sum(None)
    };
    optimizer.f_backward_step(&loss(&weight)?)?;
    checkpoint::save(&path.0, &source, &mut optimizer, &())?;
    let (destination, restored_weight, mut restored) = build()?;
    checkpoint::load(&path.0, &destination, &mut restored, &mut ())?;
    optimizer.f_backward_step(&loss(&weight)?)?;
    restored.f_backward_step(&loss(&restored_weight)?)?;
    assert!(weight.equal(&restored_weight));
    Ok(())
}

#[test]
fn reordered_model_parameters_fail_without_mutating_destination() -> Result<()> {
    let path = CheckpointFile::new();
    let source = VarStore::new(Device::Cpu);
    let _ = source.root().ones("first", &[2]);
    let _ = source.root().ones("second", &[2]);
    let mut optimizer = Adam::default().build(&source, 0.01)?;
    checkpoint::save(&path.0, &source, &mut optimizer, &())?;

    let destination = VarStore::new(Device::Cpu);
    let second = destination.root().zeros("second", &[2]);
    let first = destination.root().zeros("first", &[2]);
    let mut restored = Adam::default().build(&destination, 0.2)?;
    assert!(checkpoint::load(&path.0, &destination, &mut restored, &mut ()).is_err());
    assert_eq!(restored.group_lr(0)?, 0.2);
    assert!(first.equal(&Tensor::zeros_like(&first)));
    assert!(second.equal(&Tensor::zeros_like(&second)));
    Ok(())
}

#[cfg(feature = "cuda-tests")]
#[test]
fn cuda_checkpoint_maps_model_and_optimizer_tensors_to_cpu() -> Result<()> {
    let path = CheckpointFile::new();
    let (source, weight, _) = model(Device::Cuda(0));
    let mut optimizer = Adam::default().build(&source, 0.1)?;
    for target in [0.0, 0.5] {
        step(&mut optimizer, &weight, target)?;
    }
    checkpoint::save(&path.0, &source, &mut optimizer, &())?;

    let (destination, restored_weight, _) = model(Device::Cpu);
    let mut restored = Adam::default().build(&destination, 0.2)?;
    checkpoint::load_on_device(&path.0, &destination, &mut restored, &mut (), Device::Cpu)?;
    assert!(restored_weight.equal(&weight.to_device(Device::Cpu)));
    step(&mut optimizer, &weight, -0.5)?;
    step(&mut restored, &restored_weight, -0.5)?;
    assert!(restored_weight.allclose(&weight.to_device(Device::Cpu), 1e-10, 1e-10, false));
    Ok(())
}

#[test]
fn components_save_and_restore_independently() -> Result<()> {
    let model_path = CheckpointFile::new();
    let optimizer_path = CheckpointFile::new();
    let scheduler_path = CheckpointFile::new();
    let (source, weight, _) = model(Device::Cpu);
    let mut optimizer = Adam::default().build(&source, 0.1)?;
    let mut scheduler =
        LrScheduler::new(&mut optimizer, Schedule::Step { step_size: 1, gamma: 0.5 })?;
    step(&mut optimizer, &weight, 0.)?;
    scheduler.step(&mut optimizer)?;
    checkpoint::save_model(&model_path.0, &source)?;
    checkpoint::save_optimizer(&optimizer_path.0, &mut optimizer)?;
    checkpoint::save_scheduler(&scheduler_path.0, &scheduler)?;

    let (destination, restored_weight, _) = model(Device::Cpu);
    let mut restored = Adam::default().build(&destination, 0.2)?;
    let mut restored_scheduler =
        LrScheduler::new(&mut restored, Schedule::Step { step_size: 2, gamma: 0.9 })?;
    checkpoint::load_scheduler(&scheduler_path.0, &mut restored_scheduler, &[7])?;
    assert_eq!(restored.group_lr(7)?, 0.2);
    assert_eq!(restored_scheduler.step_index(), 1);
    assert!(checkpoint::load_optimizer(&model_path.0, &mut restored).is_err());
    checkpoint::load_optimizer(&optimizer_path.0, &mut restored)?;
    assert_eq!(restored.group_lr(7)?, 0.05);
    assert!(restored_weight.equal(&Tensor::ones_like(&restored_weight)));
    checkpoint::load_model(&model_path.0, &destination)?;
    assert!(restored_weight.equal(&weight));

    step(&mut optimizer, &weight, 0.4)?;
    step(&mut restored, &restored_weight, 0.4)?;
    assert!(restored_weight.equal(&weight));
    assert_eq!(scheduler.step(&mut optimizer)?, restored_scheduler.step(&mut restored)?);
    Ok(())
}
