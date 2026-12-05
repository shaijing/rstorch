use rth::distributed::{
    DTensor, DeviceMesh, DistributedDataParallel, FullyShardedDataParallel, Placement,
    ProcessGroup, Store, TcpStoreOptions, checkpoint,
};
use rth::nn::VarStore;
use rth::optim::{
    OptimizerConfig, ParameterGroups,
    lr_scheduler::{LrScheduler, Schedule},
    sgd,
};
use rth::{Device, Kind, Result, Tensor};
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
    time::Duration,
};

const TIMEOUT: Duration = Duration::from_secs(20);
const CPU: (Kind, Device) = (Kind::Float, Device::Cpu);

struct TestDirectory(PathBuf);

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn distributed_training_runs_on_four_gloo_ranks() -> Result<()> {
    if !ProcessGroup::gloo_is_available() {
        return Ok(());
    }
    let dir = TestDirectory(
        std::env::temp_dir().join(format!("rth-distributed-training-{}", std::process::id())),
    );
    std::fs::create_dir(&dir.0)?;
    let store = Store::tcp(
        "127.0.0.1",
        TcpStoreOptions {
            port: 0,
            is_server: true,
            workers: Some(5),
            wait_for_workers: false,
            timeout: TIMEOUT,
        },
    )?;
    let port = store.tcp_port()?.to_string();
    let executable = std::env::current_exe()?;
    let children = (0..4)
        .map(|rank| {
            Command::new(&executable)
                .args(["--exact", "training_rank", "--nocapture"])
                .env("RTH_TRAINING_RANK", rank.to_string())
                .env("RTH_TRAINING_PORT", &port)
                .env("RTH_TRAINING_CHECKPOINT", dir.0.join("checkpoint"))
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
        })
        .collect::<std::io::Result<Vec<_>>>()?;
    for (rank, child) in children.into_iter().enumerate() {
        let output = child.wait_with_output()?;
        assert!(
            output.status.success(),
            "rank {rank}\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    Ok(())
}

#[test]
fn training_rank() -> Result<()> {
    let Ok(rank) = std::env::var("RTH_TRAINING_RANK") else { return Ok(()) };
    let rank: i32 = rank.parse().unwrap();
    let port = std::env::var("RTH_TRAINING_PORT").unwrap().parse().unwrap();
    let path = PathBuf::from(std::env::var_os("RTH_TRAINING_CHECKPOINT").unwrap());
    rth::set_num_threads(1);
    let store = Store::tcp(
        "127.0.0.1",
        TcpStoreOptions { port, workers: Some(5), timeout: TIMEOUT, ..Default::default() },
    )?;
    let world = ProcessGroup::gloo(&store.with_prefix("world")?, rank, 4, None, TIMEOUT)?;
    let mesh = DeviceMesh::new(world.clone(), &store, &[2, 2], "train-mesh", TIMEOUT)?;
    test_dtensor(&mesh, rank)?;
    test_ddp(&world, rank)?;
    test_fsdp(&mesh, &path, rank)?;
    world.barrier()?;
    Ok(())
}

fn test_dtensor(mesh: &DeviceMesh, rank: i32) -> Result<()> {
    assert_eq!(mesh.coordinate(), &[(rank / 2) as usize, (rank % 2) as usize]);
    assert_eq!(mesh.coordinate_of(3)?, [1, 1]);
    let left = Tensor::arange(15, CPU).reshape([5, 3]);
    let right = Tensor::arange(12, CPU).reshape([3, 4]);
    let placements = [Placement::Shard(0), Placement::Shard(1)];
    let lhs = DTensor::distribute(&left, mesh.clone(), &placements)?;
    let rhs =
        DTensor::distribute(&right, mesh.clone(), &[Placement::Replicate, Placement::Shard(0)])?;
    assert!(lhs.full_tensor()?.equal(&left));
    assert!(lhs.add(&lhs)?.full_tensor()?.equal(&(&left * 2.)));
    let result = lhs.matmul(&rhs)?;
    assert_eq!(result.placements(), &[Placement::Shard(0), Placement::PartialSum]);
    assert!(result.full_tensor()?.equal(&left.matmul(&right)));
    let repartition = lhs.redistribute(&[Placement::Replicate, Placement::Shard(0)])?;
    assert!(repartition.full_tensor()?.equal(&left));
    let leaf = lhs.local().f_detach()?.f_set_requires_grad(true)?;
    let differentiable =
        DTensor::from_local(leaf.shallow_clone(), mesh.clone(), &[5, 3], &placements)?;
    differentiable.full_tensor()?.f_sum(None)?.f_mul_scalar(f64::from(rank + 1))?.f_backward()?;
    assert!(leaf.grad().equal(&Tensor::full(leaf.size(), 10.0, CPU)));
    Ok(())
}

fn test_ddp(world: &ProcessGroup, rank: i32) -> Result<()> {
    let store = VarStore::new(Device::Cpu);
    let weight = store.root().var("weight", &[5], rth::nn::Init::Const(f64::from(rank + 1)));
    let auxiliary = store.root().ones("aux", &[]);
    let untouched = store.root().ones("untouched", &[]);
    let model = DistributedDataParallel::new((), &store, world.clone())?;
    assert!(weight.equal(&Tensor::ones([5], CPU)));
    let mut optimizer = sgd(0., 0., 0., false).build(&store, 0.1)?;
    let loss = weight.f_sum(None)?.f_mul_scalar(f64::from(rank + 1))?;
    let loss = if rank == 0 { loss.f_add(&auxiliary)? } else { loss };
    model.backward_step(&mut optimizer, &loss)?;
    assert!(weight.allclose(&Tensor::full([5], 0.75, CPU), 1e-6, 1e-6, false));
    assert!((auxiliary.double_value(&[]) - 0.975).abs() < 1e-6);
    assert!(!untouched.grad().defined());
    Ok(())
}

fn test_fsdp(mesh: &DeviceMesh, path: &Path, rank: i32) -> Result<()> {
    let initial = VarStore::new(Device::Cpu);
    let _ = (initial.root().set_group(7) / "layer").ones("weight", &[5]);
    let model = FullyShardedDataParallel::new(&initial, mesh.world().clone())?;
    drop(initial);
    assert_eq!(model.local_store().variables()["layer.weight"].size(), [2]);
    let mut optimizer = sgd(0.8, 0., 0., false).build(model.local_store(), 0.1)?;
    let mut scheduler =
        LrScheduler::new(&mut optimizer, Schedule::Step { step_size: 1, gamma: 0.5 })?;
    let loss = |params: &rth::func::NamedTensors| {
        params["layer.weight"].f_square()?.f_sum(None)?.f_mul_scalar(f64::from(rank + 1))
    };
    let value = |params: &rth::func::NamedTensors| Ok(params["layer.weight"].shallow_clone());
    let _ = model.backward_step(&mut optimizer, loss)?;
    assert!(model.forward(value)?.allclose(&Tensor::full([5], 0.5, CPU), 1e-6, 1e-6, false));
    scheduler.step(&mut optimizer)?;
    checkpoint::save(path, mesh, model.local_store(), &mut optimizer, &scheduler)?;

    let _ = model.backward_step(&mut optimizer, loss)?;
    let continued = model.forward(value)?;
    scheduler.step(&mut optimizer)?;
    checkpoint::load(path, mesh, model.local_store(), &mut optimizer, &mut scheduler)?;
    assert_eq!(scheduler.step_index(), 1);
    assert_eq!(optimizer.group_lr(7)?, 0.05);
    let _ = model.backward_step(&mut optimizer, loss)?;
    assert!(model.forward(value)?.equal(&continued));
    scheduler.step(&mut optimizer)?;

    if rank == 0 {
        std::fs::write(path.join("rank-2.ot"), b"invalid archive")?;
    }
    mesh.world().barrier()?;
    assert!(
        checkpoint::load(path, mesh, model.local_store(), &mut optimizer, &mut scheduler).is_err()
    );
    assert!(model.forward(value)?.equal(&continued));
    assert_eq!(scheduler.step_index(), 2);
    assert_eq!(optimizer.group_lr(7)?, 0.025);
    Ok(())
}
