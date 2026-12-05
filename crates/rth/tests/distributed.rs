use rth::distributed::{ProcessGroup, ReduceOp, Store, TcpStoreOptions};
use rth::{Device, Kind, Result, Tensor, nn};
use std::{
    process::{Command, Stdio},
    time::Duration,
};

const TIMEOUT: Duration = Duration::from_secs(15);

#[test]
fn local_stores_support_prefixes_and_binary_values() -> Result<()> {
    let store = Store::hash(TIMEOUT)?;
    let prefix = store.with_prefix("training")?;
    prefix.set("weights", &[0, 255, 9])?;
    assert!(!store.check(&["weights"])?);
    assert!(prefix.check(&["weights"])?);
    assert_eq!(prefix.get("weights")?, [0, 255, 9]);
    assert_eq!(prefix.add("step", 2)?, 2);
    assert_eq!(prefix.add("step", 3)?, 5);
    prefix.wait(&["step"], Some(TIMEOUT))?;
    assert!(prefix.delete("weights")?);
    assert!(!prefix.check(&["weights"])?);

    let path = std::env::temp_dir().join(format!("rth-c10d-store-{}", std::process::id()));
    let file = Store::file(&path, 1, TIMEOUT)?;
    file.set("file", b"value")?;
    assert_eq!(file.get("file")?, b"value");
    drop(file);
    let _ = std::fs::remove_file(path);
    Ok(())
}

#[test]
fn gloo_runs_in_two_processes() -> Result<()> {
    if !ProcessGroup::gloo_is_available() {
        return Ok(());
    }
    let server = Store::tcp(
        "127.0.0.1",
        TcpStoreOptions {
            is_server: true,
            port: 0,
            workers: Some(3),
            wait_for_workers: false,
            timeout: TIMEOUT,
        },
    )?;
    let port = server.tcp_port()?.to_string();
    let test = std::env::current_exe()?;
    let spawn = |rank: &str| {
        Command::new(&test)
            .args(["--exact", "distributed_rank_process", "--nocapture"])
            .env("RTH_TEST_RANK", rank)
            .env("RTH_TEST_STORE_PORT", &port)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    };
    let first = spawn("0")?;
    let second = spawn("1")?;
    for result in [first.wait_with_output(), second.wait_with_output()] {
        let result = result?;
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
    }
    Ok(())
}

#[test]
fn distributed_rank_process() -> Result<()> {
    let Ok(rank) = std::env::var("RTH_TEST_RANK") else { return Ok(()) };
    let rank: i32 = rank.parse().unwrap();
    let port = std::env::var("RTH_TEST_STORE_PORT").unwrap().parse().unwrap();
    let store = Store::tcp(
        "127.0.0.1",
        TcpStoreOptions { port, workers: Some(3), timeout: TIMEOUT, ..Default::default() },
    )?;
    let group = ProcessGroup::gloo(&store.with_prefix("gloo")?, rank, 2, None, TIMEOUT)?;
    assert_eq!(group.rank(), rank);
    let mut input = Tensor::from(f64::from(rank + 1));
    let work = group.all_reduce_async(&input, ReduceOp::Sum)?;
    let _ = input.f_fill_(99.)?;
    let _completed = work.is_completed()?;
    assert_eq!(work.wait()?[0].double_value(&[]), 3.);
    assert_eq!(input.double_value(&[]), 99.);
    let local = Tensor::from(f64::from(rank + 1));
    assert_eq!(group.all_reduce(&local, ReduceOp::Average)?.double_value(&[]), 1.5);
    assert_eq!(group.broadcast(&local, 1)?.double_value(&[]), 2.);
    assert_eq!(
        group.reduce(&local, ReduceOp::Product, 0)?.map(|t| t.double_value(&[])),
        (rank == 0).then_some(2.)
    );
    let gathered = group.all_gather(&local)?;
    assert_eq!(gathered.iter().map(|t| t.double_value(&[])).collect::<Vec<_>>(), [1., 2.]);
    let chunks = [local.shallow_clone(), &local * 10.];
    assert_eq!(
        group.reduce_scatter(&chunks, ReduceOp::Sum)?.double_value(&[]),
        if rank == 0 { 3. } else { 30. }
    );
    let mut barrier = group.barrier_async()?;
    barrier.wait_timeout(TIMEOUT)?;
    assert!(barrier.wait()?.is_empty());

    compare_sync_batch_norm(&group, false)?;
    compare_sync_batch_norm(&group, true)?;
    group.barrier()?;
    Ok(())
}

fn compare_sync_batch_norm(group: &ProcessGroup, empty_rank: bool) -> Result<()> {
    let config =
        nn::SyncBatchNormConfig { affine: false, track_running_stats: false, ..Default::default() };
    let vars = nn::VarStore::new(Device::Cpu);
    let local_layer =
        nn::sync_batch_norm(vars.root() / "rank", 1, config).with_collective(group.clone());
    let reference = nn::sync_batch_norm(vars.root() / "reference", 1, config);
    let full =
        Tensor::from_slice(&[1.0f64, 2., 4., 7., 11.]).reshape([5, 1]).set_requires_grad(true);
    let split = if empty_rank { 0 } else { 2 };
    let (start, len) = if group.rank() == 0 { (0, split) } else { (split, 5 - split) };
    let local = full.f_narrow(0, start, len)?.f_detach()?.f_set_requires_grad(true)?;
    let weights = Tensor::from_slice(&[0.5f64, 1.5, -1., 2., 3.]).reshape([5, 1]);
    let output = local_layer.try_forward_t(&local, true)?;
    let expected = reference.try_forward_t(&full, true)?;
    assert!(output.allclose(&expected.f_narrow(0, start, len)?, 1e-12, 1e-12, false));
    output.f_mul(&weights.f_narrow(0, start, len)?)?.f_sum(Kind::Double)?.f_backward()?;
    expected.f_mul(&weights)?.f_sum(Kind::Double)?.f_backward()?;
    assert!(local.grad().allclose(&full.grad().f_narrow(0, start, len)?, 1e-11, 1e-11, false));
    Ok(())
}

#[cfg(feature = "cuda-tests")]
#[test]
fn nccl_collectives_on_cuda() -> Result<()> {
    if !ProcessGroup::nccl_is_available() {
        return Ok(());
    }
    let store = Store::hash(TIMEOUT)?;
    let mut group = ProcessGroup::nccl(&store, 0, 1, 0, TIMEOUT)?;
    let data = Tensor::ones([4], (Kind::Float, Device::Cuda(0)));
    assert!(group.all_reduce(&data, ReduceOp::Sum)?.equal(&data));
    assert!(group.broadcast(&data, 0)?.equal(&data));
    assert!(group.all_gather(&data)?[0].equal(&data));
    assert!(group.reduce_scatter(&[data.shallow_clone()], ReduceOp::Sum)?.equal(&data));
    group.barrier()?;
    group.shutdown()?;
    assert!(group.barrier().is_err());
    Ok(())
}
