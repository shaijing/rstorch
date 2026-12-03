use rth::profiler::{Profiler, ProfilerActivity};
use rth::{Cuda, Device, Kind, Tensor};

#[test]
fn kineto_trace_records_operators_and_user_regions() -> anyhow::Result<()> {
    use std::error::Error;

    let err = Profiler::start(&[]).err().unwrap();
    assert!(err.to_string().contains("start Kineto profiler"));
    assert!(err.source().is_some_and(|source| source.is::<rth::RthError>()));
    let cpu = [ProfilerActivity::Cpu];
    let profiler = Profiler::start(&cpu)?;
    assert!(Profiler::start(&cpu).is_err());
    let unwind = std::panic::catch_unwind(move || {
        let _region = profiler.record_function("unwinding").unwrap();
        std::panic::resume_unwind(Box::new(()));
    });
    assert!(unwind.is_err());

    let cpu_events = capture_trace(&cpu)?;
    assert!(cpu_events.iter().any(|e| e["name"] == "aten::matmul" && e["cat"] == "cpu_op"));
    assert!(cpu_events.iter().any(|e| e["name"] == "rth_forward" && e["cat"] == "user_annotation"));
    if Cuda::is_available() {
        let cuda_events = capture_trace(&[ProfilerActivity::Cpu, ProfilerActivity::Cuda])?;
        assert!(cuda_events.iter().any(|e| e["cat"] == "kernel"));
    } else {
        assert!(Profiler::start(&[ProfilerActivity::Cuda]).is_err());
    }
    Ok(())
}

fn capture_trace(activities: &[ProfilerActivity]) -> anyhow::Result<Vec<serde_json::Value>> {
    let profiler = Profiler::start(activities)?;
    {
        let name = String::from("rth_forward");
        let region = profiler.record_function(&name)?;
        drop(name);
        let input = Tensor::ones([16, 16], (Kind::Float, Device::Cpu));
        let _output = input.matmul(&input);
        if activities.contains(&ProfilerActivity::Cuda) {
            let input = input.to_device(Device::Cuda(0));
            let _output = &input + &input;
            Cuda::synchronize(0);
        }
        drop(region);
    }
    let mut trace = profiler.stop()?;
    let directory = tempfile::tempdir()?;
    let path = directory.path().join("trace.json");
    assert!(trace.export_chrome_trace(directory.path()).is_err());
    let missing = directory.path().join("missing/trace.json");
    let err = trace.export_chrome_trace(&missing).unwrap_err();
    assert!(err.to_string().contains(&missing.display().to_string()));
    std::fs::write(&path, "previous trace")?;
    trace.export_chrome_trace(&path)?;
    assert!(trace.export_chrome_trace(&path).is_err());
    let mut json: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    match json["traceEvents"].take() {
        serde_json::Value::Array(events) => Ok(events),
        _ => anyhow::bail!("Chrome trace has no traceEvents array"),
    }
}
