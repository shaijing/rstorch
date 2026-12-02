use rth::amp::{autocast_with, AutocastOptions};
use rth::{Device, Kind, Tensor};

#[test]
fn cpu_autocast_restores_nested_state() -> rth::Result<()> {
    let input = Tensor::ones([4, 4], (Kind::Float, Device::Cpu));
    let matmul_kind = || input.matmul(&input).kind();
    let half = AutocastOptions { dtype: Some(Kind::Half), ..Default::default() };
    let disabled = AutocastOptions { enabled: false, cache_enabled: Some(false), ..half };

    assert_eq!(matmul_kind(), Kind::Float);
    autocast_with(Device::Cpu, AutocastOptions::default(), || -> rth::Result<()> {
        assert_eq!(matmul_kind(), Kind::BFloat16);
        assert_eq!(autocast_with(Device::Cpu, half, matmul_kind)?, Kind::Half);
        assert_eq!(autocast_with(Device::Cpu, disabled, matmul_kind)?, Kind::Float);
        assert_eq!(matmul_kind(), Kind::BFloat16);
        Ok(())
    })??;
    assert_eq!(matmul_kind(), Kind::Float);
    Ok(())
}

#[test]
fn cpu_autocast_restores_state_after_unwind() -> rth::Result<()> {
    let half = AutocastOptions { dtype: Some(Kind::Half), ..Default::default() };
    let result =
        std::panic::catch_unwind(|| autocast_with(Device::Cpu, half, || panic!("forward failed")));
    assert!(result.is_err());

    let input = Tensor::ones([4, 4], (Kind::Float, Device::Cpu));
    assert_eq!(input.matmul(&input).kind(), Kind::Float);
    let kind =
        autocast_with(Device::Cpu, AutocastOptions::default(), || input.matmul(&input).kind())?;
    assert_eq!(kind, Kind::BFloat16);
    Ok(())
}

#[test]
fn autocast_rejects_unsupported_device_and_dtype() {
    let unsupported_dtype = AutocastOptions { dtype: Some(Kind::Float), ..Default::default() };
    let called = std::cell::Cell::new(false);
    let forward = || called.set(true);
    let error = autocast_with(Device::Cpu, unsupported_dtype, forward).unwrap_err();
    assert!(error.to_string().contains("Half or BFloat16"));
    let error = autocast_with(Device::Vulkan, AutocastOptions::default(), forward).unwrap_err();
    assert!(error.to_string().contains("autocast is unavailable"));
    assert!(!called.get());
}

#[cfg(test)]
#[cfg(feature = "cuda-tests")]
mod tests {
    use super::{autocast_with, AutocastOptions};
    use rth::{autocast, Device, Kind, Tensor};

    #[test]
    fn autocast_narrows_type() {
        let device = Device::Cuda(0);

        let linear = Tensor::rand([10, 10], (Kind::Float, device));
        let input = Tensor::rand([10], (Kind::Float, device));

        autocast(true, || {
            let output1 = autocast(false, || linear.matmul(&input));
            assert_eq!(output1.kind(), Kind::Float);
            let output2 = linear.matmul(&output1);
            assert_eq!(output2.kind(), Kind::Half);
            let output3 = autocast(false, || linear.matmul(&output1));
            assert_eq!(output3.kind(), Kind::Float);
        });
    }

    #[test]
    fn cuda_autocast_is_independent_of_cpu() -> rth::Result<()> {
        let device = Device::Cuda(0);
        let gpu = Tensor::ones([4, 4], (Kind::Float, device));
        let cpu = Tensor::ones([4, 4], (Kind::Float, Device::Cpu));
        let half = AutocastOptions { dtype: Some(Kind::Half), ..Default::default() };

        autocast_with(Device::Cpu, AutocastOptions::default(), || -> rth::Result<()> {
            autocast_with(device, half, || {
                assert_eq!(gpu.matmul(&gpu).kind(), Kind::Half);
                assert_eq!(cpu.matmul(&cpu).kind(), Kind::BFloat16);
            })?;
            assert_eq!(gpu.matmul(&gpu).kind(), Kind::Float);
            assert_eq!(cpu.matmul(&cpu).kind(), Kind::BFloat16);
            Ok(())
        })??;
        Ok(())
    }
}
