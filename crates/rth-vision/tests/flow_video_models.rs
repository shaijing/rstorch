use rth::{
    nn::{self, ModuleT},
    Device, Kind, Tensor,
};
use rth_vision::models::{optical_flow, video};

fn data<const N: usize>(shape: [i64; N], seed: i64, device: Device) -> Tensor {
    ((Tensor::arange(shape.iter().product::<i64>(), (Kind::Int64, device)) * 29 + seed)
        .remainder(251)
        .to_kind(Kind::Float)
        / 125.0
        - 1.0)
        .reshape(shape.as_slice())
}

// Fixture values come from torchvision 0.28.0 using the values assigned here.
fn deterministic_weights(store: &nn::VarStore) -> (usize, usize, u64) {
    rth::no_grad(|| {
        let mut result = (0, 0, 0);
        for (name, mut p) in store.variables() {
            let hash = name
                .bytes()
                .enumerate()
                .map(|(i, byte)| (i + 1) * usize::from(byte))
                .sum::<usize>()
                % 104729;
            let count = p.numel();
            let shape = p.size();
            result.0 += 1;
            result.1 += count;
            result.2 += hash as u64 * count as u64;
            if !p.is_floating_point() {
                continue;
            }
            let base = (Tensor::arange(count as i64, (Kind::Int64, p.device())) * 173
                + hash as i64)
                .remainder(257)
                .to_kind(Kind::Float)
                / 128.0
                - 1.0;
            let value =
                if name.ends_with("running_var") || name.ends_with(".weight") && p.dim() == 1 {
                    base * 0.08 + 1.0
                } else if p.dim() >= 2 {
                    base * (0.9 / (count as f64 / shape[0] as f64).sqrt())
                } else {
                    base * 0.08
                };
            p.copy_(&value.reshape(shape.as_slice()));
        }
        result
    })
}

fn close(actual: &[f32], expected: &[f32], name: &str, tolerance: f32) {
    assert_eq!(actual.len(), expected.len());
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= tolerance,
            "{name} value {index}: {actual} rather than {expected}"
        );
    }
}

fn check_logits(
    name: &str,
    store: &nn::VarStore,
    model: &impl ModuleT,
    clip: Tensor,
    fingerprint: (usize, usize, u64),
    expected: [f32; 4],
) {
    assert_eq!(deterministic_weights(store), fingerprint, "{name} weight keys");
    let output = rth::no_grad(|| model.forward_t(&clip, false));
    assert_eq!(output.size(), [1, 4]);
    close(
        &Vec::<f32>::try_from(output.to_device(Device::Cpu).flatten(0, -1)).unwrap(),
        &expected,
        name,
        2e-4,
    );
}

#[test]
fn convolutional_video_models_match_torchvision() {
    for (name, build, fingerprint, expected) in [
        (
            "r3d_18",
            video::r3d_18 as fn(&nn::Path<'_>, i64) -> video::VideoResNet,
            (102, 33177924, 810039452248),
            [0.6217571, -0.5066223, 0.0666516, 0.5213784],
        ),
        (
            "mc3_18",
            video::mc3_18,
            (102, 11501892, 282166141528),
            [1.138116, -0.59157807, -0.63744599, 1.3872615],
        ),
        (
            "r2plus1d_18",
            video::r2plus1d_18,
            (187, 31327527, 860262281848),
            [0.549947, -0.4444639, 0.06581108, 0.44909972],
        ),
    ] {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = build(&vs.root(), 4);
        check_logits(
            name,
            &vs,
            &model,
            data([1, 3, 4, 16, 16], 17, Device::Cpu),
            fingerprint,
            expected,
        );
    }
    let vs = nn::VarStore::new(Device::Cpu);
    let model = video::s3d(&vs.root(), 4);
    check_logits(
        "s3d",
        &vs,
        &model,
        data([1, 3, 14, 224, 224], 17, Device::Cpu),
        (387, 7935364, 321231620056),
        [-0.2179101, -0.13884397, 0.36492151, -0.23485345],
    );
}

#[test]
fn video_swin_shifted_windows_match_torchvision() {
    for (name, build, fingerprint, expected) in [
        (
            "swin3d_t",
            video::swin3d_t as fn(&nn::Path<'_>, i64) -> video::VideoSwin,
            (185, 29697514, 1058717997894),
            [0.03880227, 0.89933103, 1.24345064, 0.90841043],
        ),
        (
            "swin3d_s",
            video::swin3d_s,
            (353, 53200090, 1942913836550),
            [0.13920096, 0.97426689, 1.12189674, 0.69369215],
        ),
        (
            "swin3d_b",
            video::swin3d_b,
            (353, 91331020, 3193254824700),
            [-0.42641562, -0.07309874, -0.41734537, 0.26780653],
        ),
    ] {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = build(&vs.root(), 4);
        check_logits(
            name,
            &vs,
            &model,
            data([1, 3, 5, 32, 36], 17, Device::Cpu),
            fingerprint,
            expected,
        );
    }
}

#[test]
fn video_mvit_pooled_and_relative_attention_matches_torchvision() {
    for (variant, fingerprint, expected) in [
        (
            video::MvitVariant::V1B,
            (313, 36010564, 938915102588),
            [-1.094465, -0.27415898, -0.13244322, -0.53795463],
        ),
        (
            video::MvitVariant::V2S,
            (397, 34117252, 888022789340),
            [-0.53944069, -0.26631647, -0.78598666, -1.5144498],
        ),
    ] {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = video::Mvit::new(&vs.root(), 4, variant, [2, 32, 32]);
        check_logits(
            "mvit",
            &vs,
            &model,
            data([1, 3, 2, 32, 32], 17, Device::Cpu),
            fingerprint,
            expected,
        );
    }
}

#[test]
fn raft_updates_flow_like_torchvision() {
    for (small, fingerprint, means, expected) in [
        (
            true,
            (106, 990162, 37496466956),
            [-0.25105596, -0.49914989],
            [
                [
                    -0.23295793,
                    -0.07804669,
                    -0.05970307,
                    -0.16863251,
                    -0.31470302,
                    -0.68264258,
                    -0.58787537,
                ],
                [
                    -0.52883458,
                    -0.15709528,
                    -0.06548201,
                    -0.3090744,
                    -0.63260782,
                    -1.46331787,
                    -1.26068115,
                ],
            ],
        ),
        (
            false,
            (154, 5260416, 172859435880),
            [-0.26860878, -0.4608047],
            [
                [
                    -0.00629736,
                    0.01106153,
                    -0.01417481,
                    0.0115864,
                    -0.23232643,
                    -0.65226841,
                    -0.21260262,
                ],
                [
                    -0.0302798,
                    -0.02334804,
                    -0.06881376,
                    0.02859744,
                    -0.41188169,
                    -1.0657388,
                    -0.37249422,
                ],
            ],
        ),
    ] {
        let vs = nn::VarStore::new(Device::Cpu);
        let model = if small {
            optical_flow::raft_small(&vs.root())
        } else {
            optical_flow::raft_large(&vs.root())
        };
        assert_eq!(deterministic_weights(&vs), fingerprint);
        let first = data([1, 3, 128, 136], 17, Device::Cpu).set_requires_grad(true);
        let second = data([1, 3, 128, 136], 57, Device::Cpu);
        let flow = model.forward_t(&first, &second, 2, false).unwrap();
        assert_eq!(flow.len(), 2);
        let index = Tensor::from_slice(&[0i64, 15, 4095, 17407, 17408, 22790, 34815]);
        for (step, prediction) in flow.iter().enumerate() {
            assert_eq!(prediction.size(), [1, 2, 128, 136]);
            close(
                &[prediction.mean(None).double_value(&[]) as f32],
                &means[step..=step],
                "RAFT mean",
                3e-5,
            );
            let samples = prediction.flatten(0, -1).index_select(0, &index);
            close(&Vec::<f32>::try_from(samples).unwrap(), &expected[step], "RAFT flow", 3e-5);
        }
        flow[1].abs().mean(None).backward();
        let grad = first.grad();
        assert!(grad.defined() && grad.isfinite().all().int64_value(&[]) != 0);
        assert!(grad.abs().sum(None).double_value(&[]) > 0.0);
        assert!(model
            .forward_t(&first.narrow(3, 0, 130), &second.narrow(3, 0, 130), 1, false)
            .is_err());
    }
}

#[test]
fn video_and_flow_preserve_cuda_device_when_available() {
    if !rth::Cuda::is_available() {
        return;
    }
    let device = Device::Cuda(0);
    {
        let vs = nn::VarStore::new(device);
        let model = video::r2plus1d_18(&vs.root(), 4);
        check_logits(
            "r2plus1d_18 cuda",
            &vs,
            &model,
            data([1, 3, 4, 16, 16], 17, device),
            (187, 31327527, 860262281848),
            [0.549947, -0.4444639, 0.06581108, 0.44909972],
        );
    }
    let mut vs = nn::VarStore::new(device);
    let model = optical_flow::raft_small(&vs.root());
    assert_eq!(deterministic_weights(&vs), (106, 990162, 37496466956));
    let one = data([1, 3, 128, 136], 17, device);
    let two = data([1, 3, 128, 136], 57, device);
    let flows = rth::no_grad(|| model.forward_t(&one, &two, 2, false)).unwrap();
    assert_eq!(flows[1].device(), device);
    close(&[flows[1].mean(None).double_value(&[]) as f32], &[-0.49914989], "RAFT CUDA", 3e-5);
    vs.half();
    let flows = rth::no_grad(|| {
        model.forward_t(&one.to_kind(Kind::Half), &two.to_kind(Kind::Half), 2, false)
    })
    .unwrap();
    assert_eq!(flows[1].kind(), Kind::Half);
    assert!(flows[1].isfinite().all().int64_value(&[]) != 0);
    assert!(model.forward_t(&one, &two, 1, false).is_err());
}
