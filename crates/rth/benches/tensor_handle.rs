//! Compare the public Tensor API with direct calls to the same FFI functions.

use rth::{Cuda, Device, Kind, Tensor};
use rth_sys::c_generated::{atg__foreach_neg_, atg_alias, atg_cat, atg_split};
use rth_sys::{CTensor, at_free, take_last_error};
use std::hint::black_box;
use std::time::Instant;

const SAMPLES: usize = 9;
const TARGET_SAMPLE_NS: u128 = 20_000_000;

fn check_error() {
    if let Some(error) = take_last_error() {
        panic!("{error}");
    }
}

fn direct_alias(input: &Tensor) -> Tensor {
    let mut output = std::ptr::null_mut();
    // The input owns its native wrapper, and the bridge returns an owned output.
    unsafe { atg_alias(&mut output, input.as_ptr().cast_mut()) };
    check_error();
    unsafe { Tensor::from_ptr(output) }
}

fn direct_cat(inputs: &[Tensor]) -> Tensor {
    // The previous generated path allocated a single pointer list per call.
    let pointers: Vec<_> = inputs.iter().map(|t| t.as_ptr().cast_mut()).collect();
    let mut output = std::ptr::null_mut();
    let len = i32::try_from(pointers.len()).unwrap();
    unsafe { atg_cat(&mut output, pointers.as_ptr(), len, 0) };
    check_error();
    unsafe { Tensor::from_ptr(output) }
}

fn direct_split(input: &Tensor) -> Vec<Tensor> {
    let list = unsafe { atg_split(input.as_ptr().cast_mut(), 1, 0) };
    check_error();
    // Reproduce the previous generated path's one-pass result collection.
    let mut outputs = Vec::new();
    let mut cursor = list;
    unsafe {
        while !(*cursor).is_null() {
            outputs.push(Tensor::from_ptr(*cursor));
            cursor = cursor.add(1);
        }
        libc::free(list.cast());
    }
    outputs
}

fn direct_alias_raw(input: &Tensor) -> DirectTensor {
    let mut output = std::ptr::null_mut();
    unsafe { atg_alias(&mut output, input.as_ptr().cast_mut()) };
    check_error();
    DirectTensor(output)
}

struct DirectTensor(*mut CTensor);

impl Drop for DirectTensor {
    fn drop(&mut self) {
        unsafe { at_free(self.0) };
        check_error();
    }
}

fn sample<T>(mut operation: impl FnMut() -> T, iterations: usize) -> u128 {
    let start = Instant::now();
    for _ in 0..iterations {
        drop(black_box(operation()));
    }
    start.elapsed().as_nanos()
}

fn compare<A, B>(name: &str, mut baseline: impl FnMut() -> A, mut wrapped: impl FnMut() -> B) {
    sample(&mut baseline, 256);
    sample(&mut wrapped, 256);
    let mut iterations = 256;
    while sample(&mut baseline, iterations) < TARGET_SAMPLE_NS {
        iterations *= 2;
    }
    let mut before = [0; SAMPLES];
    let mut after = [0; SAMPLES];
    for index in 0..SAMPLES {
        if index % 2 == 0 {
            before[index] = sample(&mut baseline, iterations);
            after[index] = sample(&mut wrapped, iterations);
        } else {
            after[index] = sample(&mut wrapped, iterations);
            before[index] = sample(&mut baseline, iterations);
        }
    }
    before.sort_unstable();
    after.sort_unstable();
    let direct = before[SAMPLES / 2] as f64 / iterations as f64;
    let wrapped = after[SAMPLES / 2] as f64 / iterations as f64;
    eprintln!(
        "{name:<23} {direct:>12.1} {wrapped:>12.1} {:>+10.1}% {iterations:>12}",
        (wrapped / direct - 1.0) * 100.0
    );
}

fn bench_tensor_api() {
    let input = Tensor::zeros([1], (Kind::Float, Device::Cpu));
    eprintln!(
        "{:<23} {:>12} {:>12} {:>11} {:>12}",
        "operation", "direct ns/op", "rth ns/op", "change", "iterations"
    );
    compare(
        "alias (raw drop)",
        || direct_alias_raw(black_box(&input)),
        || black_box(&input).alias(),
    );
    compare("alias (same drop)", || direct_alias(black_box(&input)), || black_box(&input).alias());
    for n in [4, 32, 128] {
        let inputs: Vec<_> = (0..n).map(|_| input.shallow_clone()).collect();
        assert!(direct_cat(&inputs).equal(&Tensor::cat(&inputs, 0)));
        compare(
            &format!("cat ({n} inputs)"),
            || direct_cat(black_box(&inputs)),
            || Tensor::cat(black_box(&inputs), 0),
        );
        let input = Tensor::zeros([n], (Kind::Float, Device::Cpu));
        let direct = direct_split(&input);
        let wrapped = input.split(1, 0);
        assert_eq!(direct.len(), wrapped.len());
        assert!(direct.iter().zip(&wrapped).all(|(a, b)| a.equal(b)));
        drop((direct, wrapped));
        compare(
            &format!("split ({n} outputs)"),
            || direct_split(black_box(&input)),
            || black_box(&input).split(1, 0),
        );
    }
}

fn direct_foreach_neg(pointers: &[*mut CTensor]) {
    let len = i32::try_from(pointers.len()).unwrap();
    // The caller keeps all the owning tensors alive for the entire measurement.
    unsafe { atg__foreach_neg_(pointers.as_ptr(), len) };
    check_error();
}

fn foreach_sample(operation: &mut dyn FnMut(), iterations: usize, device: Device) -> u128 {
    let synchronize = || {
        if let Device::Cuda(index) = device {
            Cuda::synchronize(index as i64);
        }
    };
    synchronize();
    let start = Instant::now();
    for _ in 0..iterations {
        operation();
    }
    synchronize();
    start.elapsed().as_nanos()
}

fn bench_foreach(device: Device, count: usize, side: i64) {
    let options = (Kind::Float, device);
    let mut matrices: Vec<_> = (0..count).map(|_| Tensor::ones([side, side], options)).collect();
    let mut eager: Vec<_> = (0..count).map(|_| Tensor::ones([side, side], options)).collect();
    let pointers: Vec<_> = matrices.iter().map(|tensor| tensor.as_ptr().cast_mut()).collect();

    Tensor::f_internal_foreach_neg_(&mut matrices).unwrap();
    for matrix in &mut eager {
        let _ = matrix.neg_();
    }
    let expected = Tensor::full([side, side], -1., options);
    assert!(matrices[0].equal(&expected) && eager[0].equal(&expected));
    direct_foreach_neg(&pointers);
    assert!(matrices[0].equal(&Tensor::ones([side, side], options)));

    let mut cached = || direct_foreach_neg(black_box(&pointers));
    let direct_matrices: Vec<_> = matrices.iter().map(Tensor::shallow_clone).collect();
    let mut direct = || {
        let pointers: Vec<_> =
            black_box(&direct_matrices).iter().map(|tensor| tensor.as_ptr().cast_mut()).collect();
        direct_foreach_neg(&pointers);
    };
    let mut wrapped = || Tensor::f_internal_foreach_neg_(black_box(&mut matrices)).unwrap();
    let mut individual = || {
        for matrix in black_box(&mut eager) {
            drop(black_box(matrix.neg_()));
        }
    };
    let mut cases: [&mut dyn FnMut(); 4] =
        [&mut cached, &mut direct, &mut wrapped, &mut individual];
    let mut medians = [0.; 4];
    let mut samples = [[0.; SAMPLES]; 4];
    let mut iterations = [8; 4];
    for (index, operation) in cases.iter_mut().enumerate() {
        foreach_sample(*operation, 8, device);
        while foreach_sample(*operation, iterations[index], device) < TARGET_SAMPLE_NS {
            iterations[index] *= 2;
        }
    }
    // Rotate the first case on each round to spread the effect of warmup and clock drift.
    for round in 0..SAMPLES {
        for offset in 0..cases.len() {
            let index = (round + offset) % cases.len();
            let nanos = foreach_sample(cases[index], iterations[index], device);
            samples[index][round] = nanos as f64 / iterations[index] as f64 / 1_000.;
        }
    }
    for (slot, values) in medians.iter_mut().zip(&mut samples) {
        values.sort_by(f64::total_cmp);
        *slot = values[SAMPLES / 2];
    }
    let [cached, direct, wrapped, individual] = medians;
    eprintln!(
        "{device:?},{side},{count},{cached:.3},{direct:.3},{wrapped:.3},{individual:.3},{:+.2},{:.2}",
        (wrapped / direct - 1.) * 100.,
        individual / wrapped
    );
}

fn main() {
    rth::set_num_threads(1);
    let foreach_only = std::env::var_os("RTH_BENCH_FOREACH_ONLY").is_some();
    if !foreach_only {
        bench_tensor_api();
    }
    eprintln!("foreach_neg_ on independent contiguous FP32 matrices; medians in us/batch");
    eprintln!(
        "device,side,count,cached_ffi,direct_ffi,rth_foreach,eager,rth_vs_direct_pct,eager_vs_foreach_ratio"
    );
    let devices =
        std::iter::once(Device::Cpu).chain(Cuda::is_available().then_some(Device::Cuda(0)));
    for device in devices {
        for side in [4, 16] {
            for count in [64, 256, 1024] {
                bench_foreach(device, count, side);
            }
        }
    }
}
