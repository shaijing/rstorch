use std::{env, path::PathBuf};
use torch_sys_build::LibTorch;

const TORCH_VERSION: &str = "2.13.0";
const CPP_SOURCES: &[&str] = &[
    "cpp/torch/amp/autocast.cpp",
    "cpp/torch/amp/unscale.cpp",
    "cpp/torch/autograd/grad.cpp",
    "cpp/torch/backends/context.cpp",
    "cpp/torch/cuda/context.cpp",
    "cpp/torch/cuda/event.cpp",
    "cpp/torch/cuda/stream.cpp",
    "cpp/torch/device.cpp",
    "cpp/torch/error.cpp",
    "cpp/torch/jit/graph_executor.cpp",
    "cpp/torch/jit/ivalue.cpp",
    "cpp/torch/jit/module.cpp",
    "cpp/torch/jit/tracer.cpp",
    "cpp/torch/optim/optimizer.cpp",
    "cpp/torch/parallel.cpp",
    "cpp/torch/random/generator.cpp",
    "cpp/torch/scalar.cpp",
    "cpp/torch/serialize/archive.cpp",
    "cpp/torch/storage.cpp",
    "cpp/torch/tensor.cpp",
    "cpp/vision/image.cpp",
];
const STATIC_DEPENDENCIES: &[&str] = &[
    "asmjit",
    "clog",
    "cpuinfo",
    "dnnl",
    "dnnl_graph",
    "fbgemm",
    "gloo",
    "kineto",
    "nnpack",
    "onnx",
    "onnx_proto",
    "protobuf",
    "pthreadpool",
    "pytorch_qnnpack",
    "sleef",
    "tensorpipe",
    "tensorpipe_uv",
    "XNNPACK",
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    tch_gen::generate_sys(tch_gen_declarations::DECLARATIONS, &out_dir)
        .map_err(|err| format!("generate LibTorch bindings: {err}"))?;
    if cfg!(feature = "doc-only") {
        return Ok(());
    }

    let python_extension = cfg!(feature = "python-extension");
    let libtorch = LibTorch::discover(TORCH_VERSION, python_extension)?;
    println!("cargo:rerun-if-changed=cpp");
    let mut build = libtorch.cpp_build();
    build.include("cpp").files(CPP_SOURCES).files(tch_gen::cpp_sources(&out_dir));
    if python_extension {
        build.file("cpp/torch/python/torch_python.cpp");
    }
    build.compile("tch");

    println!("cargo:rustc-link-lib=static=tch");
    for name in ["torch_cuda", "torch_cuda_cu", "torch_cuda_cpp", "torch_hip"] {
        if libtorch.has_library(name) {
            libtorch.link(name);
        }
    }
    if python_extension {
        libtorch.link("torch_python");
    }
    if libtorch.is_static() {
        for name in STATIC_DEPENDENCIES {
            libtorch.link(name);
        }
    }
    for name in ["torch_cpu", "torch", "c10"] {
        libtorch.link(name);
    }
    if libtorch.has_library("torch_hip") {
        libtorch.link("c10_hip");
    }

    let target = env::var("TARGET")?;
    if !target.contains("msvc") && !target.contains("apple") {
        println!("cargo:rustc-link-lib=gomp");
    }
    Ok(())
}
