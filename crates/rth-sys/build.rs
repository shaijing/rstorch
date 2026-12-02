use cc::compile_commands::{json_compilation_database, CompileCommandCollector};
use std::{env, fs, path::PathBuf, sync::Arc};
use rth_gen_declarations::LIBTORCH;
use rth_sys_build::{cpp_build, has_library, link, Builder};

const CPP_SOURCES: &[&str] = &[
    "cpp/torch/amp/autocast.cpp",
    "cpp/torch/amp/unscale.cpp",
    "cpp/torch/autograd/grad.cpp",
    "cpp/torch/autograd/function.cpp",
    "cpp/torch/autograd/saved_hooks.cpp",
    "cpp/torch/autograd/transforms.cpp",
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
    "cpp/torch/nn/linear_cross_entropy.cpp",
    "cpp/torch/nn/quantization.cpp",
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
    println!("cargo:rerun-if-env-changed=RTH_COMPILE_COMMANDS");
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").expect("Cargo sets OUT_DIR"));
    rth_gen::generate_sys(LIBTORCH.declarations, &out_dir)
        .map_err(|err| format!("generate LibTorch bindings: {err}"))?;
    if cfg!(feature = "doc-only") {
        return Ok(());
    }

    let python_extension = cfg!(feature = "python-extension");
    let libtorch = Builder::new(LIBTORCH).auto().python_extension(python_extension).build()?;
    let installation = libtorch.installation.as_ref().ok_or("missing LibTorch installation")?;
    println!("cargo:rerun-if-changed=cpp");
    let mut build = cpp_build(installation);
    // PyTorch's functorch headers depend on nlohmann/json, which the wheel omits.
    build
        .include("cpp")
        .include("cpp/third_party")
        .files(CPP_SOURCES)
        .files(rth_gen::cpp_sources(&out_dir));
    if python_extension {
        build.file("cpp/torch/python/torch_python.cpp");
    }
    if let Some(path) = env::var_os("RTH_COMPILE_COMMANDS").map(PathBuf::from) {
        let (collector, commands) = CompileCommandCollector::new();
        build.message_logger(Some(Arc::new(collector)));
        build.compile("rth");
        fs::write(&path, json_compilation_database(commands).to_string()).map_err(|err| {
            format!("write the C++ compilation database to {}: {err}", path.display())
        })?;
    } else {
        build.compile("rth");
    }

    println!("cargo:rustc-link-lib=static=rth");
    for name in ["torch_cuda", "torch_cuda_cu", "torch_cuda_cpp", "torch_hip"] {
        if has_library(installation, name) {
            link(installation, name);
        }
    }
    if python_extension {
        link(installation, "torch_python");
    }
    if installation.static_link {
        for name in STATIC_DEPENDENCIES {
            link(installation, name);
        }
    }
    for name in ["torch_cpu", "torch", "c10"] {
        link(installation, name);
    }
    if has_library(installation, "torch_hip") {
        link(installation, "c10_hip");
    }

    let target = env::var("TARGET")?;
    if !target.contains("msvc") && !target.contains("apple") {
        println!("cargo:rustc-link-lib=gomp");
    }
    Ok(())
}
