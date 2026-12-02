use cc::compile_commands::{json_compilation_database, CompileCommandCollector};
use rth_gen_declarations::{build_release, LibTorchInstallation};
use rth_sys_build::{cpp_build, has_library, link, Builder};
use std::{
    env, fs,
    path::{Path, PathBuf},
    sync::Arc,
};

const CPP_SOURCES: &[&str] = &[
    "cpp/torch/amp/autocast.cpp",
    "cpp/torch/amp/unscale.cpp",
    "cpp/torch/autograd/grad.cpp",
    "cpp/torch/autograd/function.cpp",
    "cpp/torch/autograd/saved_hooks.cpp",
    "cpp/torch/autograd/transforms.cpp",
    "cpp/torch/backends/context.cpp",
    "cpp/torch/backends/accelerator.cpp",
    "cpp/torch/backends/policy.cpp",
    "cpp/torch/cuda/context.cpp",
    "cpp/torch/cuda/runtime.cpp",
    "cpp/torch/cuda/event.cpp",
    "cpp/torch/cuda/stream.cpp",
    "cpp/torch/device.cpp",
    "cpp/torch/distributed.cpp",
    "cpp/torch/error.cpp",
    "cpp/torch/interop.cpp",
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
    let release = build_release()?;
    rth_gen::generate_sys(release.declarations, &out_dir)
        .map_err(|err| format!("generate LibTorch bindings: {err}"))?;
    if cfg!(feature = "doc-only") {
        return Ok(());
    }

    let python_extension = cfg!(feature = "python-extension");
    let libtorch = Builder::new(release).auto().python_extension(python_extension).build()?;
    let installation = libtorch.installation.as_ref().ok_or("missing LibTorch installation")?;
    println!("cargo:rerun-if-changed=cpp");
    let mut build = cpp_build(installation);
    // PyTorch's functorch headers depend on nlohmann/json, which the wheel omits.
    build
        .include("cpp")
        .include("cpp/third_party")
        .files(CPP_SOURCES)
        .files(rth_gen::cpp_sources(&out_dir));
    println!("cargo:rerun-if-env-changed=RTH_DISABLE_GLOO");
    println!("cargo:rerun-if-env-changed=RTH_DISABLE_NCCL");
    println!("cargo:rerun-if-env-changed=RTH_NCCL_INCLUDE_DIR");
    if env::var_os("RTH_DISABLE_GLOO").is_none() {
        build.define("USE_C10D_GLOO", None);
    }
    let cuda_runtime =
        if has_library(installation, "torch_cuda") && has_library(installation, "c10_cuda") {
            let headers = cuda_headers(installation)?;
            if let Some(headers) = &headers {
                build.includes(headers).define("RTH_CUDA_RUNTIME", None);
                if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
                    && env::var_os("RTH_DISABLE_NCCL").is_none()
                {
                    let packaged = installation
                        .libtorch_lib_dir
                        .ancestors()
                        .nth(2)
                        .map(|dir| dir.join("nvidia/nccl/include"));
                    let configured = env::var_os("RTH_NCCL_INCLUDE_DIR").map(PathBuf::from);
                    if let Some(path) = configured
                        .into_iter()
                        .chain(packaged)
                        .chain(headers.iter().cloned())
                        .chain([PathBuf::from("/usr/include")])
                        .find(|path| path.join("nccl.h").is_file())
                    {
                        build.include(path).define("USE_C10D_NCCL", None);
                    }
                }
            }
            headers.is_some()
        } else {
            false
        };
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
    if cuda_runtime {
        link(installation, "c10_cuda");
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

fn cuda_headers(installation: &LibTorchInstallation) -> std::io::Result<Option<Vec<PathBuf>>> {
    for key in ["RTH_CUDA_INCLUDE_DIR", "CUDA_HOME", "CUDA_PATH"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    let complete = |paths: &[PathBuf]| {
        [
            "cuda_runtime_api.h",
            "crt/host_config.h",
            "nv/target",
            "cusparse.h",
            "cublas_v2.h",
            "cublasLt.h",
            "cusolverDn.h",
        ]
        .iter()
        .all(|file| paths.iter().any(|path| path.join(file).is_file()))
    };
    if let Some(paths) = env::var_os("RTH_CUDA_INCLUDE_DIR") {
        let mut paths: Vec<_> = env::split_paths(&paths).collect();
        let cccl: Vec<_> = paths.iter().map(|path| path.join("cccl")).collect();
        paths.extend(cccl);
        return if complete(&paths) {
            Ok(Some(paths))
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "RTH_CUDA_INCLUDE_DIR does not contain the complete CUDA headers",
            ))
        };
    }
    if complete(&installation.libtorch_include_dirs) {
        return Ok(Some(installation.libtorch_include_dirs.clone()));
    }
    let mut includes = Vec::new();
    let packaged = installation.libtorch_lib_dir.ancestors().nth(2);
    if let Some(packaged) = packaged {
        if let Ok(entries) = fs::read_dir(packaged.join("nvidia")) {
            includes.extend(
                entries
                    .filter_map(|entry| entry.ok())
                    .map(|entry| entry.path().join("include"))
                    .filter(|path| path.is_dir()),
            );
            includes.sort_by_key(|path| (!path.join("cuda_runtime_api.h").is_file(), path.clone()));
        }
        includes.push(packaged.join("triton/backends/nvidia/include"));
        if complete(&includes) {
            return Ok(Some(includes));
        }
    }
    for root in ["CUDA_HOME", "CUDA_PATH"]
        .into_iter()
        .filter_map(env::var_os)
        .map(PathBuf::from)
        .chain([Path::new("/usr/local/cuda").to_owned()])
    {
        let include = root.join("include");
        let mut paths = includes.clone();
        paths.extend([include.join("cccl"), include.clone()]);
        if complete(&paths) {
            return Ok(Some(paths));
        }
    }
    println!("cargo:warning=CUDA headers unavailable; graph, allocator statistics and device properties are disabled");
    Ok(None)
}
