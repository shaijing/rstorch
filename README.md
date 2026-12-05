<h1 align="center">
  <img src="assets/rstorch.svg" alt="RsTorch" width="292" height="88">
</h1>

Rust bindings for LibTorch, the C++ API of PyTorch. Import the main Rust library
as `rth`. To build the API documentation locally, run
`cargo doc --locked -p rth --no-deps`.

[Changelog](CHANGELOG.md)

The original code generation rules for the C API on top of LibTorch come from
[ocaml-torch](https://github.com/LaurentMazare/ocaml-torch).

## Workspace layout

- `crates/rth` contains the Rust API, integration tests, and examples. See the
  [PyTorch frontend map](crates/rth/FRONTEND.md) for module locations and coverage gaps.
- `crates/rth-vision` contains computer vision models, datasets, and image utilities
  corresponding to torchvision. Add `rth-vision` as a dependency and import its
  modules through `rth_vision`, for example `rth_vision::models::resnet`.
  For conversions formerly provided by the `rth/image` feature, use
  `rth_vision::transforms::functional::pil_to_tensor` with a
  `DynamicImage` and `to_pil_image` with `PilImageMode::Rgb` for byte RGB
  tensors or `PilImageMode::Rgb32F` for unscaled float RGB tensors.
- `crates/rth-sys` contains the LibTorch C++ bridge and Rust FFI declarations.

`rth_vision::datasets::official::OfficialDataset` downloads and extracts
supported public releases into the layout used by the existing loaders.
For example, `OfficialDataset::Cifar10Python.download(root)` prepares the
dataset for `cifar::load_dir(root)`. Use `archive_filenames()` to list the
input files for a release and `prepare(root, archives)` to extract local
copies. CIFAR-100 supports both binary and Python archives, with
`Cifar100::open_python` selecting the Python version explicitly.
For ImageNet 2012, place the authorized archives in the dataset root and
call `imagenet::open`, or use `imagenet::prepare_archives` with a separate
archive directory. The validation split also uses the official Task 1 & 2 devkit.

From the repository root, `cargo test` covers `rth` and `rth-vision` by default.
Run the core example with `cargo run -p rth --example basics`. The
`rth-gen` build dependency owns the LibTorch release registry and generates
bindings in each crate's `OUT_DIR`. Build tooling that only needs release
metadata can depend on `rth-gen` with `default-features = false`.
The binding build uses
`crates/rth-gen/declarations/Declarations-v2.13.0.yaml` by default. Run `just gen`
from the root to inspect all generated files in `target/rth-generated`.
The C++ bridge lives in `torch_api_generated/`, with matching Rust files in
`c_generated/`, `tensor_generated/`, and `tensor_fallible_generated/`.
Each filename describes an alphabetical range of operator names. Leading
underscores are ignored when selecting the range, so `add` and its overloads
are in `a_b`, and `_softmax` is in `s`.
The top-level header and Rust modules include the corresponding files.
To generate from another snapshot, pass its path and an output directory:

```sh
just DECLARATIONS=crates/rth-gen/declarations/Declarations-v2.12.0.yaml GEN_DIR=target/rth-generated-2.12 gen
```

For a standalone subset of generated bindings, pass `--operator-selection` to
`rth-gen` with a YAML manifest:

```yaml
operators:
  aten::add.Tensor: {}
  aten::relu:
    include_all_overloads: false
```

`aten::add.Tensor` selects that dispatcher overload and its expanded Rust
variants. A base name includes all overloads by default. Selected bindings keep
their full-build symbols. Use `--check` in place of the output directory to
verify lowering and print the selection report without creating files.

```sh
cargo run --locked -p rth-gen -- crates/rth-gen/declarations/Declarations-v2.13.0.yaml --check --operator-selection operators.yaml
```

## Getting Started

This crate requires the C++ PyTorch library (libtorch) in version *v2.13.0* to be available on
your system. You can either:

- Use PyTorch from the project's `.venv` (default). Run `uv sync --locked` from the workspace root to create it.
- Install libtorch manually and let the build script know about it via the `LIBTORCH` environment variable.
- Use the system-wide libtorch installation when no virtual environment is available.
- When automatic discovery finds neither a virtual environment nor a system-wide installation,
  the build script can download a pre-built binary version of libtorch by using
  the `download-libtorch` feature. By default a CPU version is used. Set
  `TORCH_CUDA_VERSION=cu130` to request the CUDA 13.0 archive on Linux or
  Windows x86-64. Available builds depend on the LibTorch release and target.

### System-wide Libtorch

On linux platforms, the build script will look for a system-wide libtorch
library in `/usr/lib/libtorch.so`.

### Python PyTorch Install

Cargo uses the Python interpreter in the project's `.venv` without requiring activation.
If that interpreter is absent, Cargo checks the active environment (`VIRTUAL_ENV`).
Set `LIBTORCH` to select a standalone installation, or set
`LIBTORCH_USE_PYTORCH=1` to explicitly select PyTorch, using Python from `PATH`
if neither virtual environment is available.

### CUDA runtime

CUDA graphs, allocator statistics and CUDA device properties use CUDA LibTorch
and compatible CUDA headers. The build looks for headers alongside the Python
wheel and in the CUDA toolkit. Set `RTH_CUDA_INCLUDE_DIR` to a platform-separated
list of include paths to override detection. Use
`rth::Cuda::runtime_is_available()` to check availability at runtime.

### C++ compilation database

Run this recipe to record the C++ compiler invocations for `rth-sys`,
including its generated bindings:

```bash
just compile-commands
```

The recipe writes `target/compile_commands.json`. Point clangd at it with
`--compile-commands-dir=target`. To change the output path and trigger
regeneration, run `just compile-commands /absolute/path/compile_commands.json`.

### Libtorch Manual Install

- Get `libtorch` from the
[PyTorch website download section](https://pytorch.org/get-started/locally/) and extract
the content of the zip file.
- For Linux and macOS users, add the following to your `.bashrc` or equivalent, where `/path/to/libtorch`
is the path to the directory that was created when unzipping the file.
```bash
export LIBTORCH=/path/to/libtorch
```
The header files location can also be specified separately from the shared library via
the following:
```bash
# LIBTORCH_INCLUDE must contain `include` directory.
export LIBTORCH_INCLUDE=/path/to/libtorch/
# LIBTORCH_LIB must contain `lib` directory.
export LIBTORCH_LIB=/path/to/libtorch/
```
- For Windows users, assuming that `X:\path\to\libtorch` is the unzipped libtorch directory.
    - Navigate to Control Panel -> View advanced system settings -> Environment variables.
    - Create the `LIBTORCH` variable and set it to `X:\path\to\libtorch`.
    - Append `X:\path\to\libtorch\lib` to the `Path` variable.

  If you prefer to temporarily set environment variables, in PowerShell you can run
```powershell
$Env:LIBTORCH = "X:\path\to\libtorch"
$Env:Path += ";X:\path\to\libtorch\lib"
```
- You should now be able to run some examples, e.g. `cargo run --example basics`.

### Windows Specific Notes

As per [the pytorch docs](https://pytorch.org/cppdocs/installing.html) the Windows debug and release builds are not ABI-compatible. This could lead to some segfaults if the incorrect version of libtorch is used.

It is recommended to use the MSVC Rust toolchain (e.g. by installing `stable-x86_64-pc-windows-msvc` via rustup) rather than a MinGW based one as PyTorch has compatibilities issues with MinGW.

### Static Linking

When setting environment variable `LIBTORCH_STATIC=1`, `libtorch` is statically
linked rather than using the dynamic libraries. The pre-compiled artifacts don't
seem to include `libtorch.a` by default so this would have to be compiled
manually, e.g. via the following:

```bash
git clone -b v2.13.0 --recurse-submodule https://github.com/pytorch/pytorch.git pytorch-static --depth 1
cd pytorch-static
USE_CUDA=OFF BUILD_SHARED_LIBS=OFF python setup.py build
# export LIBTORCH to point at the build directory in pytorch-static.
```

## Examples

### Basic Tensor Operations

This crate provides a tensor type which wraps PyTorch tensors. Here is a minimal
example of how to perform some tensor operations.

```rust
use rth::Tensor;

fn main() {
    let t = Tensor::from_slice(&[3, 1, 4, 1, 5]);
    let t = t * 2;
    t.print();
}
```

### Training a Model via Gradient Descent

PyTorch provides automatic differentiation for most tensor operations
it supports. This is commonly used to train models using gradient
descent. The optimization is performed over variables which are created
via a `nn::VarStore` by defining their shapes and initializations.

In the example below `my_module` uses two variables `x1` and `x2`
which initial values are 0. The forward pass applied to tensor `xs`
returns `xs * x1 + exp(xs) * x2`.

Once the model has been generated, a `nn::Sgd` optimizer is created.
Then on each step of the training loop:

- The forward pass is applied to a mini-batch of data.
- A loss is computed as the mean square error between the model output and the mini-batch ground truth.
- Finally an optimization step is performed: gradients are computed and variables from the `VarStore` are modified accordingly.


```rust
use rth::nn::{Module, OptimizerConfig};
use rth::{kind, nn, Device, Tensor};

fn my_module(p: nn::Path, dim: i64) -> impl nn::Module {
    let x1 = p.zeros("x1", &[dim]);
    let x2 = p.zeros("x2", &[dim]);
    nn::func(move |xs| xs * &x1 + xs.exp() * &x2)
}

fn gradient_descent() {
    let vs = nn::VarStore::new(Device::Cpu);
    let my_module = my_module(vs.root(), 7);
    let mut opt = nn::Sgd::default().build(&vs, 1e-2).unwrap();
    for _idx in 1..50 {
        // Dummy mini-batches made of zeros.
        let xs = Tensor::zeros(&[7], kind::FLOAT_CPU);
        let ys = Tensor::zeros(&[7], kind::FLOAT_CPU);
        let loss = (my_module.forward(&xs) - ys).pow_tensor_scalar(2).sum(kind::Kind::Float);
        opt.backward_step(&loss);
    }
}
```

### Writing a Simple Neural Network

The `nn` api can be used to create neural network architectures, e.g. the following code defines
a simple model with one hidden layer and trains it on the MNIST dataset using the Adam optimizer.

```rust
use anyhow::Result;
use rth::{nn, nn::Module, nn::OptimizerConfig, Device};

const IMAGE_DIM: i64 = 784;
const HIDDEN_NODES: i64 = 128;
const LABELS: i64 = 10;

fn net(vs: &nn::Path) -> impl Module {
    nn::seq()
        .add(nn::linear(
            vs / "layer1",
            IMAGE_DIM,
            HIDDEN_NODES,
            Default::default(),
        ))
        .add_fn(|xs| xs.relu())
        .add(nn::linear(vs, HIDDEN_NODES, LABELS, Default::default()))
}

pub fn run() -> Result<()> {
    let m = rth_vision::datasets::mnist::load_dir("data")?;
    let vs = nn::VarStore::new(Device::Cpu);
    let net = net(&vs.root());
    let mut opt = nn::Adam::default().build(&vs, 1e-3)?;
    for epoch in 1..200 {
        let loss = net
            .forward(&m.train_images)
            .cross_entropy_for_logits(&m.train_labels);
        opt.backward_step(&loss);
        let test_accuracy = net
            .forward(&m.test_images)
            .accuracy_for_logits(&m.test_labels);
        println!(
            "epoch: {:4} train loss: {:8.5} test acc: {:5.2}%",
            epoch,
            f64::from(&loss),
            100. * f64::from(&test_accuracy),
        );
    }
    Ok(())
}
```

More details on the training loop can be found in the
[detailed tutorial](crates/rth-vision/examples/mnist).

### Using some Pre-Trained Model

The [pretrained-models example](crates/rth-vision/examples/pretrained-models/main.rs)
illustrates how to use some pre-trained computer vision model on an image.
The weights - which have been extracted from the PyTorch implementation - can be
downloaded here [resnet18.ot](https://github.com/LaurentMazare/tch-rs/releases/download/mw/resnet18.ot)
and here [resnet34.ot](https://github.com/LaurentMazare/tch-rs/releases/download/mw/resnet34.ot).

The example can then be run via the following command:
```bash
cargo run -p rth-vision --example pretrained-models -- resnet18.ot tiger.jpg
```
This should print the top 5 imagenet categories for the image. The code for this example is pretty simple.

```rust
    // First the image is loaded and resized to 224x224.
    let image = imagenet::load_image_and_resize(image_file)?;

    // A variable store is created to hold the model parameters.
    let vs = rth::nn::VarStore::new(rth::Device::Cpu);

    // Then the model is built on this variable store, and the weights are loaded.
    let resnet18 = rth_vision::models::resnet::resnet18(&vs.root(), imagenet::CLASS_COUNT);
    vs.load(weight_file)?;

    // Apply the forward pass of the model to get the logits and convert them
    // to probabilities via a softmax.
    let output = resnet18
        .forward_t(&image.unsqueeze(0), /*train=*/ false)
        .softmax(-1);

    // Finally print the top 5 categories and their associated probabilities.
    for (probability, class) in imagenet::top(&output, 5).iter() {
        println!("{:50} {:5.2}%", class, 100.0 * probability)
    }
```
### Importing Pre-Trained Weights from PyTorch Using SafeTensors

`safetensors` is a new simple format by HuggingFace for storing tensors. It does not rely on Python's `pickle` module, and therefore the tensors are not bound to the specific classes and the exact directory structure used when the model is saved. It is also zero-copy, which means that reading the file will require no more memory than the original file.

For more information on `safetensors`, please check out https://github.com/huggingface/safetensors

#### Installing `safetensors`

You can install `safetensors` via the pip manager:

```
pip install safetensors
```

#### Exporting weights in PyTorch

```python
import torchvision
from safetensors import torch as stt

model = torchvision.models.resnet18(pretrained=True)
stt.save_file(model.state_dict(), 'resnet18.safetensors')
```

*Note: the filename of the export must be named with  a `.safetensors` suffix for it to be properly decoded by `rth`.*

#### Importing weights in `rth`

```rust
use anyhow::Result;
use rth::{
	Device,
	Kind,
	nn::VarStore,
	vision::{
		imagenet,
		resnet::resnet18,
	}
};

fn main() -> Result<()> {
	// Create the model and load the pre-trained weights
	let mut vs = VarStore::new(Device::cuda_if_available());
	let model = resnet18(&vs.root(), 1000);
	vs.load("resnet18.safetensors")?;
	
	// Load the image file and resize it to the usual imagenet dimension of 224x224.
	let image = imagenet::load_image_and_resize224("dog.jpg")?
		.to_device(vs.device());

	// Apply the forward pass of the model to get the logits
	let output = image
		.unsqueeze(0)
		.apply_t(&model, false)
		.softmax(-1, Kind::Float);
	
	// Print the top 5 categories for this image.
    for (probability, class) in imagenet::top(&output, 5).iter() {
        println!("{:50} {:5.2}%", class, 100.0 * probability)
    }
    
    Ok(())
}
```

Further examples include:
* A simplified version of
  [char-rnn](https://github.com/LaurentMazare/tch-rs/blob/master/examples/char-rnn)
  illustrating character level language modeling using Recurrent Neural Networks.
* [Neural style transfer](crates/rth-vision/examples/neural-style-transfer)
  uses a pre-trained VGG-16 model to compose an image in the style of another image (pre-trained weights:
  [vgg16.ot](https://github.com/LaurentMazare/tch-rs/releases/download/mw/vgg16.ot)).
* Some [ResNet examples on CIFAR-10](crates/rth-vision/examples/cifar).
* A [tutorial](crates/rth-vision/examples/jit)
  showing how to deploy/run some Python trained models using
  [TorchScript JIT](https://pytorch.org/docs/stable/jit.html).
* Some [Reinforcement Learning](https://github.com/LaurentMazare/tch-rs/blob/master/examples/reinforcement-learning)
  examples using the [OpenAI Gym](https://github.com/openai/gym) environment. This includes a policy gradient
  example as well as an A2C implementation that can run on Atari games.
* A [Transfer Learning Tutorial](crates/rth-vision/examples/transfer-learning)
  shows how to finetune a pre-trained ResNet model on a very small dataset.
* A [simplified version of GPT](https://github.com/LaurentMazare/tch-rs/blob/master/examples/min-gpt)
  similar to minGPT.
* A [Stable Diffusion](https://github.com/LaurentMazare/diffusers-rs)
  implementation following the lines of hugginface's diffusers library.

External material:
* A [tutorial](http://vegapit.com/article/how-to-use-torch-in-rust-with-tch-rs) showing how to use Torch to compute option prices and greeks.
* [tchrs-opencv-webcam-inference](https://github.com/metobom/tchrs-opencv-webcam-inference) uses `rstorch` and `opencv` to run inference
  on a webcam feed for some Python trained model based on mobilenet v3.

## FAQ

### What are the best practices for Python to Rust model translations?

See some details in [this thread](https://github.com/LaurentMazare/tch-rs/issues/549#issuecomment-1296840898).

### How to get this to work on a M1/M2 mac?

Check this [issue](https://github.com/LaurentMazare/tch-rs/issues/488).

### Compilation is slow, rth-sys seems to be rebuilt every time cargo gets run.
See this [issue](https://github.com/LaurentMazare/tch-rs/issues/596), this could
be caused by rust-analyzer not knowing about the proper environment variables
like `LIBTORCH` and `LD_LIBRARY_PATH`.

### Error loading shared libraries. 

If you get an error about not finding some shared libraries when running the generated binaries
(e.g. 
` error while loading shared libraries: libtorch_cpu.so: cannot open shared object file: No such file or directory`).
You can try adding the following to your `.bashrc` where `/path/to/libtorch` is the path to your
libtorch install.
```
# For Linux
export LD_LIBRARY_PATH=/path/to/libtorch/lib:$LD_LIBRARY_PATH
# For macOS
export DYLD_LIBRARY_PATH=/path/to/libtorch/lib:$DYLD_LIBRARY_PATH
```

## License
`rstorch` is distributed under the terms of both the MIT license
and the Apache license (version 2.0), at your option.

See [LICENSE-APACHE](LICENSE-APACHE), [LICENSE-MIT](LICENSE-MIT) for more
details.
