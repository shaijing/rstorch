# PyTorch frontend map

Use this map to find the Rust equivalent of a PyTorch Python module. Check the
`Tensor` methods before treating a missing frontend module as a missing
operator. Run `just gen` from the workspace root to inspect the generated
`tensor_generated/` and `tensor_fallible_generated/` files under
`target/rth-generated/`. Bindings use the bundled PyTorch 2.13 declarations.

| PyTorch Python frontend | rth source | Entry points and coverage |
| --- | --- | --- |
| `torch.Tensor`, `torch.functional` | [tensor/](src/tensor/) | `rth::Tensor` combines handwritten methods and generated ATen bindings. Python free functions may be associated functions or methods on `Tensor`. |
| `torch.nn.modules`, `torch.nn.functional`, `torch.nn.init` | [nn/modules/](src/nn/modules/), [nn/functional.rs](src/nn/functional.rs), [nn/init.rs](src/nn/init.rs) | `rth::nn` exposes activations, pooling, dropout, normalization, losses, recurrent cells, embeddings, attention and Transformer layers. Stateless helpers reuse Tensor operations. Trainable weights are registered through [VarStore](src/nn/var_store.rs). |
| `torch.optim` | [optim/](src/optim/) | All 15 optimizer algorithms exported by PyTorch 2.13 have Rust implementations. SGD, Adam, AdamW, Adagrad and RMSprop support foreach. SGD, Adam, AdamW and Adagrad support fused CPU and CUDA updates. Other algorithms use eager ATen operations. `Optimizer<A>` supports explicit parameter groups, `VarStore` tracking and in-memory checkpoints. LBFGS uses a loss closure and one parameter group. Optimizer configurations are also available through `rth::nn`. |
| `torch.autograd` | [autograd/](src/autograd/) | Backward calls are on `Tensor`. Gradient tracking controls are exposed by `rth::autograd` and at the crate root. |
| `torch.amp` | [amp/](src/amp/) | `rth::amp::autocast` and lower-level unscale operations. The high-level `GradScaler` is a coverage gap. |
| `torch.cuda` | [cuda/](src/cuda/) | CUDA availability, stream and event handles, graph capture/replay, device properties, allocator statistics and cache controls. Runtime bindings use CUDA LibTorch and compatible toolkit headers. |
| `torch.accelerator`, `torch.backends` | [accelerator.rs](src/accelerator.rs), [backends.rs](src/backends.rs) | Accelerator selection, streams, memory and dtype capabilities. Device handling includes Meta, XPU and MTIA. Backend policies cover deterministic execution and floating-point precision. |
| DLPack and custom operators | [interop/](src/interop/) | Managed legacy and versioned DLPack handles transfer storage ownership. Rust callbacks can register boxed CompositeImplicitAutograd kernels with the LibTorch dispatcher. |
| `torch.random` | [random.rs](src/random.rs) | `Generator` and global seeding. Sampling operators are on `Tensor`. |
| `torch.jit` | [jit/](src/jit/) | `CModule`, `TrainableCModule` and `IValue`. |
| `torch.serialization`, `torch.storage` | [serialization/](src/serialization/), [storage.rs](src/storage.rs) | Tensor and archive I/O, NumPy and safetensors formats, and a storage handle. Serialization entry points remain on types such as `Tensor`, `VarStore` and `CModule`. |
| `torch.utils.data` | [utils/data/](src/utils/data/) | Tensor batching and text data utilities, also available as `rth::data`. Python's general `Dataset`/`DataLoader` API has no direct counterpart here. |

## Frontend gaps to check separately

| PyTorch area | Existing rth functionality | Frontend gap |
| --- | --- | --- |
| `torch.nn` | `nn::functional` and the public layer wrappers cover common eager workflows. Lazy layers materialize through VarStore. SyncBatchNorm supports local replicas and c10d process groups. Linear cross-entropy has dense and batch-chunked paths. Rust module wrappers support forward and output-gradient hooks. | Generic module state traversal and higher-order gradients through chunked linear cross-entropy are separate gaps. Tensor methods provide additional operators. |
| `torch.nn.utils.rnn` | Padding, packing, original-order restoration, and packed LSTM, GRU and Elman RNN execution. | Use `PackedRNN` to run a packed batch. Initial and final states are in the original batch order. |
| `torch.fft`, `torch.linalg`, `torch.special`, `torch.signal.windows` | Public Rust namespaces cover these operator families, including the general cosine, general Hamming, Nuttall, cosine, Gaussian and exponential windows. | Rust signatures expose arguments explicitly. Check individual signatures for overload and error behavior. |
| `torch.sparse`, `torch.nested` | COO and compressed invariant checks, CUDA CUTLASS packed sparse matrices, and differentiable jagged row conversions, narrowing and masking. | `JaggedTensor` uses packed values and explicit offsets. CUTLASS requires supported dtypes, alignment and GPU architecture. |
| `torch.random`, `torch.quasirandom`, `torch.distributions` | Scoped generator restoration, Sobol sequences, common continuous and discrete distributions, scalar transforms and typed KL dispatch. | Distribution families and KL pairs are available through their explicit Rust implementations. |
| `torch.masked`, `torch.ao.quantization` | Boolean-mask reductions and normalization, min/max calibration, fake quantization, and prepare/convert for quantized linear layers. | Converted linear layers use native CPU quantized kernels. |
| `torch.optim.lr_scheduler` | Step-based and metric-based schedulers with per-group rates and optional momentum cycling. | Use [training checkpoints](src/checkpoint/mod.rs) to persist the VarStore, optimizer and scheduler together. Reconfigure Rust callback schedules before loading. |
| `torch.distributed` | [c10d stores, Gloo/NCCL groups, collectives and asynchronous Work](src/distributed/mod.rs), plus DDP, FSDP, DeviceMesh, DTensor and rank-local checkpoints. | DDP exposes explicit gradient synchronization. FSDP materializes the supplied VarStore as one sharding unit for a stateless forward callback. DTensor exposes explicit placement-aware operations and first-order redistribution gradients. Checkpoint restore uses the same mesh topology and local model layout. |
| `torch.fx`, `torch.export`, `torch.compile` | TorchScript loading, execution and tracing through `rth::jit`. | These Python frontends have no corresponding rth modules. TorchScript support covers a different workflow. |

[rth-vision](../rth-vision/) contains models, image I/O and datasets. Its Python
counterpart is primarily [torchvision](https://github.com/pytorch/vision),
which is maintained separately from the
[PyTorch Python frontend](https://github.com/pytorch/pytorch/tree/main/torch).
