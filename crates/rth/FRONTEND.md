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
| `torch.cuda` | [cuda/](src/cuda/) | CUDA availability, stream and event handles. `Device` also represents CPU, CUDA, MPS and Vulkan devices. |
| `torch.random` | [random.rs](src/random.rs) | `Generator` and global seeding. Sampling operators are on `Tensor`. |
| `torch.jit` | [jit/](src/jit/) | `CModule`, `TrainableCModule` and `IValue`. |
| `torch.serialization`, `torch.storage` | [serialization/](src/serialization/), [storage.rs](src/storage.rs) | Tensor and archive I/O, NumPy and safetensors formats, and a storage handle. Serialization entry points remain on types such as `Tensor`, `VarStore` and `CModule`. |
| `torch.utils.data` | [utils/data/](src/utils/data/) | Tensor batching and text data utilities, also available as `rth::data`. Python's general `Dataset`/`DataLoader` API has no direct counterpart here. |

## Frontend gaps to check separately

| PyTorch area | Existing rth functionality | Frontend gap |
| --- | --- | --- |
| `torch.nn` | `nn::functional` and the public layer wrappers cover common eager workflows. Lazy layers materialize through VarStore. SyncBatchNorm synchronizes replicas in one process or uses a caller-provided sum transport. Linear cross-entropy has dense and batch-chunked paths. Rust module wrappers support forward and output-gradient hooks. | Built-in distributed process groups, generic module state traversal, and higher-order gradients through chunked linear cross-entropy are separate gaps. Tensor methods provide additional operators. |
| `torch.fft`, `torch.linalg`, `torch.special`, `torch.sparse`, `torch.nested` | Generated methods include FFT, SVD, special functions, sparse COO construction and nested tensor operations. | These operator families do not have matching public frontend namespaces. Check individual signatures before assessing operator coverage. |
| `torch.optim.lr_scheduler` | Optimizers expose learning-rate setters. | No scheduler frontend. |
| `torch.distributed`, `torch.fx`, `torch.export`, `torch.compile` | TorchScript loading, execution and tracing through `rth::jit`. | These Python frontends have no corresponding rth modules. TorchScript support covers a different workflow. |

[rth-vision](../rth-vision/) contains models, image I/O and datasets. Its Python
counterpart is primarily [torchvision](https://github.com/pytorch/vision),
which is maintained separately from the
[PyTorch Python frontend](https://github.com/pytorch/pytorch/tree/main/torch).
