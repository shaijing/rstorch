#include "torch_api.h"

#include <ATen/FunctionalTensorWrapper.h>
#include <ATen/functorch/BatchedTensorImpl.h>
#include <ATen/functorch/DynamicLayer.h>
#include <ATen/functorch/TensorWrapper.h>
#include <c10/core/GradMode.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/version.h>

using namespace at::functorch;
namespace functional = at::functionalization::impl;

namespace {
int64_t push_autograd_layer(TransformType type, std::optional<bool> grad_mode,
                            std::optional<bool> fw_grad_mode) {
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR < 12
  return initAndPushDynamicLayer(type, std::nullopt, std::nullopt, grad_mode, fw_grad_mode);
#else
  return initAndPushDynamicLayer(type, std::nullopt, std::nullopt, grad_mode, fw_grad_mode,
                                 std::nullopt, false);
#endif
}
} // namespace

extern "C" int64_t at_func_push_vmap(int64_t size, int randomness) {
  PROTECT(return initAndPushDynamicLayer(
      TransformType::Vmap, c10::SymInt(size),
      static_cast<RandomnessType>(randomness));)
  return -1;
}

extern "C" int64_t at_func_push_grad() {
  PROTECT(return push_autograd_layer(TransformType::Grad, c10::GradMode::is_enabled(),
                                    std::nullopt);)
  return -1;
}

extern "C" int64_t at_func_push_jvp() {
  PROTECT(return push_autograd_layer(
      TransformType::Jvp, std::nullopt, c10::AutogradState::get_tls_state().get_fw_grad_mode());)
  return -1;
}

extern "C" int64_t at_func_push_functionalize(bool views) {
  PROTECT(return initAndPushDynamicLayer(
      TransformType::Functionalize, std::nullopt, std::nullopt,
      std::nullopt, std::nullopt, views);)
  return -1;
}

extern "C" void at_func_pop_layer() {
  popDynamicLayerAndDeleteMetadata();
}

namespace {
thread_local unsigned forward_depth = 0;
thread_local uint64_t forward_level = 0;
}

extern "C" int64_t at_func_enter_dual() {
  PROTECT(
    if (forward_depth == 0)
      forward_level = torch::autograd::forward_ad::enter_dual_level();
    ++forward_depth;
    return static_cast<int64_t>(forward_level);
  )
  return -1;
}

extern "C" void at_func_exit_dual() {
  if (--forward_depth == 0)
    torch::autograd::forward_ad::exit_dual_level(forward_level);
}

extern "C" void *at_func_enable_forward_grad() {
  PROTECT(return new c10::AutoFwGradMode(true);)
  return nullptr;
}

extern "C" void at_func_restore_forward_grad(void *guard) {
  delete static_cast<c10::AutoFwGradMode *>(guard);
}

extern "C" tensor at_func_add_batch_dim(tensor t, int64_t dim, int64_t level) {
  PROTECT(return new at::Tensor(addBatchDim(*t, dim, level));)
  return nullptr;
}

extern "C" tensor at_func_remove_batch_dim(
    tensor t, int64_t level, int64_t size, bool mapped, int64_t dim) {
  PROTECT(
    auto *batched = maybeGetBatchedImpl(*t);
    const bool has_dim = batched && batched->level() == level;
    if (!mapped) {
      TORCH_CHECK(!has_dim, "vmap output has a batch dimension but out_dims is None");
      return new at::Tensor(*t);
    }
    TORCH_CHECK(dim == 0 || !t->key_set().has(at::DispatchKey::BatchedNestedTensor),
                "nested tensors can only be vmapped over dimension zero");
    if (has_dim)
      return new at::Tensor(at::movedim(batched->value(), batched->bdim(), dim));
    auto dims = t->sizes().vec();
    const auto axis = at::maybe_wrap_dim(dim, t->dim() + 1);
    dims.insert(dims.begin() + axis, size);
    return new at::Tensor(t->unsqueeze(axis).expand(dims));
  )
  return nullptr;
}

extern "C" tensor at_func_grad_input(tensor t, int64_t level) {
  PROTECT(
    auto wrapped = makeTensorWrapper(*t, level);
    // Set autograd metadata directly on this level's wrapper.
    wrapped.set_requires_grad(true);
    return new at::Tensor(std::move(wrapped));
  )
  return nullptr;
}

extern "C" tensor at_func_unwrap_grad(tensor t, int64_t level) {
  PROTECT(
    auto *wrapper = maybeGetTensorWrapper(*t);
    return new at::Tensor(wrapper && wrapper->level() == level ? wrapper->value() : *t);
  )
  return nullptr;
}

extern "C" tensor at_func_wrap_functional(tensor t, int64_t level) {
  PROTECT(
    TORCH_CHECK(!functional::isFunctionalTensor(*t), "nested functionalize inputs are unsupported");
    auto wrapped = functional::to_functional_tensor(*t);
    functional::unsafeGetFunctionalWrapper(wrapped)->set_level(level);
    return new at::Tensor(std::move(wrapped));
  )
  return nullptr;
}

extern "C" tensor at_func_unwrap_functional(tensor t, bool views) {
  PROTECT(
    if (!functional::isFunctionalTensor(*t)) return new at::Tensor(*t);
    functional::FunctionalizationReapplyViewsGuard guard(views);
    functional::sync(*t);
    return new at::Tensor(functional::from_functional_tensor(*t));
  )
  return nullptr;
}

extern "C" void at_func_propagate_mutation(tensor original, tensor wrapped, bool views) {
  PROTECT(
    functional::FunctionalizationReapplyViewsGuard guard(views);
    functional::sync(*wrapped);
    const auto inner = functional::from_functional_tensor(*wrapped);
    if (original->is_same(inner)) return;
    if (original->nbytes() != inner.nbytes())
      original->resize_(inner.sizes());
    if (!original->sizes().equals(inner.sizes()))
      original->as_strided_(inner.sizes(), inner.strides());
    original->copy_(inner);
  )
}
