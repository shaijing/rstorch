#include "torch_api.h"

#include <ATen/DLConvertor.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <cstring>
#include <torch/csrc/jit/frontend/function_schema_parser.h>
#include <torch/library.h>
#include "torch/autograd/callback.h"

namespace {
template <typename T> void release_dlpack(T* tensor) {
  if (tensor && tensor->deleter) tensor->deleter(tensor);
}

template <typename T> tensor import_dlpack(T* value) {
  std::shared_ptr<T> owner(value, release_dlpack<T>);
  TORCH_CHECK(value, "null DLPack tensor");
  if constexpr (std::is_same_v<T, DLManagedTensorVersioned>) {
    TORCH_CHECK(value->version.major == DLPACK_MAJOR_VERSION,
                "unsupported DLPack major version: ", value->version.major);
    TORCH_CHECK(!(value->flags & DLPACK_FLAG_BITMASK_READ_ONLY),
                "read-only DLPack storage cannot be imported as a mutable Tensor");
    TORCH_CHECK((value->flags & ~uint64_t(DLPACK_FLAG_BITMASK_IS_COPIED)) == 0,
                "unsupported DLPack tensor flags");
  }
  TORCH_CHECK(value->dl_tensor.ndim >= 0 &&
                  (value->dl_tensor.ndim == 0 || value->dl_tensor.shape),
              "invalid DLPack tensor dimensions");
  return new at::Tensor(at::DLPackTraits<T>::fromDLPack(
      value, [owner = std::move(owner)](void*) {}));
}

using op_callback = bool (*)(void*, ivalue const*, size_t, void*, void*);
using result_sink = bool (*)(void*, ivalue);

struct RustKernel final : c10::OperatorKernel {
  std::shared_ptr<void> context;
  op_callback callback;

  RustKernel(std::shared_ptr<void> context, op_callback callback)
      : context(std::move(context)), callback(callback) {}

  void operator()(const c10::OperatorHandle& op, c10::DispatchKeySet,
                  torch::jit::Stack* stack) {
    const auto& schema = op.schema();
    const auto count = schema.arguments().size();
    TORCH_CHECK(stack->size() >= count, "invalid dispatcher argument stack");
    const auto start = stack->size() - count;
    std::vector<ivalue> args;
    args.reserve(count);
    for (size_t i = start; i < stack->size(); ++i)
      args.push_back(&(*stack)[i]);
    torch::jit::Stack results;
    std::string error;
    const auto success = callback(context.get(), args.data(), args.size(), &results, &error);
    TORCH_CHECK(success, error.empty() ? "Rust operator callback failed" : error);
    TORCH_CHECK(results.size() == schema.returns().size(),
                "Rust operator returned ", results.size(), " values, expected ",
                schema.returns().size());
    for (size_t i = 0; i < results.size(); ++i) {
      TORCH_CHECK(results[i].type()->isSubtypeOf(*schema.returns()[i].type()),
                  "Rust operator returned an incompatible value at index ", i);
    }
    stack->erase(stack->begin() + start, stack->end());
    stack->insert(stack->end(), std::make_move_iterator(results.begin()),
                  std::make_move_iterator(results.end()));
  }
};
}

extern "C" DLManagedTensor* at_to_dlpack(tensor t) {
  PROTECT(return at::toDLPack(*t);)
  return nullptr;
}

extern "C" DLManagedTensorVersioned* at_to_dlpack_versioned(tensor t) {
  PROTECT(return at::toDLPackVersioned(*t);)
  return nullptr;
}

extern "C" tensor at_from_dlpack(DLManagedTensor* t) {
  PROTECT(return import_dlpack(t);)
  return nullptr;
}

extern "C" tensor at_from_dlpack_versioned(DLManagedTensorVersioned* t) {
  PROTECT(return import_dlpack(t);)
  return nullptr;
}

extern "C" void at_release_dlpack(DLManagedTensor* t) { release_dlpack(t); }
extern "C" void at_release_dlpack_versioned(DLManagedTensorVersioned* t) { release_dlpack(t); }

extern "C" void* at_register_rust_operator(const char* schema, void* context,
                                            op_callback callback, release_callback release) {
  PROTECT(
    auto owned = std::shared_ptr<void>(context, release);
    auto signature = torch::jit::parseSchema(schema);
    const auto ns = signature.getNamespace();
    TORCH_CHECK(ns.has_value() && !ns->empty(), "operator schema must include a namespace");
    TORCH_CHECK(!c10::Dispatcher::singleton().findSchema(signature.operator_name()).has_value(),
                "operator is already registered: ", signature.name());
    auto library = std::make_unique<torch::Library>(
        torch::Library::FRAGMENT, std::string(*ns), std::nullopt, __FILE__, __LINE__);
    auto kernel = torch::CppFunction::makeFromBoxedFunctor(
        std::make_unique<RustKernel>(std::move(owned), callback));
    library->def(std::move(signature),
                 torch::dispatch(c10::DispatchKey::CompositeImplicitAutograd, std::move(kernel)));
    return library.release();
  )
  return nullptr;
}

extern "C" void at_unregister_rust_operator(void* handle) {
  delete static_cast<torch::Library*>(handle);
}

extern "C" bool at_operator_append_value(void* output, ivalue value, void* error) {
  std::unique_ptr<c10::IValue> owned(value);
  try {
    static_cast<torch::jit::Stack*>(output)->push_back(std::move(*owned));
    return true;
  } catch (const std::exception& e) {
    at_autograd_callback_error(error, e.what(), std::strlen(e.what()));
    return false;
  }
}

extern "C" void at_call_operator(const char* name, const char* overload,
                                 ivalue const* args, size_t count,
                                 void* output, result_sink append) {
  PROTECT(
    const auto op = c10::Dispatcher::singleton().findSchemaOrThrow(name, overload);
    torch::jit::Stack stack;
    stack.reserve(count);
    for (size_t i = 0; i < count; ++i) stack.push_back(*args[i]);
    op.schema().checkAndNormalizeInputs(stack);
    op.callBoxed(&stack);
    for (auto& result : stack) {
      auto value = std::make_unique<c10::IValue>(std::move(result));
      TORCH_CHECK(append(output, value.get()), "Rust operator result allocation failed");
      value.release();
    }
  )
}
