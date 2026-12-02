#include "callback.h"

#include <cstring>
#include <torch/csrc/autograd/custom_function.h>

using torch::autograd::AutogradContext;
using torch::autograd::variable_list;
using function_callback = bool (*)(void *, void *, tensor const *, size_t,
                                   void *, void *);

extern "C" void at_autograd_callback_error(void *error, const char *message,
                                           size_t length) {
  try {
    static_cast<std::string *>(error)->assign(message, length);
  } catch (...) {
    // The caller still receives a callback failure if allocating the message fails.
  }
}

extern "C" bool at_autograd_append_tensor(void *list, tensor value, void *error) {
  try {
    static_cast<variable_list *>(list)->push_back(value ? *value : at::Tensor());
    return true;
  } catch (const std::exception &err) {
    at_autograd_callback_error(error, err.what(), std::strlen(err.what()));
    return false;
  }
}

namespace {
struct Callbacks : torch::CustomClassHolder {
  std::shared_ptr<void> context;
  function_callback forward;
  function_callback backward;

  Callbacks(std::shared_ptr<void> context, function_callback forward,
            function_callback backward)
      : context(std::move(context)), forward(forward), backward(backward) {}
};

variable_list invoke(function_callback callback, const Callbacks &callbacks,
                     AutogradContext *ctx, at::TensorList inputs) {
  std::vector<tensor> pointers;
  pointers.reserve(inputs.size());
  for (const auto &input : inputs)
    pointers.push_back(const_cast<tensor>(&input));

  variable_list results;
  std::string error;
  check_rust_autograd_callback(
      callback(callbacks.context.get(), ctx, pointers.data(), pointers.size(),
               &results, &error),
      error);
  return results;
}

struct RustFunction : torch::autograd::Function<RustFunction> {
  static variable_list forward(AutogradContext *ctx,
                               c10::intrusive_ptr<Callbacks> callbacks,
                               at::TensorList inputs) {
    ctx->saved_data["rust_callbacks"] = at::IValue::make_capsule(callbacks);
    auto outputs = invoke(callbacks->forward, *callbacks, ctx, inputs);
    TORCH_CHECK(!outputs.empty(), "custom autograd forward returned no outputs");
    for (const auto &output : outputs)
      TORCH_CHECK(output.defined(), "custom autograd forward returned an undefined tensor");
    return outputs;
  }

  static variable_list backward(AutogradContext *ctx, variable_list gradients) {
    auto callbacks = ctx->saved_data.at("rust_callbacks").toCapsule();
    auto &rust = static_cast<const Callbacks &>(*callbacks);
    auto results = invoke(rust.backward, rust, ctx, gradients);
    // The non-tensor callbacks argument has no gradient.
    results.insert(results.begin(), at::Tensor());
    return results;
  }
};

using tensor_sink = bool (*)(void *, tensor);

void deliver(variable_list tensors, void *output, tensor_sink append) {
  for (auto &value : tensors) {
    auto owned = std::make_unique<at::Tensor>(std::move(value));
    TORCH_CHECK(append(output, owned.get()), "Rust autograd output allocation failed");
    owned.release();
  }
}
} // namespace

extern "C" void at_custom_autograd_apply(
    tensor const *inputs, size_t count, void *context,
    function_callback forward, function_callback backward, release_callback release,
    void *output, tensor_sink append) {
  PROTECT(
    auto owned = std::shared_ptr<void>(context, release);
    auto callbacks = c10::make_intrusive<Callbacks>(std::move(owned), forward, backward);
    variable_list values;
    values.reserve(count);
    for (size_t i = 0; i < count; ++i)
      values.push_back(*inputs[i]);
    deliver(RustFunction::apply(callbacks, at::TensorList(values)), output, append);
  )
}

extern "C" void at_custom_autograd_configure(
    void *context, tensor const *saved, size_t save_count, tensor const *dirty,
    size_t dirty_count, tensor const *non_differentiable, size_t non_diff_count,
    bool materialize_grads) {
  PROTECT(
    auto copy = [](tensor const *values, size_t count) {
      variable_list copied;
      copied.reserve(count);
      for (size_t i = 0; i < count; ++i)
        copied.push_back(*values[i]);
      return copied;
    };
    auto *ctx = static_cast<AutogradContext *>(context);
    ctx->save_for_backward(copy(saved, save_count));
    ctx->mark_dirty(copy(dirty, dirty_count));
    ctx->mark_non_differentiable(copy(non_differentiable, non_diff_count));
    ctx->set_materialize_grads(materialize_grads);
  )
}

extern "C" void at_custom_autograd_saved(void *context, void *output, tensor_sink append) {
  PROTECT(deliver(static_cast<AutogradContext *>(context)->get_saved_variables(), output, append);)
}

extern "C" bool at_custom_autograd_needs_grad(void *context, size_t index) {
  PROTECT(return static_cast<AutogradContext *>(context)->needs_input_grad(index);)
  return false;
}
