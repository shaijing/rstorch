#include "torch_api.h"

#include <torch/csrc/autograd/engine.h>
#include <torch/csrc/autograd/anomaly_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <c10/core/InferenceMode.h>

void at_backward(tensor t, int keep_graph, int create_graph) {
  PROTECT(t->backward({}, keep_graph, create_graph);)
}

int at_requires_grad(tensor t) {
  PROTECT(return t->requires_grad();)
  return -1;
}

int at_grad_set_enabled(int b) {
  PROTECT(bool is_enabled = torch::autograd::GradMode::is_enabled();
          torch::autograd::GradMode::set_enabled(b); return is_enabled;)
  return -1;
}

void at_run_backward(tensor *tensors, int ntensors, tensor *inputs, int ninputs,
                     tensor *outputs, int keep_graph, int create_graph) {
  PROTECT(
      vector<torch::autograd::Edge> roots;
      for (int i = 0; i < ntensors; ++i)
          roots.push_back(torch::autograd::impl::gradient_edge(*tensors[i]));

      vector<torch::autograd::Edge> inputs_; for (int i = 0; i < ninputs; ++i) {
        if (!inputs[i]->requires_grad())
          throw std::invalid_argument(
              "one of the input tensor does not use set_requires_grad");
        inputs_.push_back(torch::autograd::impl::gradient_edge(*inputs[i]));
      }

      vector<torch::autograd::Variable>
          grads;
      for (int i = 0; i < ntensors; ++i)
          grads.push_back(torch::ones_like(*tensors[i]));

      auto vl = torch::autograd::Engine::get_default_engine().execute(
          roots, grads, keep_graph, create_graph, false, inputs_);
      TORCH_CHECK(vl.size() == static_cast<size_t>(ninputs),
                  "autograd returned an unexpected number of gradients");
      vector<std::unique_ptr<torch::Tensor>> results;
      results.reserve(vl.size());
      for (auto &gradient : vl)
        results.push_back(std::make_unique<torch::Tensor>(std::move(gradient)));
      for (int i = 0; i < ninputs; ++i)
        outputs[i] = results[i].release();)
}

void at_clear_grad(tensor t) {
  PROTECT(if (t->grad().defined()) t->mutable_grad() = torch::Tensor();)
}

uintptr_t at_tensor_identity(tensor t) {
  return reinterpret_cast<uintptr_t>(t->unsafeGetTensorImpl());
}

void at_attach_gradient_hook(tensor value, void *context,
                             tensor (*callback)(void *, const void *),
                             void (*release)(void *)) {
  PROTECT(
    auto owned = std::shared_ptr<void>(context, release);
    value->register_hook([owned, callback](const torch::Tensor &grad) {
      std::unique_ptr<torch::Tensor> result(callback(owned.get(), &grad));
      TORCH_CHECK(result, "Rust gradient hook failed");
      return *result;
    });
  )
}

void at_attach_borrowed_gradient_hook(tensor value, void *context,
                                      bool (*callback)(void *, const void *, tensor *),
                                      void (*release)(void *)) {
  PROTECT(
    auto owned = std::shared_ptr<void>(context, release);
    value->register_hook([owned, callback](const torch::Tensor &grad) {
      tensor replacement = nullptr;
      const bool success = callback(owned.get(), &grad, &replacement);
      std::unique_ptr<torch::Tensor> result(replacement);
      TORCH_CHECK(success, "Rust gradient hook failed");
      // An undefined result tells autograd to keep the original gradient.
      return result ? std::move(*result) : torch::Tensor();
    });
  )
}

extern "C" void at_autograd_grad(tensor const *outputs, size_t output_count,
                                 tensor const *inputs, size_t input_count,
                                 tensor const *upstream, bool has_upstream,
                                 tensor *results, int retain_graph,
                                 bool create_graph, bool allow_unused) {
  PROTECT(
    auto copy = [](tensor const *values, size_t count) {
      torch::autograd::variable_list copied;
      copied.reserve(count);
      for (size_t i = 0; i < count; ++i)
        copied.push_back(values[i] ? *values[i] : at::Tensor());
      return copied;
    };
    std::optional<bool> retain;
    if (retain_graph >= 0) retain = retain_graph != 0;
    auto gradients = torch::autograd::grad(
        copy(outputs, output_count), copy(inputs, input_count),
        copy(upstream, has_upstream ? output_count : 0), retain,
        create_graph, allow_unused);
    TORCH_CHECK(gradients.size() == input_count,
                "autograd returned an unexpected number of gradients");
    std::vector<std::unique_ptr<at::Tensor>> owned;
    owned.reserve(input_count);
    for (auto &gradient : gradients)
      owned.push_back(gradient.defined()
                          ? std::make_unique<at::Tensor>(std::move(gradient))
                          : nullptr);
    for (size_t i = 0; i < input_count; ++i)
      results[i] = owned[i].release();
  )
}

extern "C" void *at_inference_mode_guard(bool enabled) {
  PROTECT(return new c10::InferenceMode(enabled);)
  return nullptr;
}

extern "C" void at_inference_mode_unguard(void *guard) {
  delete static_cast<c10::InferenceMode *>(guard);
}

extern "C" bool at_inference_mode_is_enabled() {
  return c10::InferenceMode::is_enabled();
}

extern "C" void *at_detect_anomaly_guard(bool check_nan) {
  PROTECT(return new torch::autograd::DetectAnomalyGuard(check_nan);)
  return nullptr;
}

extern "C" void at_detect_anomaly_unguard(void *guard) {
  delete static_cast<torch::autograd::DetectAnomalyGuard *>(guard);
}
