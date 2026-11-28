#include "torch_api.h"

#include <torch/csrc/autograd/engine.h>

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
      for (int i = 0; i < ninputs; ++i) {
        outputs[i] = static_cast<tensor>(new torch::autograd::Variable(vl[i]));
      })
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
