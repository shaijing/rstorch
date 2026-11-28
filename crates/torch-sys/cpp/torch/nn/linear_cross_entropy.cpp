#include "torch_api.h"
#include <ATen/OpMathType.h>
#include <ATen/autocast_mode.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/custom_function.h>

namespace {
using torch::Tensor;
using torch::autograd::AutogradContext;
using torch::autograd::variable_list;

std::optional<Tensor> optional_tensor(const Tensor &value) {
  return value.defined() ? std::optional<Tensor>(value) : std::nullopt;
}

Tensor chunk_loss(const Tensor &input, const Tensor &weight, const Tensor &bias,
                  const Tensor &target, const Tensor &class_weight,
                  std::vector<int64_t> shape, int64_t reduction,
                  int64_t ignore, double smoothing) {
  shape[0] = input.size(0);
  auto logits = at::linear(input, weight, optional_tensor(bias)).reshape(shape);
  return at::cross_entropy_loss(logits, target, optional_tensor(class_weight),
                                reduction, ignore, smoothing);
}

Tensor mean_denominator(const Tensor &target, const Tensor &class_weight,
                        const Tensor &loss, int64_t ignore, int64_t classes) {
  const auto dtype = at::toOpMathType(loss.scalar_type());
  const auto options = loss.options().dtype(dtype);
  if (target.is_floating_point()) {
    return at::scalar_tensor(target.numel() / classes, options);
  }
  auto active = target.ne(ignore);
  if (!class_weight.defined()) {
    return active.sum().to(dtype);
  }
  auto indices = target.masked_select(active).to(at::kLong);
  return class_weight.index_select(0, indices.reshape({-1})).sum(dtype);
}

class AutocastGuard {
 public:
  AutocastGuard(at::DeviceType device, bool enabled, at::ScalarType dtype)
      : device_(device), available_(at::autocast::is_autocast_available(device)) {
    if (!available_) return;
    enabled_ = at::autocast::is_autocast_enabled(device_);
    dtype_ = at::autocast::get_autocast_dtype(device_);
    cache_ = at::autocast::is_autocast_cache_enabled();
    at::autocast::set_autocast_dtype(device_, dtype);
    at::autocast::set_autocast_enabled(device_, enabled);
    // Each chunk creates different detached leaves.
    at::autocast::set_autocast_cache_enabled(false);
  }

  ~AutocastGuard() {
    if (!available_) return;
    at::autocast::set_autocast_enabled(device_, enabled_);
    at::autocast::set_autocast_dtype(device_, dtype_);
    at::autocast::set_autocast_cache_enabled(cache_);
  }

 private:
  at::DeviceType device_;
  bool available_;
  bool enabled_ = false;
  bool cache_ = false;
  at::ScalarType dtype_ = at::kFloat;
};

class ChunkedLinearCrossEntropy
    : public torch::autograd::Function<ChunkedLinearCrossEntropy> {
 public:
  static Tensor forward(AutogradContext *ctx, const Tensor &input,
                        const Tensor &weight, const std::optional<Tensor> &bias,
                        const Tensor &target, const std::optional<Tensor> &class_weight,
                        std::vector<int64_t> shape, int64_t chunk_size,
                        int64_t reduction, int64_t ignore, double smoothing) {
    const auto b = bias.value_or(Tensor());
    const auto cw = class_weight.value_or(Tensor());
    TORCH_CHECK(target.is_floating_point() || !cw.defined() || !cw.requires_grad(),
                "cross entropy does not differentiate class weights");
    ctx->saved_data["shape"] = shape;
    ctx->saved_data["chunk"] = chunk_size;
    ctx->saved_data["reduction"] = reduction;
    ctx->saved_data["ignore"] = ignore;
    ctx->saved_data["smoothing"] = smoothing;
    const auto device = input.device().type();
    const bool autocast_available = at::autocast::is_autocast_available(device);
    ctx->saved_data["autocast"] = autocast_available && at::autocast::is_autocast_enabled(device);
    ctx->saved_data["autocast_dtype"] = static_cast<int64_t>(
        autocast_available ? at::autocast::get_autocast_dtype(device) : at::kFloat);
    const bool mean = reduction == at::Reduction::Mean;
    const bool none = reduction == at::Reduction::None;
    std::vector<Tensor> chunks;
    Tensor total;
    auto result_dtype = input.scalar_type();
    const int64_t rows = input.size(0);
    for (int64_t start = 0; start < rows;) {
      const int64_t count = std::min(chunk_size, rows - start);
      auto loss = chunk_loss(input.narrow(0, start, count), weight, b,
                             target.narrow(0, start, count), cw, shape,
                             at::Reduction::None, ignore, smoothing);
      result_dtype = loss.scalar_type();
      if (none) {
        chunks.push_back(std::move(loss));
      } else {
        auto sum = loss.sum(at::toOpMathType(result_dtype));
        if (total.defined()) total.add_(sum);
        else total = sum;
      }
      start += count;
    }
    Tensor denominator;
    if (mean) {
      denominator = mean_denominator(target, cw, total, ignore, shape[1]);
    }
    ctx->save_for_backward({input, weight, b, target, cw, denominator});
    if (none) {
      return at::cat(chunks);
    }
    return (mean ? total / denominator : total).to(result_dtype);
  }

  static variable_list backward(AutogradContext *ctx, variable_list upstream) {
    TORCH_CHECK(!at::GradMode::is_enabled(),
                "chunked linear cross entropy supports first-order gradients");
    const auto values = ctx->get_saved_variables();
    const auto &input = values[0];
    const auto &weight = values[1];
    const auto &bias = values[2];
    const auto &target = values[3];
    const auto &class_weight = values[4];
    const auto &denominator = values[5];
    const auto shape = ctx->saved_data["shape"].toIntVector();
    const auto chunk_size = ctx->saved_data["chunk"].toInt();
    const auto reduction = ctx->saved_data["reduction"].toInt();
    const auto ignore = ctx->saved_data["ignore"].toInt();
    const auto smoothing = ctx->saved_data["smoothing"].toDouble();
    const bool mean = reduction == at::Reduction::Mean;
    const bool none = reduction == at::Reduction::None;
    const bool need_input = ctx->needs_input_grad(0);
    const bool need_weight = ctx->needs_input_grad(1);
    const bool need_bias = bias.defined() && ctx->needs_input_grad(2);
    const size_t target_index = bias.defined() ? 3 : 2;
    const bool need_target = ctx->needs_input_grad(target_index);
    const bool need_class = class_weight.defined() && ctx->needs_input_grad(target_index + 1);
    const bool all_ignored = mean && !target.is_floating_point() &&
                             !target.ne(ignore).any().item<bool>();
    Tensor input_grad, weight_grad, bias_grad, target_grad, class_grad;
    if (all_ignored) {
      if (need_input) input_grad = at::zeros_like(input);
      if (need_weight) weight_grad = at::zeros_like(weight);
      if (need_bias) bias_grad = at::zeros_like(bias);
      return {input_grad, weight_grad, bias_grad, Tensor(), Tensor(),
              Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
    }
    auto scale = mean ? upstream[0] / denominator : upstream[0];
    if (need_input) input_grad = at::empty_like(input);
    if (need_target) target_grad = at::empty_like(target);
    AutocastGuard autocast(input.device().type(), ctx->saved_data["autocast"].toBool(),
                           static_cast<at::ScalarType>(ctx->saved_data["autocast_dtype"].toInt()));
    const auto accumulate = [](Tensor &total, const Tensor &grad) {
      auto converted = grad.to(at::toOpMathType(grad.scalar_type()));
      if (total.defined()) total.add_(converted);
      else total = converted;
    };
    const auto rows = input.size(0);
    for (int64_t start = 0; start < rows;) {
      const int64_t count = std::min(chunk_size, rows - start);
      variable_list gradients;
      {
        at::AutoGradMode enable_grad(true);
        auto x = input.narrow(0, start, count).detach().set_requires_grad(need_input);
        auto w = weight.detach().set_requires_grad(need_weight);
        auto b = bias.defined() ? bias.detach().set_requires_grad(need_bias) : Tensor();
        variable_list wrt;
        if (need_input) wrt.push_back(x);
        if (need_weight) wrt.push_back(w);
        if (need_bias) wrt.push_back(b);
        auto t = target.narrow(0, start, count).detach().set_requires_grad(need_target);
        auto cw = class_weight.defined() ? class_weight.detach().set_requires_grad(need_class) : Tensor();
        if (need_target) wrt.push_back(t);
        if (need_class) wrt.push_back(cw);
        auto loss = chunk_loss(x, w, b, t, cw, shape,
                               none ? at::Reduction::None : at::Reduction::Sum,
                               ignore, smoothing);
        auto grad = none ? scale.narrow(0, start, count) : scale;
        gradients = torch::autograd::grad({loss}, wrt, {grad.to(loss.scalar_type())});
      }
      size_t i = 0;
      if (need_input) input_grad.narrow(0, start, count).copy_(gradients[i++]);
      if (need_weight) accumulate(weight_grad, gradients[i++]);
      if (need_bias) accumulate(bias_grad, gradients[i++]);
      if (need_target) target_grad.narrow(0, start, count).copy_(gradients[i++]);
      if (need_class) accumulate(class_grad, gradients[i++]);
      start += count;
    }
    if (need_weight) weight_grad = weight_grad.to(weight.scalar_type());
    if (need_bias) bias_grad = bias_grad.to(bias.scalar_type());
    if (need_class) class_grad = class_grad.to(class_weight.scalar_type());
    return {input_grad, weight_grad, bias_grad, target_grad, class_grad,
            Tensor(), Tensor(), Tensor(), Tensor(), Tensor()};
  }
};
} // namespace

tensor at_linear_cross_entropy_chunked(tensor input, tensor weight, tensor bias,
                                       tensor target, tensor class_weight,
                                       const int64_t *shape, size_t rank,
                                       int64_t chunk_size, int64_t reduction,
                                       int64_t ignore, double smoothing) {
  PROTECT(
    TORCH_CHECK(chunk_size > 0 && input->size(0) > 0, "invalid chunk size or batch");
    TORCH_CHECK(reduction >= at::Reduction::None && reduction <= at::Reduction::Sum,
                "invalid linear cross entropy reduction");
    return new Tensor(ChunkedLinearCrossEntropy::apply(
        *input, *weight, bias ? std::optional<Tensor>(*bias) : std::nullopt,
        *target, class_weight ? std::optional<Tensor>(*class_weight) : std::nullopt,
        std::vector<int64_t>(shape, shape + rank), chunk_size, reduction, ignore,
        smoothing));
  )
  return nullptr;
}
