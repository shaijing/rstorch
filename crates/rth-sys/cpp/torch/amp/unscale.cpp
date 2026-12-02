#include "torch_api.h"
#include <map>

void at__amp_non_finite_check_and_unscale(tensor t, tensor found_inf,
                                          tensor inf_scale) {
  PROTECT(at::_amp_foreach_non_finite_check_and_unscale_(*t, *found_inf,
                                                         *inf_scale);)
}

namespace {
int unscale_gradients(tensor const *parameters, size_t count, float inverse_scale) {
  using DeviceKey = std::pair<c10::DeviceType, c10::DeviceIndex>;
  using Key = std::pair<DeviceKey, at::ScalarType>;
  std::map<Key, std::vector<at::Tensor>> groups;
  std::vector<std::pair<tensor, at::Tensor>> replacements;
  for (size_t i = 0; i < count; ++i) {
    auto parameter = parameters[i];
    auto grad = parameter->grad();
    if (!grad.defined()) continue;
    TORCH_CHECK(grad.device().is_cpu() || grad.device().is_cuda(),
                "GradScaler supports CPU and CUDA gradients");
    TORCH_CHECK(grad.scalar_type() == at::kFloat ||
                    grad.scalar_type() == at::kDouble ||
                    grad.scalar_type() == at::kHalf ||
                    grad.scalar_type() == at::kBFloat16,
                "GradScaler requires floating-point gradients");
    TORCH_CHECK(grad.layout() == at::kStrided || grad.is_sparse(),
                "GradScaler requires strided or sparse COO gradients");
    if (grad.is_sparse()) {
      if (grad.scalar_type() == at::kHalf && !grad.is_coalesced()) {
        grad = grad.coalesce();
        replacements.emplace_back(parameter, grad);
      }
      grad = grad._values();
    }
    const DeviceKey device{grad.device().type(), grad.device().index()};
    groups[{device, grad.scalar_type()}].push_back(std::move(grad));
  }
  if (groups.empty()) return 0;

  std::map<DeviceKey, std::pair<at::Tensor, at::Tensor>> status;
  for (const auto &[key, grads] : groups) {
    if (!status.count(key.first)) {
      auto options = at::TensorOptions().dtype(at::kFloat).device(grads.front().device());
      status.emplace(key.first, std::make_pair(
          at::zeros({}, options), at::full({}, inverse_scale, options)));
    }
  }
  for (const auto &[key, grads] : groups) {
    auto &[found_inf, scale] = status.at(key.first);
    at::_amp_foreach_non_finite_check_and_unscale_(grads, found_inf, scale);
  }
  for (auto &[parameter, grad] : replacements)
    parameter->mutable_grad() = std::move(grad);

  bool nonfinite = false;
  for (const auto &entry : status)
    nonfinite |= entry.second.first.item<float>() != 0.0f;
  return nonfinite ? 2 : 1;
}
} // namespace

extern "C" int at_amp_unscale_gradients(tensor const *parameters, size_t count,
                                       float inverse_scale) {
  PROTECT(return unscale_gradients(parameters, count, inverse_scale);)
  return -1;
}
