#include "torch_api.h"

#include <ATen/core/dispatch/Dispatcher.h>

extern "C" ivalue at_quantized_linear_prepack(tensor weight, tensor bias) {
  PROTECT(
    auto op = c10::Dispatcher::singleton().findSchemaOrThrow(
        "quantized::linear_prepack", "");
    std::vector<c10::IValue> stack;
    stack.emplace_back(*weight);
    stack.emplace_back(bias ? c10::IValue(*bias) : c10::IValue());
    op.callBoxed(&stack);
    TORCH_CHECK(stack.size() == 1, "quantized linear prepack returned an invalid result");
    return new c10::IValue(std::move(stack.back()));
  )
  return nullptr;
}

extern "C" tensor at_quantized_linear(
    tensor input, ivalue packed, double scale, int64_t zero_point) {
  PROTECT(
    auto op = c10::Dispatcher::singleton().findSchemaOrThrow("quantized::linear", "");
    std::vector<c10::IValue> stack;
    stack.emplace_back(*input);
    stack.push_back(*packed);
    stack.emplace_back(scale);
    stack.emplace_back(zero_point);
    op.callBoxed(&stack);
    TORCH_CHECK(stack.size() == 1, "quantized linear returned an invalid result");
    return new at::Tensor(std::move(stack.back()).toTensor());
  )
  return nullptr;
}
