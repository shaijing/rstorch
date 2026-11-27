#include "torch_api.h"

#include <torch/csrc/jit/codegen/cuda/interface.h>
#include <torch/csrc/jit/passes/tensorexpr_fuser.h>
#include <torch/csrc/jit/runtime/graph_executor.h>

int atm_get_profiling_mode() {
  PROTECT(return torch::jit::getProfilingMode();)
  return 0;
}

void atm_set_tensor_expr_fuser_enabled(int enabled) {
  PROTECT(torch::jit::setTensorExprFuserEnabled((bool)enabled);)
}

bool atm_get_tensor_expr_fuser_enabled() {
  PROTECT(return torch::jit::tensorExprFuserEnabled();)
  return false;
}

void atm_set_profiling_mode(int b) {
  PROTECT(torch::jit::getProfilingMode() = (bool)b;)
}

void atm_fuser_cuda_set_enabled(bool b) {
  PROTECT(torch::jit::fuser::cuda::setEnabled(b);)
}

bool atm_fuser_cuda_is_enabled() {
  PROTECT(return torch::jit::fuser::cuda::isEnabled();)
  return false;
}

void at_set_graph_executor_optimize(bool o) {
  torch::jit::setGraphExecutorOptimize(o);
}
