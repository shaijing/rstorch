#include "torch_api.h"

extern "C" int at_backend_determinism() {
  PROTECT(
    auto& c = at::globalContext();
    return (c.deterministicAlgorithms() ? 1 : 0)
        | (c.deterministicAlgorithmsWarnOnly() ? 2 : 0)
        | (c.deterministicCuDNN() ? 4 : 0)
        | (c.deterministicMkldnn() ? 8 : 0)
        | (c.deterministicFillUninitializedMemory() ? 16 : 0);
  )
  return 0;
}

extern "C" void at_backend_set_determinism(int flags) {
  PROTECT(
    auto& c = at::globalContext();
    c.setDeterministicAlgorithms(flags & 1, flags & 2);
    c.setDeterministicCuDNN(flags & 4);
    c.setDeterministicMkldnn(flags & 8);
    c.setDeterministicFillUninitializedMemory(flags & 16);
  )
}

extern "C" int at_backend_float32_matmul_precision() {
  PROTECT(return static_cast<int>(at::globalContext().float32MatmulPrecision());)
  return -1;
}

extern "C" void at_backend_set_float32_matmul_precision(int mode) {
  static constexpr const char* names[] = {"highest", "high", "medium"};
  PROTECT(
    TORCH_CHECK(mode >= 0 && mode <= 2, "invalid float32 matmul precision");
    at::globalContext().setFloat32MatmulPrecision(names[mode]);
  )
}

extern "C" int at_backend_float32_precision(int backend, int op) {
  PROTECT(return static_cast<int>(at::globalContext().float32Precision(
      static_cast<at::Float32Backend>(backend), static_cast<at::Float32Op>(op)));)
  return -1;
}

extern "C" void at_backend_set_float32_precision(int backend, int op, int precision) {
  PROTECT(at::globalContext().setFloat32Precision(
      static_cast<at::Float32Backend>(backend), static_cast<at::Float32Op>(op),
      static_cast<at::Float32Precision>(precision));)
}

extern "C" int at_backend_reduction_precision(bool bf16) {
  PROTECT(
    auto& c = at::globalContext();
    return static_cast<int>(bf16 ? c.allowBF16ReductionCuBLAS() : c.allowFP16ReductionCuBLAS());
  )
  return -1;
}

extern "C" void at_backend_set_reduction_precision(bool bf16, int mode) {
  PROTECT(
    TORCH_CHECK(mode >= 0 && mode <= 2, "invalid reduced precision mode");
    auto& c = at::globalContext();
    if (bf16) c.setAllowBF16ReductionCuBLAS(mode == 0, mode != 2);
    else c.setAllowFP16ReductionCuBLAS(mode == 0, mode != 2);
  )
}

extern "C" bool at_backend_allow_reduced_precision_sdpa() {
  PROTECT(return at::globalContext().allowFP16BF16ReductionMathSDP();)
  return false;
}

extern "C" void at_backend_set_allow_reduced_precision_sdpa(bool allow) {
  PROTECT(at::globalContext().setAllowFP16BF16ReductionMathSDP(allow);)
}
