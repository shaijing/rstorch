#include "torch_api.h"

void at_set_qengine(int qengine_id) {
  PROTECT(
      at::QEngine qengine = at::QEngine::NoQEngine; switch (qengine_id) {
        case 0:
          break;
        case 1:
          qengine = at::QEngine::FBGEMM;
          break;
        case 2:
          qengine = at::QEngine::QNNPACK;
          break;
      } auto qengines = at::globalContext().supportedQEngines();
      if (std::find(qengines.begin(), qengines.end(), qengine) !=
          qengines.end()) {
        at::globalContext().setQEngine(qengine);
      } else throw std::invalid_argument("unsupported qengine");)
}

bool at_context_has_openmp() {
  PROTECT(return at::globalContext().hasOpenMP();)
  return 0;
}

bool at_context_has_mkl() {
  PROTECT(return at::globalContext().hasMKL();)
  return 0;
}

bool at_context_has_lapack() {
  PROTECT(return at::globalContext().hasLAPACK();)
  return 0;
}

bool at_context_has_mkldnn() {
  PROTECT(return at::globalContext().hasMKLDNN();)
  return 0;
}

bool at_context_has_magma() {
  PROTECT(return at::globalContext().hasMAGMA();)
  return 0;
}

bool at_context_has_cuda() {
  PROTECT(return at::globalContext().hasCUDA();)
  return 0;
}

bool at_context_has_cudart() {
  PROTECT(return at::globalContext().hasCUDART();)
  return 0;
}

bool at_context_has_cudnn() {
  PROTECT(return at::globalContext().hasCuDNN();)
  return 0;
}

int64_t at_context_version_cudnn() {
  PROTECT(return at::globalContext().versionCuDNN();)
  return 0;
}

int64_t at_context_version_cudart() {
  PROTECT(return at::globalContext().versionCUDART();)
  return 0;
}

bool at_context_has_cusolver() {
  PROTECT(return at::globalContext().hasCuSOLVER();)
  return 0;
}

bool at_context_has_hip() {
  PROTECT(return at::globalContext().hasHIP();)
  return 0;
}

bool at_context_has_ipu() {
  PROTECT(return at::globalContext().hasIPU();)
  return 0;
}

bool at_context_has_xla() {
  PROTECT(return at::globalContext().hasXLA();)
  return 0;
}

bool at_context_has_lazy() {
  PROTECT(return at::globalContext().hasLazy();)
  return 0;
}

bool at_context_has_mps() {
  PROTECT(return at::globalContext().hasMPS();)
  return 0;
}
