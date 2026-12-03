#include "torch_api.h"

#if __has_include(<torch/csrc/inductor/aoti_package/model_package_loader.h>) && \
    !defined(C10_MOBILE) && !defined(__ANDROID__)
#include <torch/csrc/inductor/aoti_package/model_package_loader.h>
#define RTH_HAS_AOTI_PACKAGE_LOADER
using PackageLoader = torch::inductor::AOTIModelPackageLoader;
#endif

using AotiOutputs = std::vector<at::Tensor>;

extern "C" {

void* at_aoti_package_load(const char* path, const char* name) {
#ifdef RTH_HAS_AOTI_PACKAGE_LOADER
  PROTECT(return new PackageLoader(path, name);)
#else
  PROTECT(TORCH_CHECK(false, "AOTInductor model package loading is unavailable in this LibTorch build");)
#endif
  return nullptr;
}

void at_aoti_package_free(void* package) {
#ifdef RTH_HAS_AOTI_PACKAGE_LOADER
  delete static_cast<PackageLoader*>(package);
#endif
}

void* at_aoti_package_run(void* package, const at::Tensor* const* inputs,
                          size_t count, size_t* output_count) {
#ifdef RTH_HAS_AOTI_PACKAGE_LOADER
  PROTECT(
    std::vector<at::Tensor> args;
    args.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      TORCH_CHECK(inputs[i]->defined(), "undefined AOTInductor input at index ", i);
      args.push_back(*inputs[i]);
    }
    auto outputs = std::make_unique<AotiOutputs>(
        static_cast<PackageLoader*>(package)->run(args));
    *output_count = outputs->size();
    return outputs.release();
  )
#else
  PROTECT(TORCH_CHECK(false, "AOTInductor model package execution is unavailable in this LibTorch build");)
#endif
  return nullptr;
}

tensor at_aoti_outputs_take(void* outputs, size_t index) {
  PROTECT(return new at::Tensor(std::move(static_cast<AotiOutputs*>(outputs)->at(index)));)
  return nullptr;
}

void at_aoti_outputs_free(void* outputs) {
  delete static_cast<AotiOutputs*>(outputs);
}

}  // extern "C"
