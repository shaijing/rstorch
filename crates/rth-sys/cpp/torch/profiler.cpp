#include "torch_api.h"

#include <ATen/record_function.h>
#include <torch/csrc/autograd/profiler_kineto.h>

#if defined(__linux__) && __has_include(<kineto/libkineto.h>)
#include <kineto/libkineto.h>

#pragma weak libkineto_init
namespace libkineto {
extern LibkinetoApi& api() __attribute__((weak));
}
#define RTH_CAN_INIT_KINETO
#endif

namespace {
namespace profiler = torch::autograd::profiler;

struct RecordRegion {
  std::string name;
  at::RecordFunction function{at::RecordScope::USER_SCOPE};

  explicit RecordRegion(const char* label) : name(label) {
    if (function.isActive()) {
      function.before(std::string_view(name));
    }
  }
};
}  // namespace

extern "C" {

void at_profiler_start(bool cpu, bool cuda) {
  PROTECT(
    TORCH_CHECK(cpu || cuda, "at least one profiler activity is required");
    TORCH_CHECK(!profiler::profilerEnabled(), "a PyTorch profiler is already active");
    std::set<profiler::ActivityType> activities;
    if (cpu) {
      activities.insert(profiler::ActivityType::CPU);
    }
    if (cuda) {
      TORCH_CHECK(at::getNumGPUs() > 0, "CUDA profiling requires an available CUDA device");
      activities.insert(profiler::ActivityType::CUDA);
    }
#ifdef RTH_CAN_INIT_KINETO
    // Kineto's first initialization determines whether later sessions can use CUPTI.
    // Initialize it with CUDA support even if the first session requests CPU only.
    if (libkineto_init && libkineto::api && !libkineto::api().isProfilerRegistered() &&
        at::hasCUDA() && at::getNumGPUs() > 0) {
      libkineto_init(/*cpuOnly=*/false, /*logOnError=*/false);
    }
#endif
    const profiler::ProfilerConfig config(profiler::ProfilerState::KINETO);
    profiler::prepareProfiler(config, activities);
    profiler::enableProfiler(config, activities);
  )
}

void* at_profiler_stop() {
  PROTECT(return profiler::disableProfiler().release();)
  return nullptr;
}

void at_profiler_export(void* trace, const char* path) {
  PROTECT(static_cast<profiler::ProfilerResult*>(trace)->save(path);)
}

void at_profiler_trace_free(void* trace) {
  delete static_cast<profiler::ProfilerResult*>(trace);
}

void* at_profiler_record(const char* name) {
  PROTECT(return new RecordRegion(name);)
  return nullptr;
}

void at_profiler_record_end(void* region) {
  delete static_cast<RecordRegion*>(region);
}

}  // extern "C"
