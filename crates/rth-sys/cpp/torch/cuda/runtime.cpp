#include "torch_api.h"

#include <algorithm>

#ifdef RTH_CUDA_RUNTIME
#include <ATen/cuda/CUDAContextLight.h>
#include <ATen/cuda/CUDAGeneratorImpl.h>
#include <ATen/cuda/CUDAGraph.h>
#include <c10/cuda/CUDACachingAllocator.h>
#endif

namespace {
struct Stat {
  int64_t current, peak, allocated, freed;
};

struct MemoryStats {
  Stat allocation[3];
  Stat segment[3];
  Stat active[3];
  Stat inactive_split[3];
  Stat allocated_bytes[3];
  Stat reserved_bytes[3];
  Stat active_bytes[3];
  Stat inactive_split_bytes[3];
  Stat requested_bytes[3];
  Stat oversize_allocations, oversize_segments;
  int64_t allocation_retries, oom_count, stream_sync_count;
  int64_t device_allocations, device_frees, max_split_size;
};

struct DeviceProperties {
  char name[256];
  uint64_t total_memory, shared_memory_per_block, shared_memory_per_multiprocessor;
  int32_t major, minor, multiprocessor_count, warp_size, max_threads_per_block;
  int32_t max_threads_per_multiprocessor, registers_per_block, l2_cache_size;
  int32_t max_threads_dim[3], max_grid_size[3];
  int32_t integrated, concurrent_kernels, unified_addressing;
};

#ifdef RTH_CUDA_RUNTIME
namespace cuda_allocator = c10::cuda::CUDACachingAllocator;

c10::DeviceIndex checked_device(int device) {
  TORCH_CHECK(device >= 0 && device < torch::cuda::device_count(),
              "invalid CUDA device index: ", device);
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
  return static_cast<c10::DeviceIndex>(device);
}

Stat convert(const c10::CachingAllocator::Stat& s) {
  return {s.current, s.peak, s.allocated, s.freed};
}

void convert(Stat (&out)[3], const c10::CachingAllocator::StatArray& in) {
  static_assert(std::tuple_size_v<c10::CachingAllocator::StatArray> == 3);
  std::transform(in.begin(), in.end(), out, [](const auto& s) { return convert(s); });
}

at::cuda::CUDAGraph& graph(void* handle) {
  return *static_cast<at::cuda::CUDAGraph*>(handle);
}
#else
void unavailable() {
  TORCH_CHECK(false, "CUDA runtime bindings require CUDA LibTorch and CUDA toolkit headers");
}
#endif
}

extern "C" bool at_cuda_runtime_available() {
#ifdef RTH_CUDA_RUNTIME
  return torch::cuda::is_available();
#else
  return false;
#endif
}

extern "C" void at_cuda_device_properties(int device, DeviceProperties* out) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(
    const auto& p = *at::cuda::getDeviceProperties(checked_device(device));
    std::copy_n(p.name, sizeof(out->name), out->name);
    out->total_memory = p.totalGlobalMem;
    out->shared_memory_per_block = p.sharedMemPerBlock;
    out->shared_memory_per_multiprocessor = p.sharedMemPerMultiprocessor;
    out->major = p.major;
    out->minor = p.minor;
    out->multiprocessor_count = p.multiProcessorCount;
    out->warp_size = p.warpSize;
    out->max_threads_per_block = p.maxThreadsPerBlock;
    out->max_threads_per_multiprocessor = p.maxThreadsPerMultiProcessor;
    out->registers_per_block = p.regsPerBlock;
    out->l2_cache_size = p.l2CacheSize;
    std::copy_n(p.maxThreadsDim, 3, out->max_threads_dim);
    std::copy_n(p.maxGridSize, 3, out->max_grid_size);
    out->integrated = p.integrated;
    out->concurrent_kernels = p.concurrentKernels;
    out->unified_addressing = p.unifiedAddressing;
  )
#else
  PROTECT(unavailable();)
#endif
}

extern "C" void at_cuda_memory_stats(int device, MemoryStats* out) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(
    const auto s = cuda_allocator::getDeviceStats(checked_device(device));
    convert(out->allocation, s.allocation);
    convert(out->segment, s.segment);
    convert(out->active, s.active);
    convert(out->inactive_split, s.inactive_split);
    convert(out->allocated_bytes, s.allocated_bytes);
    convert(out->reserved_bytes, s.reserved_bytes);
    convert(out->active_bytes, s.active_bytes);
    convert(out->inactive_split_bytes, s.inactive_split_bytes);
    convert(out->requested_bytes, s.requested_bytes);
    out->oversize_allocations = convert(s.oversize_allocations);
    out->oversize_segments = convert(s.oversize_segments);
    out->allocation_retries = s.num_alloc_retries;
    out->oom_count = s.num_ooms;
    out->stream_sync_count = s.num_sync_all_streams;
    out->device_allocations = s.num_device_alloc;
    out->device_frees = s.num_device_free;
    out->max_split_size = s.max_split_size;
  )
#else
  PROTECT(unavailable();)
#endif
}

extern "C" void at_cuda_empty_cache() {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(if (cuda_allocator::get()->initialized()) cuda_allocator::emptyCache();)
#else
  PROTECT(unavailable();)
#endif
}

extern "C" void at_cuda_reset_memory_stats(int device, bool peaks) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(
    auto index = checked_device(device);
    if (peaks) cuda_allocator::resetPeakStats(index);
    else cuda_allocator::resetAccumulatedStats(index);
  )
#else
  PROTECT(unavailable();)
#endif
}

extern "C" double at_cuda_memory_fraction(int device) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(return cuda_allocator::getMemoryFraction(checked_device(device));)
#else
  PROTECT(unavailable();)
#endif
  return 0.;
}

extern "C" void at_cuda_set_memory_fraction(int device, double fraction) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(cuda_allocator::setMemoryFraction(fraction, checked_device(device));)
#else
  PROTECT(unavailable();)
#endif
}

extern "C" void* at_cuda_graph_new() {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(
    TORCH_CHECK(torch::cuda::is_available(), "CUDA graph requires an available CUDA device");
    return new at::cuda::CUDAGraph();
  )
#else
  PROTECT(unavailable();)
#endif
  return nullptr;
}

extern "C" void at_cuda_graph_free(void* handle) {
#ifdef RTH_CUDA_RUNTIME
  delete static_cast<at::cuda::CUDAGraph*>(handle);
#endif
}

extern "C" void at_cuda_graph_capture_begin(void* handle, int mode) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(
    graph(handle).capture_begin({0, 0}, static_cast<cudaStreamCaptureMode>(mode));
  )
#else
  PROTECT(unavailable();)
#endif
}

extern "C" void at_cuda_graph_capture_end(void* handle) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(graph(handle).capture_end();)
#else
  PROTECT(unavailable();)
#endif
}

extern "C" void at_cuda_graph_replay(void* handle) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(graph(handle).replay();)
#else
  PROTECT(unavailable();)
#endif
}

extern "C" void at_cuda_graph_reset(void* handle) {
#ifdef RTH_CUDA_RUNTIME
  PROTECT(graph(handle).reset();)
#else
  PROTECT(unavailable();)
#endif
}
