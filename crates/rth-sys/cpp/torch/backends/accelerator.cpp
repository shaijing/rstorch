#include "torch_api.h"
#include "allocator.h"

#include <ATen/core/CachingHostAllocator.h>
#include <c10/core/impl/VirtualGuardImpl.h>
#include <torch/version.h>

namespace {
c10::DeviceIndex checked_index(int index) {
  if (index < 0) index = std::max(0, int(at::accelerator::getDeviceIndex()));
  TORCH_CHECK(index >= 0 && index < at::accelerator::deviceCount(),
              "accelerator device index out of range: ", index);
  return static_cast<c10::DeviceIndex>(index);
}

void empty_host_cache([[maybe_unused]] at::DeviceType type) {
#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR < 12
  at::getHostAllocator(type)->empty_cache();
#else
  at::accelerator::emptyHostCache();
#endif
}
}

extern "C" int at_accelerator_current(bool require_available) {
  PROTECT(
    const auto backend = at::accelerator::getAccelerator();
    if (!backend || (require_available && at::accelerator::deviceCount() == 0)) return -6;
    return int_of_device(at::Device(*backend));
  )
  return -6;
}

extern "C" int at_accelerator_device_count() {
  PROTECT(return at::accelerator::deviceCount();)
  return 0;
}

extern "C" int at_accelerator_device_index() {
  PROTECT(return checked_index(-1);)
  return -1;
}

extern "C" void at_accelerator_set_device(int index) {
  PROTECT(at::accelerator::setDeviceIndex(checked_index(index));)
}

extern "C" void at_accelerator_synchronize(int index) {
  PROTECT(at::accelerator::synchronizeDevice(checked_index(index));)
}

extern "C" torch_stream at_accelerator_stream(int index, int source, bool high_priority) {
  PROTECT(
    const auto type = at::accelerator::getAccelerator(true).value();
    const c10::Device device(type, checked_index(index));
    c10::impl::VirtualGuardImpl guard(type);
    switch (source) {
      case 0: return new c10::Stream(guard.getStream(device));
      case 1: return new c10::Stream(guard.getDefaultStream(device));
      case 2: return new c10::Stream(guard.getStreamFromGlobalPool(device, high_priority));
      default: TORCH_CHECK(false, "invalid accelerator stream source");
    }
  )
  return nullptr;
}

extern "C" int at_accelerator_stream_device(torch_stream stream) {
  PROTECT(return int_of_device(stream->device());)
  return -5;
}

extern "C" void at_accelerator_set_stream(torch_stream stream) {
  PROTECT(at::accelerator::setCurrentStream(*stream);)
}

extern "C" void at_accelerator_empty_cache(bool host) {
  PROTECT(
    const auto type = at::accelerator::getAccelerator();
    if (!type || at::accelerator::deviceCount() == 0) return;
    if (host) empty_host_cache(*type);
    else at::accelerator::emptyCache();
  )
}

extern "C" void at_accelerator_memory_stats(int index, rth::allocator::MemoryStats* out) {
  PROTECT(
    auto device = checked_index(index);
    at::globalContext().lazyInitDevice(at::accelerator::getAccelerator(true).value());
    rth::allocator::copy_stats(*out, at::accelerator::getDeviceStats(device));
  )
}

extern "C" void at_accelerator_memory_info(int index, uint64_t* free, uint64_t* total) {
  PROTECT(
    auto device = checked_index(index);
    at::globalContext().lazyInitDevice(at::accelerator::getAccelerator(true).value());
    const auto info = at::accelerator::getMemoryInfo(device);
    *free = info.first;
    *total = info.second;
  )
}

extern "C" void at_accelerator_reset_memory_stats(int index, bool peak) {
  PROTECT(
    auto device = checked_index(index);
    at::globalContext().lazyInitDevice(at::accelerator::getAccelerator(true).value());
    if (peak) at::accelerator::resetPeakStats(device);
    else at::accelerator::resetAccumulatedStats(device);
  )
}

extern "C" uint64_t at_accelerator_dtype_mask(int index) {
  PROTECT(
    const auto capability = at::accelerator::getDeviceCapability(checked_index(index));
    uint64_t mask = 0;
    capability.forEachSupportedScalarType([&](at::ScalarType type) {
      auto bit = static_cast<unsigned>(type);
      if (bit < 64) mask |= (uint64_t(1) << bit);
    });
    return mask;
  )
  return 0;
}
