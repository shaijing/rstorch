#pragma once

#include <ATen/DeviceAccelerator.h>
#include <algorithm>

namespace rth::allocator {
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

inline Stat convert(const c10::CachingAllocator::Stat& s) {
  return {s.current, s.peak, s.allocated, s.freed};
}

inline void convert(Stat (&out)[3], const c10::CachingAllocator::StatArray& in) {
  static_assert(std::tuple_size_v<c10::CachingAllocator::StatArray> == 3);
  std::transform(in.begin(), in.end(), out, [](const auto& s) { return convert(s); });
}

inline void copy_stats(MemoryStats& out, const c10::CachingDeviceAllocator::DeviceStats& s) {
  convert(out.allocation, s.allocation);
  convert(out.segment, s.segment);
  convert(out.active, s.active);
  convert(out.inactive_split, s.inactive_split);
  convert(out.allocated_bytes, s.allocated_bytes);
  convert(out.reserved_bytes, s.reserved_bytes);
  convert(out.active_bytes, s.active_bytes);
  convert(out.inactive_split_bytes, s.inactive_split_bytes);
  convert(out.requested_bytes, s.requested_bytes);
  out.oversize_allocations = convert(s.oversize_allocations);
  out.oversize_segments = convert(s.oversize_segments);
  out.allocation_retries = s.num_alloc_retries;
  out.oom_count = s.num_ooms;
  out.stream_sync_count = s.num_sync_all_streams;
  out.device_allocations = s.num_device_alloc;
  out.device_frees = s.num_device_free;
  out.max_split_size = s.max_split_size;
}
}
