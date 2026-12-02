#include "torch_api.h"

namespace {
constexpr int xpu_base = -0x1000;
constexpr int mtia_base = -0x2000;
constexpr int max_index = std::numeric_limits<c10::DeviceIndex>::max();
}

at::Device device_of_int(int d) {
  switch (d) {
    case -1: return at::Device(at::kCPU);
    case -2: return at::Device(at::kMPS);
    case -3: return at::Device(at::kVulkan);
    case -4: return at::Device(at::kMeta);
  }
  if (d >= 0 && d <= max_index)
    return at::Device(at::kCUDA, static_cast<c10::DeviceIndex>(d));
  if (d >= xpu_base && d <= xpu_base + max_index)
    return at::Device(at::kXPU, static_cast<c10::DeviceIndex>(d - xpu_base));
  if (d >= mtia_base && d <= mtia_base + max_index)
    return at::Device(at::kMTIA, static_cast<c10::DeviceIndex>(d - mtia_base));
  TORCH_CHECK(false, "invalid device index or encoding: ", d);
}

int int_of_device(at::Device device) {
  const int index = std::max(0, static_cast<int>(device.index()));
  switch (device.type()) {
    case at::kCPU: return -1;
    case at::kMPS: return -2;
    case at::kVulkan: return -3;
    case at::kMeta: return -4;
    case at::kCUDA: return index;
    case at::kXPU: return xpu_base + index;
    case at::kMTIA: return mtia_base + index;
    default: TORCH_CHECK(false, "unsupported rth device: ", device);
  }
}
