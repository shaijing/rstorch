#include "torch_api.h"

#include <c10/core/StreamGuard.h>
#include <c10/core/impl/VirtualGuardImpl.h>

torch_stream at_cuda_stream_new(int index, int source, int high_priority) {
  PROTECT(
    c10::impl::VirtualGuardImpl cuda(c10::DeviceType::CUDA);
    TORCH_CHECK(index >= 0 && index < cuda.deviceCount(), "invalid CUDA device index: ", index);
    const auto device = c10::Device(c10::DeviceType::CUDA, index);
    switch (source) {
      case 0: return new c10::Stream(cuda.getStream(device));
      case 1: return new c10::Stream(cuda.getDefaultStream(device));
      case 2: return new c10::Stream(cuda.getStreamFromGlobalPool(device, high_priority != 0));
      default: TORCH_CHECK(false, "invalid stream source");
    }
  )
  return nullptr;
}

void at_cuda_stream_free(torch_stream stream) { delete stream; }

void *at_cuda_stream_guard(torch_stream stream) {
  PROTECT(return new c10::StreamGuard(*stream);)
  return nullptr;
}

void at_cuda_stream_unguard(void *guard) { delete static_cast<c10::StreamGuard *>(guard); }

int at_cuda_stream_query(torch_stream stream) {
  PROTECT(return stream->query();)
  return 0;
}

void at_cuda_stream_synchronize(torch_stream stream) { PROTECT(stream->synchronize();) }

void *at_cuda_stream_raw(torch_stream stream) {
  PROTECT(return stream->native_handle();)
  return nullptr;
}
