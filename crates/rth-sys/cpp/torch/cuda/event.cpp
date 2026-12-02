#include "torch_api.h"

torch_event at_cuda_event_new(int timing) {
  PROTECT(return new c10::Event(c10::DeviceType::CUDA,
      timing ? c10::EventFlag::BACKEND_DEFAULT : c10::EventFlag::PYTORCH_DEFAULT);)
  return nullptr;
}

void at_cuda_event_free(torch_event event) { delete event; }

void at_cuda_event_record(torch_event event, torch_stream stream) {
  PROTECT(event->record(*stream);)
}

void at_cuda_event_wait(torch_event event, torch_stream stream) {
  PROTECT(event->block(*stream);)
}

int at_cuda_event_query(torch_event event) {
  PROTECT(return event->query();)
  return 0;
}

void at_cuda_event_synchronize(torch_event event) { PROTECT(event->synchronize();) }

double at_cuda_event_elapsed(torch_event start, torch_event end) {
  PROTECT(
    TORCH_CHECK(start->flag() == c10::EventFlag::BACKEND_DEFAULT &&
        end->flag() == c10::EventFlag::BACKEND_DEFAULT, "both events must enable timing");
    TORCH_CHECK(start->device_index() == end->device_index(), "events must be on the same device");
    return start->elapsedTime(*end);
  )
  return 0;
}
