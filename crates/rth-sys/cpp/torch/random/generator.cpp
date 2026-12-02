#include "torch_api.h"

#include <ATen/CPUGeneratorImpl.h>
#include <mutex>

void at_manual_seed(int64_t seed) { PROTECT(torch::manual_seed(seed);) }

generator at_generator_new(int device, uint64_t seed, int use_default) {
  PROTECT(
    auto d = device_of_int(device);
    auto& context = at::globalContext();
    if (use_default) return new at::Generator(context.defaultGenerator(d));
    if (d.is_cpu()) return new at::Generator(at::detail::createCPUGenerator(seed));
    context.lazyInitDevice(d.type());
    auto gen = context.getAcceleratorHooksInterface(d.type()).getNewGenerator(d.index());
    gen.set_current_seed(seed);
    return new at::Generator(std::move(gen));
  )
  return nullptr;
}

void at_generator_free(generator gen) { delete gen; }

void at_generator_seed(generator gen, uint64_t seed) {
  PROTECT(std::scoped_lock lock(gen->mutex()); gen->set_current_seed(seed);)
}

tensor at_generator_get_state(generator gen) {
  PROTECT(std::scoped_lock lock(gen->mutex()); return new torch::Tensor(gen->get_state());)
  return nullptr;
}

void at_generator_set_state(generator gen, tensor state) {
  PROTECT(
    auto aligned = state->clone();
    std::scoped_lock lock(gen->mutex());
    gen->set_state(aligned);
  )
}
