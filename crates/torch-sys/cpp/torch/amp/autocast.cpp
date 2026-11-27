#include "torch_api.h"

#include <ATen/autocast_mode.h>

void at_autocast_clear_cache() { at::autocast::clear_cache(); }

int at_autocast_decrement_nesting() {
  PROTECT(return at::autocast::decrement_nesting();)
  return -1;
}

int at_autocast_increment_nesting() {
  PROTECT(return at::autocast::increment_nesting();)
  return -1;
}

int at_autocast_is_enabled() {
  PROTECT(return at::autocast::is_autocast_enabled(at::kCUDA);)
  return -1;
}

int at_autocast_set_enabled(int enabled) {
  PROTECT(bool is_enabled = at::autocast::is_autocast_enabled(at::kCUDA);
          at::autocast::set_autocast_enabled(at::kCUDA, enabled != 0);
          return is_enabled;)
  return -1;
}

void at_autocast_enter(int device, int dtype, int enabled, int cache_enabled,
                       at_autocast_state *previous) {
  namespace amp = at::autocast;
  PROTECT(
    const auto device_type = device_of_int(device).type();
    TORCH_CHECK(amp::is_autocast_available(device_type),
                "autocast is unavailable for ", device_type);
    TORCH_CHECK(dtype == -1 || dtype == static_cast<int>(at::kHalf) ||
                    dtype == static_cast<int>(at::kBFloat16),
                "autocast dtype must be Half or BFloat16");

    previous->dtype = static_cast<int>(amp::get_autocast_dtype(device_type));
    previous->enabled = amp::is_autocast_enabled(device_type);
    previous->cache_enabled = amp::is_autocast_cache_enabled();

    amp::set_autocast_enabled(device_type, enabled != 0);
    if (dtype != -1) {
      amp::set_autocast_dtype(device_type, static_cast<at::ScalarType>(dtype));
    }
    amp::increment_nesting();
    if (cache_enabled != -1) {
      amp::set_autocast_cache_enabled(cache_enabled != 0);
    }
  )
}

void at_autocast_exit(int device, const at_autocast_state *previous) {
  namespace amp = at::autocast;
  PROTECT(
    const auto device_type = device_of_int(device).type();
    if (amp::decrement_nesting() == 0) {
      amp::clear_cache();
    }
    amp::set_autocast_enabled(device_type, previous->enabled != 0);
    amp::set_autocast_dtype(device_type, static_cast<at::ScalarType>(previous->dtype));
    amp::set_autocast_cache_enabled(previous->cache_enabled != 0);
  )
}
