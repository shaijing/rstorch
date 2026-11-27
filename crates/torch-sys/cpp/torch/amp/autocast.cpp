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

bool at_autocast_is_enabled() {
  PROTECT(return at::autocast::is_enabled();)
  return -1;
}

bool at_autocast_set_enabled(bool b) {
  PROTECT(bool is_enabled = at::autocast::is_enabled();
          at::autocast::set_enabled(b); return is_enabled;)
  return -1;
}
