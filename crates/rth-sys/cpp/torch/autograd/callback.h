#pragma once

#include "torch_api.h"

using release_callback = void (*)(void *);

extern "C" void at_autograd_callback_error(void *, const char *, size_t);
extern "C" bool at_autograd_append_tensor(void *, tensor, void *);

inline void check_rust_autograd_callback(bool success, const std::string &error) {
  TORCH_CHECK(success, error.empty() ? "Rust autograd callback failed" : error);
}
