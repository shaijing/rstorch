#pragma once
#include "owned_tensor_list.h"
#include <stdexcept>
#include <tuple>

inline bool failed = false;
#define PROTECT(...) try { __VA_ARGS__ } catch (const std::exception &) { failed = true; }

namespace torch {
struct Tensor {
  static inline int live = 0;
  static inline int copies_left = -1;
  Tensor() { ++live; }
  Tensor(Tensor &&) noexcept { ++live; }
  Tensor(const Tensor &) {
    if (copies_left == 0)
      throw std::bad_alloc();
    if (copies_left > 0)
      --copies_left;
    ++live;
  }
  ~Tensor() { --live; }
};

inline auto atomic(const Tensor &) {
  return std::tuple{Tensor{}, std::vector<Tensor>(2), 5};
}

inline auto lists(const Tensor &) { return std::vector<Tensor>(2); }
}

using tensor = torch::Tensor *;
inline auto pack_tensor_list(const std::vector<torch::Tensor> &tensors) {
  return pack_owned_tensor_list(tensors);
}

inline int64_t concrete_size(int) { throw std::runtime_error("non-concrete size"); }
