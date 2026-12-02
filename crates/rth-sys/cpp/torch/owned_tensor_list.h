#pragma once

#include <cstdlib>
#include <memory>
#include <new>
#include <vector>

template <typename Tensor> struct OwnedTensorListDeleter {
  void operator()(Tensor **list) const noexcept {
    if (list) {
      for (auto item = list; *item != nullptr; ++item)
        delete *item;
      std::free(list);
    }
  }
};

template <typename Tensor>
std::unique_ptr<Tensor *[], OwnedTensorListDeleter<Tensor>>
pack_owned_tensor_list(const std::vector<Tensor> &tensors) {
  std::unique_ptr<Tensor *[], OwnedTensorListDeleter<Tensor>> list(
      static_cast<Tensor **>(std::calloc(tensors.size() + 1, sizeof(Tensor *))));
  if (!list)
    throw std::bad_alloc();
  for (std::size_t i = 0; i < tensors.size(); ++i)
    list[i] = new Tensor(tensors[i]);
  return list;
}
