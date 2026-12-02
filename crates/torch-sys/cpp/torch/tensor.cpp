#include "torch_api.h"

#include <ATen/EmptyTensor.h>
#include <algorithm>
#include <cstring>

void TensorListDeleter::operator()(tensor *list) const noexcept {
  if (list) {
    for (tensor *item = list; *item != nullptr; ++item)
      delete *item;
    free(list);
  }
}

std::unique_ptr<tensor[], TensorListDeleter> pack_tensor_list(const std::vector<torch::Tensor>& tensors) {
  std::unique_ptr<tensor[], TensorListDeleter> list(
      static_cast<tensor *>(calloc(tensors.size() + 1, sizeof(tensor))));
  if (!list) throw std::bad_alloc();
  for (size_t i = 0; i < tensors.size(); ++i)
    list[i] = new torch::Tensor(tensors[i]);
  return list;
}

vector<torch::Tensor> of_carray_tensor(torch::Tensor **vs, int len) {
  vector<torch::Tensor> result;
  for (int i = 0; i < len; ++i)
    result.push_back(*(vs[i]));
  return result;
}

vector<torch::Scalar> of_carray_scalar(const scalar *values, int len) {
  vector<torch::Scalar> result;
  result.reserve(len);
  for (int i = 0; i < len; ++i)
    result.push_back(*values[i]);
  return result;
}

c10::List<c10::optional<torch::Tensor>> of_carray_tensor_opt(torch::Tensor **vs,
                                                             int len) {
  vector<c10::optional<torch::Tensor>> result;
  for (int i = 0; i < len; ++i) {
    result.push_back(vs[i] != nullptr ? c10::optional<torch::Tensor>(*(vs[i]))
                                      : c10::nullopt);
  }
  return c10::List<c10::optional<torch::Tensor>>(result);
}

tensor at_new_tensor() {
  PROTECT(return new torch::Tensor();)
  return nullptr;
}

tensor at_tensor_of_blob(void *data, int64_t *dims, size_t ndims,
                         int64_t *strides, size_t nstrides, int type,
                         int device) {
  PROTECT(
      at::TensorOptions blobOptions = at::TensorOptions()
                                          .device(device_of_int(device))
                                          .dtype(torch::ScalarType(type));
      if (nstrides == 0) {
        return new torch::Tensor(
            torch::for_blob(data, torch::IntArrayRef(dims, ndims))
                .options(blobOptions)
                .make_tensor());
      } else {
        return new torch::Tensor(torch::from_blob(
            data, torch::IntArrayRef(dims, ndims),
            torch::IntArrayRef(strides, nstrides), blobOptions));
      })

  return nullptr;
}

tensor at_tensor_of_data(void *vs, int64_t *dims, size_t ndims,
                         size_t element_size_in_bytes, int type) {
  PROTECT(
      auto tensor = at::detail::empty_cpu(
          torch::IntArrayRef(dims, ndims), at::TensorOptions().dtype(torch::ScalarType(type)));
      if ((int64_t)element_size_in_bytes != tensor.element_size()) throw std::
          invalid_argument("incoherent element sizes in bytes");
      void *tensor_data = tensor.data_ptr();
      memcpy(tensor_data, vs, tensor.numel() * element_size_in_bytes);
      return new torch::Tensor(std::move(tensor));)
  return nullptr;
}

void at_copy_data(tensor tensor, void *vs, size_t numel,
                  size_t elt_size_in_bytes) {
  PROTECT(
      if ((int64_t)elt_size_in_bytes != tensor->element_size()) throw std::
          invalid_argument("incoherent element sizes in bytes");
      if ((int64_t)numel > tensor->numel()) throw std::invalid_argument(
          "target numel is larger than tensor numel");
      if (tensor->device().type() != at::kCPU) {
        torch::Tensor tmp_tensor = tensor->to(at::kCPU).contiguous();
        void *tensor_data = tmp_tensor.data_ptr();
        memcpy(vs, tensor_data, numel * elt_size_in_bytes);
      } else {
        auto tmp_tensor = tensor->contiguous();
        void *tensor_data = tmp_tensor.data_ptr();
        memcpy(vs, tensor_data, numel * elt_size_in_bytes);
      })
}

tensor at_shallow_clone(tensor t) {
  PROTECT(return new torch::Tensor(*t);)
  return nullptr;
}

void *at_data_ptr(tensor t) {
  PROTECT(return t->data_ptr();)
  return nullptr;
}

int at_defined(tensor t) {
  PROTECT(return t->defined();)
  return -1;
}

int at_is_mkldnn(tensor t) {
  PROTECT(return t->is_mkldnn();)
  return -1;
}

int at_is_sparse(tensor t) {
  PROTECT(return t->is_sparse();)
  return -1;
}

int at_is_contiguous(tensor t) {
  PROTECT(return t->is_contiguous();)
  return -1;
}

size_t at_dim(tensor t) {
  PROTECT(return t->dim();)
  return -1;
}

void at_shape(tensor t, int64_t *dims) {
  PROTECT(int i = 0; for (int64_t dim : t->sizes()) dims[i++] = dim;)
}

void at_stride(tensor t, int64_t *dims) {
  PROTECT(int i = 0; for (int64_t dim : t->strides()) dims[i++] = dim;)
}

int at_scalar_type(tensor t) {
  PROTECT(return static_cast<int>(t->scalar_type());)
  return -1;
}

int at_device(tensor t) {
  PROTECT(auto device = t->device(); if (device.type() == at::kCPU) return -1;
          if (device.type() == at::kMPS) return -2;
          if (device.type() == at::kVulkan) return -3;
          if (device.type() == at::kCUDA) return device.index();)
  return -2;
}

tensor at_get(tensor t, int index) {
  PROTECT(return new torch::Tensor((*t)[index]);)
  return nullptr;
}

template <typename T>
T at_value_at_indexes(tensor t, int64_t *indexes, int indexes_len) {
  PROTECT(torch::Tensor tensor = *t; for (int i = 0; i < indexes_len; ++i) {
    tensor = tensor[indexes[i]];
  } return tensor.item<T>();)
  return T();
}

double at_double_value_at_indexes(tensor t, int64_t *indexes, int indexes_len) {
  return at_value_at_indexes<double>(t, indexes, indexes_len);
}

int64_t at_int64_value_at_indexes(tensor t, int64_t *indexes, int indexes_len) {
  return at_value_at_indexes<int64_t>(t, indexes, indexes_len);
}

template <typename T>
void at_set_value_at_indexes(tensor t, int *indexes, int indexes_len, T v) {
  PROTECT(torch::Tensor tensor = *t; for (int i = 0; i < indexes_len; ++i) {
    tensor = tensor[indexes[i]];
  } tensor.fill_(v);)
}

void at_set_double_value_at_indexes(tensor t, int *indexes, int indexes_len,
                                    double v) {
  at_set_value_at_indexes<double>(t, indexes, indexes_len, v);
}

void at_set_int64_value_at_indexes(tensor t, int *indexes, int indexes_len,
                                   int64_t v) {
  at_set_value_at_indexes<int64_t>(t, indexes, indexes_len, v);
}

void at_fill_double(tensor t, double v) { PROTECT(t->fill_(v);) }

void at_fill_int64(tensor t, int64_t v) { PROTECT(t->fill_(v);) }

void at_print(tensor t) {
  PROTECT(torch::Tensor *tensor = (torch::Tensor *)t; cout << *tensor << endl;)
}

char *at_to_string(tensor t, int line_size) {
  PROTECT(std::ostringstream oss; torch::print(oss, *t, line_size);
          return strdup(oss.str().c_str());)
  return nullptr;
}

void at_copy_(tensor dst, tensor src) { PROTECT(dst->copy_(*src);) }

void at_free(tensor t) { delete (t); }

namespace {
at::ScalarType checked_scalar_type(int kind) {
  TORCH_CHECK(kind >= 0 && kind < static_cast<int>(at::ScalarType::Undefined),
              "invalid tensor dtype");
  return static_cast<at::ScalarType>(kind);
}

size_t checked_tensor_bytes(at::IntArrayRef dims, size_t element_size) {
  size_t bytes = element_size;
  for (auto dim : dims) {
    TORCH_CHECK(dim >= 0, "tensor dimensions must be nonnegative");
    TORCH_CHECK(dim == 0 || bytes <= SIZE_MAX / static_cast<uint64_t>(dim),
                "tensor byte size overflow");
    bytes *= static_cast<size_t>(dim);
  }
  return bytes;
}
} // namespace

tensor at_tensor_from_bytes(const uint8_t *data, size_t data_len,
                            const int64_t *dims, size_t ndims, int kind) {
  PROTECT(
    const auto dtype = checked_scalar_type(kind);
    const at::IntArrayRef shape(dims, ndims);
    const auto bytes = checked_tensor_bytes(shape, c10::elementSize(dtype));
    TORCH_CHECK(data_len >= bytes, "tensor requires ", bytes,
                " bytes but the source contains ", data_len);
    if (dtype == at::kBool) {
      for (size_t i = 0; i < bytes; ++i) {
        TORCH_CHECK(data[i] <= 1, "boolean tensor bytes must be zero or one");
      }
    }
    // Raw copying needs real storage even inside a functorch transform.
    auto result = at::detail::empty_cpu(shape, at::TensorOptions().dtype(dtype));
    if (bytes) std::memcpy(result.data_ptr(), data, bytes);
    return new torch::Tensor(std::move(result));
  )
  return nullptr;
}

tensor at_tensor_from_owned_data(void *data, size_t data_len,
                                 const int64_t *dims, size_t ndims, int kind,
                                 void *owner, void (*release)(void *)) {
  PROTECT(
    // Acquire the owner before validation so errors also release the buffer.
    auto buffer = std::shared_ptr<void>(owner, release);
    const auto dtype = checked_scalar_type(kind);
    const auto shape = at::IntArrayRef(dims, ndims);
    const auto bytes = checked_tensor_bytes(shape, c10::elementSize(dtype));
    TORCH_CHECK(data_len >= bytes, "tensor requires ", bytes,
                " bytes but the owned buffer contains ", data_len);
    return new torch::Tensor(at::from_blob(data, shape, [buffer](void *) {},
                                           at::TensorOptions().device(at::kCPU).dtype(dtype)));
  )
  return nullptr;
}

tensor at_tensor_zeros(const int64_t *dims, size_t ndims, int kind, int device) {
  PROTECT(
    const auto dtype = checked_scalar_type(kind);
    const auto target = device_of_int(device);
    return new torch::Tensor(at::zeros(at::IntArrayRef(dims, ndims),
                                       at::TensorOptions().device(target).dtype(dtype)));
  )
  return nullptr;
}

void at_tensor_copy_bytes(tensor value, uint8_t *dst, size_t dst_len, size_t numel,
                          int expected_kind) {
  PROTECT(
    TORCH_CHECK(numel <= static_cast<uint64_t>(value->numel()),
                "target numel is larger than tensor numel");
    TORCH_CHECK(expected_kind < 0 ||
                    value->scalar_type() == checked_scalar_type(expected_kind),
                "tensor dtype does not match the destination element type");
    const auto element_size = value->element_size();
    TORCH_CHECK(numel <= dst_len / element_size, "destination slice is too short");
    if (numel) {
      auto contiguous = value->to(at::kCPU).contiguous();
      std::memcpy(dst, contiguous.data_ptr(), numel * element_size);
    }
  )
}

size_t at_tensor_dimensions(tensor value, int use_stride, int64_t *out, size_t capacity) {
  PROTECT(
    const auto dimensions = use_stride ? value->strides() : value->sizes();
    if (out && capacity >= dimensions.size()) {
      std::copy(dimensions.begin(), dimensions.end(), out);
    }
    return dimensions.size();
  )
  return 0;
}
