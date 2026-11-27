#include "torch_api.h"

storage at_tensor_storage(tensor value) {
  PROTECT(return new at::Storage(value->storage());)
  return nullptr;
}

void at_storage_free(storage value) { delete value; }
