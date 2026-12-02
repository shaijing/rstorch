#include "torch_api_generated/a_b.h"
#include "torch_api_generated/l.h"
#include <cassert>

int main() {
  torch::Tensor input;
  tensor out = nullptr;
  tensor *list = nullptr;
  int64_t size = 0;

  // Both handle fields are staged before scalar conversion throws.
  atg_atomic(&out, &list, &size, &input);
  assert(failed && out == nullptr && list == nullptr && size == 0);
  assert(torch::Tensor::live == 1);

  // The first list entry is owned when allocating the second throws.
  failed = false;
  torch::Tensor::copies_left = 1;
  assert(atg_lists(&input) == nullptr);
  assert(failed && torch::Tensor::live == 1);
}
