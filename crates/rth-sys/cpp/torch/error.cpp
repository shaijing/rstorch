#include "torch_api.h"

thread_local char *torch_last_err = nullptr;

char *get_and_reset_last_err() {
  char *tmp = torch_last_err;
  torch_last_err = nullptr;
  return tmp;
}
