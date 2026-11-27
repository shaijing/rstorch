#include "torch_api.h"

void at__amp_non_finite_check_and_unscale(tensor t, tensor found_inf,
                                          tensor inf_scale) {
  PROTECT(at::_amp_foreach_non_finite_check_and_unscale_(*t, *found_inf,
                                                         *inf_scale);)
}
