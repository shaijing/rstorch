#include "torch_api.h"

#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/jit/passes/fixup_trace_scope_blocks.h>
#include <torch/csrc/jit/passes/normalize_ops.h>
#include <torch/script.h>

::module atm_create_for_tracing(char *modl_name, tensor *inputs, int ninputs) {
  PROTECT(torch::jit::script::Module modl(modl_name);
          if (torch::jit::tracer::isTracing()) throw std::invalid_argument(
              "cannot nest tracing calls");
          auto state = std::make_shared<torch::jit::tracer::TracingState>();
          torch::jit::tracer::setTracingState(state);
          auto *_modl_value = state->graph->insertInput(0, "self")->setType(
              modl._ivalue()->type());
          for (int i = 0; i < ninputs; ++i) {
            auto value = state->graph->addInput();
            value->setType(torch::jit::TensorType::get());
            state->setValue(*inputs[i], value);
          } return new torch::jit::script::Module(modl);)
  torch::jit::tracer::abandon();
  return nullptr;
}

void atm_end_tracing(module m, char *fn_name, tensor *outputs, int noutputs) {
  PROTECT(
      auto state = torch::jit::tracer::getTracingState();
      if (state == nullptr) throw std::invalid_argument("not in tracing mode");
      for (int i = 0; i < noutputs; ++i) {
        state->graph->registerOutput(state->getOutput(*outputs[i], i));
      } torch::jit::FixupTraceScopeBlocks(state->graph, m);
      torch::jit::NormalizeOps(state->graph);
      torch::jit::tracer::setTracingState(nullptr);
      auto fn = m->_ivalue()->compilation_unit()->create_function(fn_name,
                                                                  state->graph);
      m->type()->addMethod(fn);)
}
