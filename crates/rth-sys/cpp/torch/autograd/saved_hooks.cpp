#include "callback.h"

#include <mutex>
#include <c10/util/ThreadLocalDebugInfo.h>
#include <torch/csrc/autograd/engine.h>
#include <torch/version.h>

using namespace torch::autograd;

namespace {
using pack_callback = void *(*)(void *, tensor, void *);
using unpack_callback = tensor (*)(void *, const void *, void *);

#if TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR < 13
// These releases only expose fixed debug info slots.
constexpr auto hooks_key = c10::DebugInfoKind::TEST_INFO_2;
using GraphRoot = std::shared_ptr<Node>;
#else
using GraphRoot = c10::intrusive_ptr<Node>;
const std::string_view hooks_key_name = "rth saved tensor hooks";
const c10::DebugInfoKind hooks_key(&hooks_key_name);
#endif

struct HookCallbacks : c10::DebugInfoBase {
  std::shared_ptr<void> context;
  pack_callback pack;
  unpack_callback unpack;
  release_callback release_packed;

  HookCallbacks(std::shared_ptr<void> context, pack_callback pack,
                unpack_callback unpack, release_callback release_packed)
      : context(std::move(context)), pack(pack), unpack(unpack),
        release_packed(release_packed) {}
};

struct RustSavedHooks : SavedVariableHooks {
  std::shared_ptr<void> context;
  pack_callback pack;
  unpack_callback unpack;
  std::unique_ptr<void, release_callback> packed;

  explicit RustSavedHooks(const HookCallbacks &callbacks)
      : context(callbacks.context), pack(callbacks.pack), unpack(callbacks.unpack),
        packed(nullptr, callbacks.release_packed) {}

  void call_pack_hook(const at::Tensor &value) override {
    std::string error;
    packed.reset(pack(context.get(), const_cast<tensor>(&value), &error));
    check_rust_autograd_callback(bool(packed), error);
  }

  at::Tensor call_unpack_hook() override {
    std::string error;
    std::unique_ptr<at::Tensor> result(unpack(context.get(), packed.get(), &error));
    check_rust_autograd_callback(bool(result), error);
    TORCH_CHECK(result->defined(), "saved tensor unpack hook returned an undefined tensor");
    return std::move(*result);
  }
};

const HookCallbacks *active_hooks() {
  return dynamic_cast<const HookCallbacks *>(c10::ThreadLocalDebugInfo::get(hooks_key));
}

// Only hook lookup is specialized. Backward still executes on LibTorch's
// original native engine, including its existing worker queues.
struct HookEngine : Engine {
  ~HookEngine() override { stop(); }

  std::unique_ptr<SavedVariableHooks> get_default_saved_variable_hooks() override {
    const auto *callbacks = active_hooks();
    return callbacks ? std::make_unique<RustSavedHooks>(*callbacks) : nullptr;
  }

  variable_list execute(const edge_list &roots, const variable_list &inputs,
                        bool keep_graph, bool create_graph, bool accumulate_grad,
                        const edge_list &outputs) override {
    return get_base_engine().execute(
        roots, inputs, keep_graph, create_graph, accumulate_grad, outputs);
  }

  c10::intrusive_ptr<at::ivalue::Future> execute_with_graph_task(
      const std::shared_ptr<GraphTask> &task, GraphRoot root,
      InputBuffer &&buffer) override {
    return get_base_engine().execute_with_graph_task(task, std::move(root), std::move(buffer));
  }
};

HookEngine &hook_engine() {
  static HookEngine engine;
  return engine;
}

Engine &select_engine() {
  return active_hooks() ? static_cast<Engine &>(hook_engine()) : Engine::get_base_engine();
}
} // namespace

extern "C" void *at_saved_tensor_hooks_guard(
    void *context, pack_callback pack, unpack_callback unpack,
    release_callback release_context, release_callback release_packed) {
  PROTECT(
    auto owned = std::shared_ptr<void>(context, release_context);
    static std::once_flag install;
    std::call_once(install, [] {
      TORCH_CHECK(&Engine::get_default_engine() == &Engine::get_base_engine(),
                  "Rust saved tensor hooks require the native LibTorch autograd engine");
      set_default_engine_stub(select_engine);
    });
    auto guard = std::make_unique<c10::DebugInfoGuard>(
        hooks_key, std::make_shared<HookCallbacks>(std::move(owned), pack, unpack, release_packed));
    TORCH_CHECK(&Engine::get_default_engine() == &hook_engine(),
                "Rust saved tensor hooks require the native LibTorch autograd engine");
    return guard.release();
  )
  return nullptr;
}

extern "C" void at_saved_tensor_hooks_unguard(void *guard) {
  delete static_cast<c10::DebugInfoGuard *>(guard);
}
