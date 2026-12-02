#include "torch_api.h"
#include <cstring>
#include <ATen/EmptyTensor.h>

#include <torch/csrc/distributed/c10d/FileStore.hpp>
#include <torch/csrc/distributed/c10d/HashStore.hpp>
#include <torch/csrc/distributed/c10d/PrefixStore.hpp>
#include <torch/csrc/distributed/c10d/ProcessGroup.hpp>
#include <torch/csrc/distributed/c10d/TCPStore.hpp>
#ifdef USE_C10D_GLOO
#include <torch/csrc/distributed/c10d/ProcessGroupGloo.hpp>
#endif
#ifdef USE_C10D_NCCL
#include <torch/csrc/distributed/c10d/ProcessGroupNCCL.hpp>
#endif

namespace {
using store_handle = c10::intrusive_ptr<c10d::Store>;
using group_handle = c10::intrusive_ptr<c10d::ProcessGroup>;
using work_handle = c10::intrusive_ptr<c10d::Work>;

store_handle& store(void* raw) { return *static_cast<store_handle*>(raw); }
group_handle& group(void* raw) { return *static_cast<group_handle*>(raw); }
work_handle& work(void* raw) { return *static_cast<work_handle*>(raw); }

std::vector<std::string> strings(const char* const* items, size_t length) {
  std::vector<std::string> result;
  result.reserve(length);
  for (size_t i = 0; i < length; ++i) result.emplace_back(items[i]);
  return result;
}

c10d::ReduceOp reduction(int operation) {
  switch (operation) {
    case 0: return c10d::ReduceOp::SUM;
    case 1: return c10d::ReduceOp::PRODUCT;
    case 2: return c10d::ReduceOp::MIN;
    case 3: return c10d::ReduceOp::MAX;
    case 4: return c10d::ReduceOp::AVG;
    default: TORCH_CHECK(false, "invalid distributed reduction");
  }
}
}

extern "C" void* at_dist_file_store(const char* path, int workers, int64_t timeout) {
  PROTECT(
    auto value = c10::make_intrusive<c10d::FileStore>(path, workers);
    value->setTimeout(std::chrono::milliseconds(timeout));
    return new store_handle(std::move(value));
  )
  return nullptr;
}

extern "C" void* at_dist_hash_store(int64_t timeout) {
  PROTECT(
    auto value = c10::make_intrusive<c10d::HashStore>();
    value->setTimeout(std::chrono::milliseconds(timeout));
    return new store_handle(std::move(value));
  )
  return nullptr;
}

extern "C" void* at_dist_tcp_store(const char* host, uint16_t port, bool server,
                                    int workers, bool wait_workers, int64_t timeout) {
  PROTECT(
    c10d::TCPStoreOptions options;
    options.port = port;
    options.isServer = server;
    if (workers > 0) options.numWorkers = static_cast<size_t>(workers);
    options.waitWorkers = wait_workers;
    options.timeout = std::chrono::milliseconds(timeout);
    return new store_handle(c10::make_intrusive<c10d::TCPStore>(host, options));
  )
  return nullptr;
}

extern "C" uint16_t at_dist_tcp_port(void* handle) {
  PROTECT(
    const auto* tcp = dynamic_cast<const c10d::TCPStore*>(store(handle).get());
    TORCH_CHECK(tcp, "this store is not a TCPStore");
    return tcp->getPort();
  )
  return 0;
}

extern "C" void* at_dist_prefix_store(const char* prefix, void* handle) {
  PROTECT(return new store_handle(c10::make_intrusive<c10d::PrefixStore>(prefix, store(handle)));)
  return nullptr;
}

extern "C" void at_dist_store_free(void* handle) { delete static_cast<store_handle*>(handle); }

extern "C" void at_dist_store_set(void* handle, const char* key, const uint8_t* data, size_t size) {
  PROTECT(
    std::vector<uint8_t> bytes;
    if (size) bytes.assign(data, data + size);
    store(handle)->set(key, bytes);
  )
}

extern "C" tensor at_dist_store_get(void* handle, const char* key) {
  PROTECT(
    auto bytes = store(handle)->get(key);
    auto result = at::detail::empty_cpu(
        {static_cast<int64_t>(bytes.size())}, at::TensorOptions().dtype(at::kByte));
    if (!bytes.empty()) std::memcpy(result.data_ptr(), bytes.data(), bytes.size());
    return new at::Tensor(std::move(result));
  )
  return nullptr;
}

extern "C" int64_t at_dist_store_add(void* handle, const char* key, int64_t value) {
  PROTECT(return store(handle)->add(key, value);)
  return 0;
}

extern "C" bool at_dist_store_delete(void* handle, const char* key) {
  PROTECT(return store(handle)->deleteKey(key);)
  return false;
}

extern "C" bool at_dist_store_check(void* handle, const char* const* keys, size_t count) {
  PROTECT(return store(handle)->check(strings(keys, count));)
  return false;
}

extern "C" void at_dist_store_wait(void* handle, const char* const* keys, size_t count, int64_t timeout) {
  PROTECT(
    auto names = strings(keys, count);
    if (timeout < 0) store(handle)->wait(names);
    else store(handle)->wait(names, std::chrono::milliseconds(timeout));
  )
}

extern "C" bool at_dist_backend_available(int backend) {
#ifdef USE_C10D_GLOO
  if (backend == 0) return true;
#endif
#ifdef USE_C10D_NCCL
  if (backend == 1) return true;
#endif
  return false;
}

extern "C" void* at_dist_group_new(void* handle, int backend, int rank, int size,
                                   int device, const char* interface, int64_t timeout) {
  PROTECT(
    TORCH_CHECK(rank >= 0 && rank < size, "invalid distributed rank or size");
    c10::intrusive_ptr<c10d::Backend> transport;
    c10d::ProcessGroup::BackendType type;
    auto device_type = c10::DeviceType::CPU;
    const auto time = std::chrono::milliseconds(timeout);
    if (backend == 0) {
#ifdef USE_C10D_GLOO
      auto options = c10d::ProcessGroupGloo::Options::create(time);
      options->devices.push_back(interface
          ? c10d::ProcessGroupGloo::createDeviceForInterface(interface)
          : c10d::ProcessGroupGloo::createDefaultDevice());
      transport = c10::make_intrusive<c10d::ProcessGroupGloo>(store(handle), rank, size, options);
      type = c10d::ProcessGroup::GLOO;
#else
      TORCH_CHECK(false, "Gloo is unavailable in this build");
#endif
    } else if (backend == 1) {
#ifdef USE_C10D_NCCL
      TORCH_CHECK(device >= 0 && device < torch::cuda::device_count(), "invalid NCCL CUDA device");
      auto options = c10d::ProcessGroupNCCL::Options::create();
      options->timeout = time;
      transport = c10::make_intrusive<c10d::ProcessGroupNCCL>(store(handle), rank, size, options);
      type = c10d::ProcessGroup::NCCL;
      device_type = c10::DeviceType::CUDA;
#else
      TORCH_CHECK(false, "NCCL is unavailable in this build");
#endif
    } else {
      TORCH_CHECK(false, "invalid c10d backend");
    }
    auto value = c10::make_intrusive<c10d::ProcessGroup>(store(handle), rank, size);
    if (device_type == c10::DeviceType::CUDA)
      value->setBoundDeviceId(c10::Device(device_type, static_cast<c10::DeviceIndex>(device)));
    value->setBackend(device_type, type, transport);
    value->setDefaultBackend(type);
    return new group_handle(std::move(value));
  )
  return nullptr;
}

extern "C" void at_dist_group_free(void* handle) { delete static_cast<group_handle*>(handle); }

extern "C" void at_dist_group_shutdown(void* handle) {
  PROTECT(group(handle)->shutdown();)
}

extern "C" void* at_dist_allreduce(void* handle, tensor data, int op) {
  PROTECT(
    std::vector<at::Tensor> inputs{*data};
    c10d::AllreduceOptions options;
    options.reduceOp = reduction(op);
    return new work_handle(group(handle)->getDefaultBackend()->allreduce(inputs, options));
  )
  return nullptr;
}

extern "C" void* at_dist_broadcast(void* handle, tensor data, int root) {
  PROTECT(
    std::vector<at::Tensor> inputs{*data};
    c10d::BroadcastOptions options;
    options.rootRank = root;
    return new work_handle(group(handle)->getDefaultBackend()->broadcast(inputs, options));
  )
  return nullptr;
}

extern "C" void* at_dist_reduce(void* handle, tensor data, int op, int root) {
  PROTECT(
    std::vector<at::Tensor> inputs{*data};
    c10d::ReduceOptions options;
    options.reduceOp = reduction(op);
    options.rootRank = root;
    return new work_handle(group(handle)->getDefaultBackend()->reduce(inputs, options));
  )
  return nullptr;
}

extern "C" void* at_dist_allgather(void* handle, tensor input, tensor const* outputs, size_t count) {
  PROTECT(
    std::vector<at::Tensor> inputs{*input};
    std::vector<std::vector<at::Tensor>> result(1);
    for (size_t i = 0; i < count; ++i) result[0].push_back(*outputs[i]);
    return new work_handle(group(handle)->getDefaultBackend()->allgather(result, inputs));
  )
  return nullptr;
}

extern "C" void* at_dist_reduce_scatter(void* handle, tensor output, tensor const* inputs,
                                        size_t count, int op) {
  PROTECT(
    std::vector<std::vector<at::Tensor>> data(1);
    for (size_t i = 0; i < count; ++i) data[0].push_back(*inputs[i]);
    std::vector<at::Tensor> outputs{*output};
    c10d::ReduceScatterOptions options;
    options.reduceOp = reduction(op);
    return new work_handle(group(handle)->getDefaultBackend()->reduce_scatter(outputs, data, options));
  )
  return nullptr;
}

extern "C" void* at_dist_barrier(void* handle, int device) {
  PROTECT(
    c10d::BarrierOptions options;
    if (device >= 0) {
      options.device = c10::Device(c10::DeviceType::CUDA, static_cast<c10::DeviceIndex>(device));
      options.device_ids.push_back(device);
    }
    return new work_handle(group(handle)->getDefaultBackend()->barrier(options));
  )
  return nullptr;
}

extern "C" bool at_dist_work_completed(void* handle) {
  PROTECT(return work(handle)->isCompleted();)
  return false;
}

extern "C" bool at_dist_work_wait(void* handle, int64_t timeout) {
  PROTECT(return work(handle)->wait(std::chrono::milliseconds(timeout));)
  return false;
}

extern "C" void at_dist_work_free(void* handle) { delete static_cast<work_handle*>(handle); }

extern "C" void at_dist_set_grad(tensor parameter, tensor gradient) {
  PROTECT(
    TORCH_CHECK(gradient->sizes() == parameter->sizes() &&
                gradient->device() == parameter->device() &&
                gradient->scalar_type() == parameter->scalar_type(),
                "distributed gradient has incompatible metadata");
    parameter->mutable_grad() = gradient->detach();
  )
}
