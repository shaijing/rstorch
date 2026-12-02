#include "torch_api.h"

#include <torch/csrc/jit/mobile/import_data.h>
#include <torch/script.h>

namespace {
class WriteStreamAdapter {
private:
  void *_stream_ptr;

public:
  WriteStreamAdapter(void *stream_ptr) : _stream_ptr(stream_ptr) {}

  ~WriteStreamAdapter() { rth_write_stream_destructor(_stream_ptr); }

  size_t save(const void *data, size_t size) {
    size_t out_size = 0;
    if (!rth_write_stream_write(_stream_ptr, static_cast<const uint8_t *>(data),
                                size, &out_size)) {
      throw std::ios_base::failure("rth_write_stream_write has returned error");
    }
    return out_size;
  }
};

class ReadStreamAdapter : public caffe2::serialize::ReadAdapterInterface {
private:
  void *_stream_ptr;

public:
  ReadStreamAdapter(void *stream_ptr) : _stream_ptr(stream_ptr) {}

  virtual ~ReadStreamAdapter() { rth_read_stream_destructor(_stream_ptr); }

  virtual size_t size() const {
    uint64_t current = 0;
    if (!rth_read_stream_stream_position(_stream_ptr, &current)) {
      throw std::ios_base::failure(
          "rth_read_stream_stream_position has returned error");
    }

    uint64_t size = 0;
    if (!rth_read_stream_seek_end(_stream_ptr, 0, &size)) {
      throw std::ios_base::failure(
          "rth_read_stream_seek_end has returned error");
    }

    uint64_t dummy = 0;
    if (!rth_read_stream_seek_start(_stream_ptr, current, &dummy)) {
      throw std::ios_base::failure(
          "rth_read_stream_seek_start has returned error");
    }

    return size;
  }

  virtual size_t read(uint64_t pos, void *buf, size_t n,
                      const char *what) const {
    uint64_t dummy = 0;
    if (!rth_read_stream_seek_start(_stream_ptr, pos, &dummy)) {
      throw std::ios_base::failure(
          "rth_read_stream_seek_start has returned error");
    }

    size_t size = 0;
    if (!rth_read_stream_read(_stream_ptr, static_cast<uint8_t *>(buf), n,
                              &size)) {
      throw std::ios_base::failure("rth_read_stream_read has returned error");
    }

    return size;
  }
};
} // namespace

void at_save(tensor t, char *filename) { PROTECT(torch::save(*t, filename);) }

void at_save_to_stream(tensor t, void *stream_ptr) {
  PROTECT(auto adapter = std::shared_ptr<WriteStreamAdapter>(
              new WriteStreamAdapter(stream_ptr));
          torch::save(*t, [adapter](const void *data, size_t size) {
            return adapter->save(data, size);
          });)
}

void at_save_multi(tensor *tensors, char **tensor_names, int ntensors,
                   char *filename) {
  PROTECT(torch::serialize::OutputArchive archive;
          for (int i = 0; i < ntensors; ++i) archive.write(
              std::string(tensor_names[i]), *(tensors[i]), /* buffer=*/false);
          archive.save_to(filename);)
}

void at_save_multi_to_stream(tensor *tensors, char **tensor_names, int ntensors,
                             void *stream_ptr) {
  PROTECT(auto adapter = std::shared_ptr<WriteStreamAdapter>(
              new WriteStreamAdapter(stream_ptr));
          torch::serialize::OutputArchive archive;
          for (int i = 0; i < ntensors; ++i) archive.write(
              std::string(tensor_names[i]), *(tensors[i]), /* buffer=*/false);
          archive.save_to([adapter](const void *data, size_t size) {
            return adapter->save(data, size);
          });)
}

void at_load_multi(tensor *tensors, char **tensor_names, int ntensors,
                   char *filename) {
  PROTECT(torch::serialize::InputArchive archive;
          archive.load_from(std::string(filename));
          vector<torch::Tensor> ts(ntensors);
          for (int i = 0; i < ntensors; ++i)
              archive.read(std::string(tensor_names[i]), ts[i]);
          // Only allocate the new tensor now so that if there is an exception
          // raised during [read], no memory has to be freed.
          for (int i = 0; i < ntensors; ++i) tensors[i] =
              new torch::Tensor(ts[i]);)
}

void at_loadz_callback(char *filename, void *data,
                       void (*f)(void *, char *, tensor)) {
  PROTECT(auto params = torch::jit::_load_parameters(filename);
          for (const auto &p : params) {
            f(data, (char *)p.first.c_str(), new torch::Tensor(p.second));
          })
}

void at_loadz_callback_with_device(char *filename, void *data,
                                   void (*f)(void *, char *, tensor),
                                   int device_id) {
  PROTECT(auto params =
              torch::jit::_load_parameters(filename, device_of_int(device_id));
          for (const auto &p : params) {
            f(data, (char *)p.first.c_str(), new torch::Tensor(p.second));
          })
}

void at_load_callback(char *filename, void *data,
                      void (*f)(void *, char *, tensor)) {
  PROTECT(auto module = torch::jit::load(filename);
          for (const auto &p : module.named_parameters()) {
            auto v = p.value;
            f(data, (char *)p.name.c_str(), new torch::Tensor(v));
          })
}

void at_load_callback_with_device(char *filename, void *data,
                                  void (*f)(void *, char *, tensor),
                                  int device_id) {
  PROTECT(auto module = torch::jit::load(filename, device_of_int(device_id));
          for (const auto &p : module.named_parameters()) {
            auto v = p.value;
            f(data, (char *)p.name.c_str(), new torch::Tensor(v));
          })
}

void at_load_from_stream_callback(void *stream_ptr, void *data,
                                  void (*f)(void *, char *, tensor),
                                  bool enable_device_id, int device_id) {
  PROTECT(
      auto adapter = std::shared_ptr<caffe2::serialize::ReadAdapterInterface>(
          new ReadStreamAdapter(stream_ptr));
      auto module = enable_device_id
                        ? torch::jit::load(adapter, device_of_int(device_id))
                        : torch::jit::load(adapter);
      for (const auto &p : module.named_parameters()) {
        auto v = p.value;
        f(data, (char *)p.name.c_str(), new torch::Tensor(v));
      })
}

void at_load_multi_(tensor *tensors, char **tensor_names, int ntensors,
                    char *filename) {
  PROTECT(torch::NoGradGuard no_grad; torch::serialize::InputArchive archive;
          archive.load_from(std::string(filename));
          for (int i = 0; i < ntensors; ++i) {
            if (tensors[i]->device().type() == at::kCPU)
              archive.read(std::string(tensor_names[i]), *(tensors[i]));
            else {
              torch::Tensor tmp_tensor =
                  torch::empty_like(*(tensors[i]), at::device(at::kCPU));
              archive.read(std::string(tensor_names[i]), tmp_tensor);
              tensors[i]->copy_(tmp_tensor);
            }
          })
}

tensor at_load(char *filename) {
  PROTECT(torch::Tensor tensor; torch::load(tensor, filename);
          return new torch::Tensor(tensor);)
  return nullptr;
}

tensor at_load_from_stream(void *stream_ptr) {
  PROTECT(torch::NoGradGuard no_grad; torch::Tensor tensor;
          auto adapter =
              std::shared_ptr<caffe2::serialize::ReadAdapterInterface>(
                  new ReadStreamAdapter(stream_ptr));
          torch::load(
              tensor,
              [adapter](uint64_t pos, void *buf, size_t nbytes) {
                return adapter->read(pos, buf, nbytes, "tensor");
              },
              [adapter]() { return adapter->size(); });
          return new torch::Tensor(tensor);)
  return nullptr;
}
