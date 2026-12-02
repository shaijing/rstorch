#ifndef __TORCH_API_H__
#define __TORCH_API_H__
#include<stdint.h>

#ifdef __cplusplus
#include<torch/torch.h>
#include<stdexcept>
#include<c10/core/Event.h>
using namespace std;
extern thread_local char *torch_last_err;

extern "C" {
typedef torch::Tensor *tensor;
typedef torch::Scalar *scalar;
typedef at::Generator *generator;
typedef const at::Storage *storage;
typedef c10::Stream *torch_stream;
typedef c10::Event *torch_event;
typedef torch::jit::script::Module *module;
typedef torch::jit::IValue *ivalue;
#define PROTECT(x) \
  try { \
    x \
  } catch (const exception& e) { \
      torch_last_err = strdup(e.what()); \
  }
#else
typedef void *tensor;
typedef void *scalar;
typedef void *generator;
typedef const void *storage;
typedef void *torch_stream;
typedef void *torch_event;
typedef void *module;
typedef void *ivalue;
#endif

tensor at_linear_cross_entropy_chunked(tensor input, tensor weight, tensor bias,
                                       tensor target, tensor class_weight,
                                       const int64_t *shape, size_t rank,
                                       int64_t chunk_size, int64_t reduction,
                                       int64_t ignore, double smoothing);

generator at_generator_new(int device, uint64_t seed, int use_default);
void at_generator_free(generator);
void at_generator_seed(generator, uint64_t seed);
tensor at_generator_get_state(generator);
void at_generator_set_state(generator, tensor state);

torch_stream at_cuda_stream_new(int device, int source, int high_priority);
void at_cuda_stream_free(torch_stream);
void *at_cuda_stream_guard(torch_stream);
void at_cuda_stream_unguard(void *);
int at_cuda_stream_query(torch_stream);
void at_cuda_stream_synchronize(torch_stream);
void *at_cuda_stream_raw(torch_stream);

torch_event at_cuda_event_new(int timing);
void at_cuda_event_free(torch_event);
void at_cuda_event_record(torch_event, torch_stream);
void at_cuda_event_wait(torch_event, torch_stream);
int at_cuda_event_query(torch_event);
void at_cuda_event_synchronize(torch_event);
double at_cuda_event_elapsed(torch_event start, torch_event end);

storage at_tensor_storage(tensor);
void at_storage_free(storage);

char *get_and_reset_last_err(); // thread-local
void at_manual_seed(int64_t);
tensor at_tensor_from_bytes(const uint8_t *data, size_t data_len,
                            const int64_t *dims, size_t ndims, int kind);
tensor at_tensor_from_owned_data(void *data, size_t data_len,
                                 const int64_t *dims, size_t ndims, int kind,
                                 void *owner, void (*release)(void *));
tensor at_tensor_zeros(const int64_t *dims, size_t ndims, int kind, int device);
void at_tensor_copy_bytes(tensor value, uint8_t *dst, size_t dst_len, size_t numel,
                          int expected_kind);
size_t at_tensor_dimensions(tensor value, int use_stride, int64_t *out, size_t capacity);
tensor at_new_tensor();
tensor at_tensor_of_blob(void *data, int64_t *dims, size_t ndims, int64_t *strides, size_t nstrides, int type, int device);
tensor at_tensor_of_data(void *vs, int64_t *dims, size_t ndims, size_t element_size_in_bytes, int type);
void at_copy_data(tensor tensor, void *vs, size_t numel, size_t element_size_in_bytes);
tensor at_shallow_clone(tensor);

void *at_data_ptr(tensor);
int at_defined(tensor);
int at_is_mkldnn(tensor);
int at_is_sparse(tensor);
int at_is_contiguous(tensor);
int at_device(tensor);
size_t at_dim(tensor);
void at_shape(tensor, int64_t *);
void at_stride(tensor, int64_t *);
int at_scalar_type(tensor);

void at__amp_non_finite_check_and_unscale(tensor, tensor, tensor);

void at_autocast_clear_cache();
int at_autocast_decrement_nesting();
int at_autocast_increment_nesting();
int at_autocast_is_enabled();
int at_autocast_set_enabled(int enabled);

typedef struct {
  int dtype;
  int enabled;
  int cache_enabled;
} at_autocast_state;

void at_autocast_enter(int device, int dtype, int enabled, int cache_enabled,
                       at_autocast_state *previous);
void at_autocast_exit(int device, const at_autocast_state *previous);

void at_backward(tensor, int, int);
int at_requires_grad(tensor);
void at_attach_borrowed_gradient_hook(tensor value, void *context,
                                      bool (*callback)(void *, const void *, tensor *),
                                      void (*release)(void *));
void at_attach_gradient_hook(tensor value, void *context,
                             tensor (*callback)(void *, const void *),
                             void (*release)(void *));
void at_clear_grad(tensor);
uintptr_t at_tensor_identity(tensor);
int at_grad_set_enabled(int);

tensor at_get(tensor, int index);
void at_fill_double(tensor, double);
void at_fill_int64(tensor, int64_t);

double at_double_value_at_indexes(tensor, int64_t *indexes, int indexes_len);
int64_t at_int64_value_at_indexes(tensor, int64_t *indexes, int indexes_len);
void at_set_double_value_at_indexes(tensor, int *indexes, int indexes_len, double v);
void at_set_int64_value_at_indexes(tensor, int *indexes, int indexes_len, int64_t v);

void at_copy_(tensor dst, tensor src);

void at_print(tensor);
char *at_to_string(tensor, int line_size);
void at_save(tensor, char *filename);
void at_save_to_stream(tensor t, void *stream_ptr);
tensor at_load(char *filename);
tensor at_load_from_stream(void *stream_ptr);
tensor at_load_image(char *filename);
tensor at_load_image_from_memory(unsigned char *img_data, size_t img_size);
int at_save_image(tensor, char *filename);
tensor at_resize_image(tensor, int w, int h);

void at_save_multi(tensor *tensors, char **tensor_names, int ntensors, char *filename);
void at_save_multi_to_stream(tensor *tensors, char **tensor_names, int ntensors, void *stream_ptr);
/* [at_load_multi] takes as input an array of nullptr for [tensors]. */
void at_load_multi(tensor *tensors, char **tensor_names, int ntensors, char *filename);
/* [at_load_multi_] takes as input an array of allocation [tensors]. */
void at_load_multi_(tensor *tensors, char **tensor_names, int ntensors, char *filename);

void at_loadz_callback(char *filename, void *data, void (*f)(void *, char *, tensor));
void at_loadz_callback_with_device(char *filename, void *data, void (*f)(void *, char *, tensor), int device_id);
void at_load_callback(char *filename, void *data, void (*f)(void *, char *, tensor));
void at_load_callback_with_device(char *filename, void *data, void (*f)(void *, char *, tensor), int device_id);
void at_load_from_stream_callback(void *stream_ptr, void *data, void (*f)(void *, char *, tensor), bool enable_device_id, int device_id);

int at_get_num_interop_threads();

int at_get_num_threads();

void at_set_num_interop_threads(int n_threads);

void at_set_num_threads(int n_threads);

void at_set_qengine(int qengine);

void at_free(tensor);

void at_run_backward(tensor *tensors,
                      int ntensors,
                      tensor *inputs,
                      int ninputs,
                      tensor *outputs,
                      int keep_graph,
                      int create_graph);

scalar ats_int(int64_t);
scalar ats_float(double);
int64_t ats_to_int(scalar);
double ats_to_float(scalar);
char *ats_to_string(scalar);
void ats_free(scalar);

bool at_context_has_openmp();
bool at_context_has_mkl();
bool at_context_has_lapack();
bool at_context_has_mkldnn();
bool at_context_has_magma();
bool at_context_has_cuda();
bool at_context_has_cudart();
bool at_context_has_cudnn();
int64_t at_context_version_cudnn();
int64_t at_context_version_cudart();
bool at_context_has_cusolver();
bool at_context_has_hip();
bool at_context_has_ipu();
bool at_context_has_xla();
bool at_context_has_lazy();
bool at_context_has_mps();


/// Returns the number of CUDA devices available.
int atc_cuda_device_count();

/// Returns true if at least one CUDA device is available.
int atc_cuda_is_available();

/// Returns true if CUDA is available, and CuDNN is available.
int atc_cudnn_is_available();

/// Sets the seed for the current GPU.
void atc_manual_seed(uint64_t seed);

/// Sets the seed for all available GPUs.
void atc_manual_seed_all(uint64_t seed);

/// Waits for all kernels in all streams on a CUDA device to complete.
void atc_synchronize(int64_t device_index);


int atc_user_enabled_cudnn();
void atc_set_user_enabled_cudnn(int b);
void atc_set_benchmark_cudnn(int b);

module atm_load(char *);
module atm_load_on_device(char *, int device);
module atm_load_str(char *, size_t sz);
module atm_load_str_on_device(char *, size_t sz, int device);
tensor atm_forward(module, tensor *tensors, int ntensors);
ivalue atm_forward_(module,
                    ivalue *ivalues,
                    int nivalues);
tensor atm_method(module,
                  char *method_name,
                  tensor *tensors,
                  int ntensors);
ivalue atm_method_(module,
                   char *method_name,
                   ivalue *ivalues,
                   int nivalues);
ivalue atm_create_class_(module,
                   char *clz_name, 
                   ivalue *ivalues, 
                   int nivalues);
void atm_eval(module);
void atm_train(module);
void atm_free(module);
void atm_to(module m, int device, int dtype, bool non_blocking);
void atm_save(module m, char*);
int atm_get_profiling_mode();
void atm_set_profiling_mode(int);
void atm_fuser_cuda_set_enabled(bool);
bool atm_fuser_cuda_is_enabled();
void atm_named_parameters(module, void *data, void (*f)(void *, char *, tensor));

// This function has to be followed by a call to atm_end_tracing.
module atm_create_for_tracing(char *modl_name, tensor *inputs, int ninputs);
void atm_end_tracing(module m, char *fn_name, tensor *outputs, int noutputs);

ivalue ati_none();
ivalue ati_tensor(tensor);
ivalue ati_int(int64_t);
ivalue ati_double(double);
ivalue ati_bool(int);
ivalue ati_string(char *);
ivalue ati_tuple(ivalue *, int);
ivalue ati_generic_list(ivalue *, int);
ivalue ati_generic_dict(ivalue *, int);
ivalue ati_int_list(int64_t *, int);
ivalue ati_double_list(double *, int);
ivalue ati_bool_list(char *, int);
ivalue ati_string_list(char **, int);
ivalue ati_tensor_list(tensor *, int);
ivalue ati_device(int);

tensor ati_to_tensor(ivalue);
int64_t ati_to_int(ivalue);
double ati_to_double(ivalue);
char *ati_to_string(ivalue);
int ati_to_bool(ivalue);
int ati_length(ivalue);
int ati_tuple_length(ivalue);
void ati_to_tuple(ivalue, ivalue *, int);
void ati_to_generic_list(ivalue, ivalue *, int);
void ati_to_generic_dict(ivalue, ivalue *, int);
void ati_to_int_list(ivalue, int64_t *, int);
void ati_to_double_list(ivalue, double *, int);
void ati_to_bool_list(ivalue, char *, int);
void ati_to_tensor_list(ivalue, tensor *, int);

void atm_set_tensor_expr_fuser_enabled(int);
bool atm_get_tensor_expr_fuser_enabled();

int ati_tag(ivalue);

ivalue ati_object_method_(ivalue i, char *method_name, ivalue *ivalues, int nivalues);
ivalue ati_object_getattr_(ivalue i, char *attr_name);

ivalue ati_clone(ivalue);
void ati_free(ivalue);

/// Enables or disables the graph executor optimizer for the current thread.
void at_set_graph_executor_optimize(bool);

// for internal use
bool rth_write_stream_destructor(void *stream_ptr);
bool rth_write_stream_write(void *stream_ptr, const uint8_t *buf, size_t size, size_t *out_size);
bool rth_read_stream_destructor(void *stream_ptr);
bool rth_read_stream_stream_position(void *stream_ptr, uint64_t *pos);
bool rth_read_stream_seek_start(void *stream_ptr, uint64_t pos, uint64_t *new_pos);
bool rth_read_stream_seek_end(void *stream_ptr, int64_t pos, uint64_t *new_pos);
bool rth_read_stream_read(void *stream_ptr, uint8_t *buf, size_t size, size_t *new_pos);

#ifdef __cplusplus
};

inline int64_t concrete_size(int64_t size) { return size; }
inline int64_t concrete_size(const c10::SymInt& size) { return size.expect_int(); }

#include "torch/owned_tensor_list.h"
using TensorListDeleter = OwnedTensorListDeleter<torch::Tensor>;
std::unique_ptr<tensor[], TensorListDeleter> pack_tensor_list(const std::vector<torch::Tensor>& tensors);

std::vector<torch::Tensor> of_carray_tensor(torch::Tensor **vs, int len);
std::vector<torch::Scalar> of_carray_scalar(const scalar *values, int len);
at::Device device_of_int(int d);
int int_of_device(at::Device device);
c10::List<c10::optional<torch::Tensor>> of_carray_tensor_opt(torch::Tensor **vs, int len);
#endif
#endif
