use crate::utils::ptr_to_string;
use crate::{kind, Device, Kind, TchError};
use libc::{c_char, c_int, c_void};
use torch_sys::*;

/// A tensor object.
#[must_use]
pub struct Tensor {
    handle: TensorHandle,
}

pub(crate) extern "C" fn add_callback(
    data: *mut c_void,
    name: *const c_char,
    c_tensor: *mut CTensor,
) {
    let name = unsafe { std::ffi::CStr::from_ptr(name).to_str().unwrap() };
    let name = name.replace('|', ".");
    let v: &mut Vec<(String, Tensor)> = unsafe { &mut *(data as *mut Vec<(String, Tensor)>) };
    v.push((name, unsafe { Tensor::from_ptr(c_tensor) }))
}

impl Tensor {
    /// Creates a new tensor.
    pub fn new() -> Tensor {
        Self::from_handle(torch_sys::TensorHandle::new().unwrap())
    }

    /// Creates a tensor from an owned native handle.
    pub fn from_handle(handle: TensorHandle) -> Self {
        Self { handle }
    }

    /// Transfers the owned native handle out of this tensor.
    pub fn into_handle(self) -> TensorHandle {
        self.handle
    }

    pub(crate) fn handle(&self) -> &TensorHandle {
        &self.handle
    }

    pub(crate) fn c_tensor(&self) -> *mut CTensor {
        self.handle.as_ptr()
    }

    /// Takes ownership of a native C++ tensor wrapper.
    ///
    /// # Safety
    /// The pointer must be non-null, uniquely owned, and allocated by the
    /// LibTorch bridge. This tensor takes responsibility for releasing it.
    pub unsafe fn from_ptr(c_tensor: *mut CTensor) -> Self {
        Self::from_handle(unsafe { torch_sys::TensorHandle::from_raw(c_tensor) })
    }

    /// Makes an owned shallow clone of a native C++ tensor wrapper.
    ///
    /// # Safety
    /// The pointer must refer to a live native tensor for the duration of this call.
    pub unsafe fn clone_from_ptr(c_tensor: *mut CTensor) -> Self {
        let c_tensor = unsafe_torch!(at_shallow_clone(c_tensor));
        unsafe { Self::from_ptr(c_tensor) }
    }

    /// Returns a pointer to the underlying C++ tensor.
    ///
    /// The caller must ensures that the Rust tensor object outlives
    /// this pointer.
    pub fn as_ptr(&self) -> *const CTensor {
        self.c_tensor()
    }

    /// Returns a mutable pointer to the underlying C++ tensor.
    ///
    /// The caller must ensures that the Rust tensor object outlives
    /// this pointer.
    pub fn as_mut_ptr(&mut self) -> *mut CTensor {
        self.c_tensor()
    }

    /// Returns the number of dimension of the tensor.
    pub fn dim(&self) -> usize {
        self.handle.dim().unwrap()
    }

    /// Returns the shape of the input tensor.
    pub fn size(&self) -> Vec<i64> {
        self.handle.size().unwrap()
    }

    /// Returns the tensor size for single dimension tensors.
    pub fn size1(&self) -> Result<i64, TchError> {
        match self.size().as_slice() {
            &[s0] => Ok(s0),
            size => Err(TchError::Shape(format!("expected one dim, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for two dimension tensors.
    pub fn size2(&self) -> Result<(i64, i64), TchError> {
        match self.size().as_slice() {
            &[s0, s1] => Ok((s0, s1)),
            size => Err(TchError::Shape(format!("expected two dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for three dimension tensors.
    pub fn size3(&self) -> Result<(i64, i64, i64), TchError> {
        match self.size().as_slice() {
            &[s0, s1, s2] => Ok((s0, s1, s2)),
            size => Err(TchError::Shape(format!("expected three dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for four dimension tensors.
    pub fn size4(&self) -> Result<(i64, i64, i64, i64), TchError> {
        match self.size().as_slice() {
            &[s0, s1, s2, s3] => Ok((s0, s1, s2, s3)),
            size => Err(TchError::Shape(format!("expected four dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for five dimension tensors.
    pub fn size5(&self) -> Result<(i64, i64, i64, i64, i64), TchError> {
        match self.size().as_slice() {
            &[s0, s1, s2, s3, s4] => Ok((s0, s1, s2, s3, s4)),
            size => Err(TchError::Shape(format!("expected five dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for six dimension tensors.
    pub fn size6(&self) -> Result<(i64, i64, i64, i64, i64, i64), TchError> {
        match self.size().as_slice() {
            &[s0, s1, s2, s3, s4, s5] => Ok((s0, s1, s2, s3, s4, s5)),
            size => Err(TchError::Shape(format!("expected six dims, got {size:?}"))),
        }
    }

    /// Returns the stride of the input tensor.
    pub fn stride(&self) -> Vec<i64> {
        self.handle.stride().unwrap()
    }

    /// Returns the tensor strides for single dimension tensors.
    pub fn stride1(&self) -> Result<i64, TchError> {
        match self.stride().as_slice() {
            &[s0] => Ok(s0),
            size => Err(TchError::Shape(format!("expected one dim, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for two dimension tensors.
    pub fn stride2(&self) -> Result<(i64, i64), TchError> {
        match self.stride().as_slice() {
            &[s0, s1] => Ok((s0, s1)),
            size => Err(TchError::Shape(format!("expected two dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for three dimension tensors.
    pub fn stride3(&self) -> Result<(i64, i64, i64), TchError> {
        match self.stride().as_slice() {
            &[s0, s1, s2] => Ok((s0, s1, s2)),
            size => Err(TchError::Shape(format!("expected three dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for four dimension tensors.
    pub fn stride4(&self) -> Result<(i64, i64, i64, i64), TchError> {
        match self.stride().as_slice() {
            &[s0, s1, s2, s3] => Ok((s0, s1, s2, s3)),
            size => Err(TchError::Shape(format!("expected four dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for five dimension tensors.
    pub fn stride5(&self) -> Result<(i64, i64, i64, i64, i64), TchError> {
        match self.stride().as_slice() {
            &[s0, s1, s2, s3, s4] => Ok((s0, s1, s2, s3, s4)),
            size => Err(TchError::Shape(format!("expected five dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for six dimension tensors.
    pub fn stride6(&self) -> Result<(i64, i64, i64, i64, i64, i64), TchError> {
        match self.stride().as_slice() {
            &[s0, s1, s2, s3, s4, s5] => Ok((s0, s1, s2, s3, s4, s5)),
            size => Err(TchError::Shape(format!("expected six dims, got {size:?}"))),
        }
    }

    /// Returns the kind of elements stored in the input tensor. Returns
    /// an error on undefined tensors and unsupported data types.
    pub fn f_kind(&self) -> Result<Kind, TchError> {
        let kind = self.handle.scalar_type().map_err(TchError::Torch)?;
        Kind::from_c_int(kind)
    }

    /// Returns the kind of elements stored in the input tensor. Panics
    /// an error on undefined tensors and unsupported data types.
    pub fn kind(&self) -> Kind {
        self.f_kind().unwrap()
    }

    /// Returns the device on which the input tensor is located.
    pub fn device(&self) -> Device {
        let device = self.handle.device().unwrap();
        Device::from_c_int(device)
    }

    /// Prints the input tensor.
    ///
    /// Caution: this uses the C++ printer which prints the whole tensor even if
    /// it is very large.
    pub fn print(&self) {
        unsafe_torch!(at_print(self.c_tensor()))
    }

    /// Returns a double value on tensors holding a single element. An error is
    /// returned otherwise.
    pub fn f_double_value(&self, idx: &[i64]) -> Result<f64, TchError> {
        self.handle.double_value(idx).map_err(TchError::Torch)
    }

    /// Returns an int value on tensors holding a single element. An error is
    /// returned otherwise.
    pub fn f_int64_value(&self, idx: &[i64]) -> Result<i64, TchError> {
        self.handle.int64_value(idx).map_err(TchError::Torch)
    }

    /// Returns a double value on tensors holding a single element. Panics otherwise.
    pub fn double_value(&self, idx: &[i64]) -> f64 {
        self.f_double_value(idx).unwrap()
    }

    /// Returns an int value on tensors holding a single element. Panics otherwise.
    pub fn int64_value(&self, idx: &[i64]) -> i64 {
        self.f_int64_value(idx).unwrap()
    }

    /// Returns true if gradient are currently tracked for this tensor.
    pub fn requires_grad(&self) -> bool {
        self.handle.requires_grad().unwrap()
    }

    /// Returns the address of the first element of this tensor.
    pub fn data_ptr(&self) -> *mut c_void {
        self.handle.data_ptr().unwrap()
    }

    /// Returns true if the tensor is defined.
    pub fn defined(&self) -> bool {
        self.handle.defined().unwrap()
    }

    /// Returns true if the tensor is compatible with MKL-DNN (oneDNN).
    pub fn is_mkldnn(&self) -> bool {
        self.handle.is_mkldnn().unwrap()
    }

    /// Returns true if the tensor is sparse.
    pub fn is_sparse(&self) -> bool {
        self.handle.is_sparse().unwrap()
    }

    // Returns true if the tensor if contiguous
    pub fn is_contiguous(&self) -> bool {
        self.handle.is_contiguous().unwrap()
    }

    /// Copies `numel` elements from `self` to `dst`.
    pub fn f_copy_data_u8(&self, dst: &mut [u8], numel: usize) -> Result<(), TchError> {
        let elt_size = self.f_kind()?.elt_size_in_bytes();
        if numel.checked_mul(elt_size).is_none_or(|bytes| dst.len() < bytes) {
            return Err(TchError::Shape(format!("slice len < {numel} elements")));
        }
        self.handle.copy_bytes(dst, numel).map_err(TchError::Torch)
    }

    /// Copies `numel` elements from `self` to `dst`.
    pub fn copy_data_u8(&self, dst: &mut [u8], numel: usize) {
        self.f_copy_data_u8(dst, numel).unwrap()
    }

    /// Copies `numel` elements from `self` to `dst`.
    pub fn f_copy_data<T: kind::Element>(
        &self,
        dst: &mut [T],
        numel: usize,
    ) -> Result<(), TchError> {
        if T::KIND != self.f_kind()? {
            return Err(TchError::Kind(format!(
                "incoherent elt kind, {:?} != {:?}",
                self.f_kind(),
                T::KIND
            )));
        }
        if dst.len() < numel {
            return Err(TchError::Shape(format!("slice len < {numel}")));
        }
        // Element guarantees its memory representation matches the native dtype.
        unsafe { self.handle.copy_elements(dst, numel, T::KIND.c_int()) }.map_err(TchError::Torch)
    }

    /// Copies `numel` elements from `self` to `dst`.
    pub fn copy_data<T: kind::Element>(&self, dst: &mut [T], numel: usize) {
        self.f_copy_data(dst, numel).unwrap()
    }

    /// Returns the total number of elements stored in a tensor.
    pub fn numel(&self) -> usize {
        self.size().iter().product::<i64>() as usize
    }

    // This is similar to vec_... but faster as it directly blits the data.
    /// Converts a slice to a tensor.
    pub fn f_from_slice<T: kind::Element>(data: &[T]) -> Result<Tensor, TchError> {
        let len = i64::try_from(data.len())
            .map_err(|_| TchError::Shape("tensor slice is too long".into()))?;
        // Element guarantees that its initialized memory matches the native dtype.
        unsafe { torch_sys::TensorHandle::from_elements(data, &[len], T::KIND.c_int()) }
            .map(Self::from_handle)
            .map_err(TchError::Torch)
    }

    /// Converts a slice to a tensor.
    pub fn from_slice<T: kind::Element>(data: &[T]) -> Tensor {
        Self::f_from_slice(data).unwrap()
    }

    /// Converts some byte data to a tensor with some specified kind and shape.
    pub fn f_from_data_size(data: &[u8], size: &[i64], kind: Kind) -> Result<Tensor, TchError> {
        torch_sys::TensorHandle::from_bytes(data, size, kind.c_int())
            .map(Self::from_handle)
            .map_err(TchError::Torch)
    }

    /// Creates a tensor from data that is assumed to be initialized.
    /// Resize operations are not allowed on this tensor without copying the data first.
    /// An empty strides slice will result in using the default strides.
    /// # Safety
    /// The allocation must be aligned and valid for the selected device, dtype,
    /// shape and strides. It must remain live, and conflicting accesses must
    /// be prevented, for the lifetime of every tensor sharing the storage.
    pub unsafe fn f_from_blob(
        data: *const u8,
        size: &[i64],
        strides: &[i64],
        kind: Kind,
        device: Device,
    ) -> Result<Tensor, TchError> {
        unsafe {
            torch_sys::TensorHandle::from_blob(data, size, strides, kind.c_int(), device.c_int())
        }
        .map(Self::from_handle)
        .map_err(TchError::Torch)
    }

    /// Creates a tensor from data that is assumed to be initialized.
    /// Resize operations are not allowed on this tensor without copying the data first.
    /// An empty strides slice will result in using the default strides.
    /// # Safety
    /// The allocation must be aligned and valid for the selected device, dtype,
    /// shape and strides. It must remain live, and conflicting accesses must
    /// be prevented, for the lifetime of every tensor sharing the storage.
    pub unsafe fn from_blob(
        data: *const u8,
        size: &[i64],
        strides: &[i64],
        kind: Kind,
        device: Device,
    ) -> Tensor {
        unsafe { Self::f_from_blob(data, size, strides, kind, device) }.unwrap()
    }

    /// Converts some byte data to a tensor with some specified kind and shape.
    pub fn from_data_size(data: &[u8], size: &[i64], kind: Kind) -> Tensor {
        Self::f_from_data_size(data, size, kind).unwrap()
    }

    /// Returns a new tensor that share storage with the input tensor.
    pub fn shallow_clone(&self) -> Tensor {
        Self::from_handle(self.handle.shallow_clone().unwrap())
    }

    /// Gets the sub-tensor at the given index.
    pub fn f_get(&self, index: i64) -> Result<Tensor, TchError> {
        let index = i32::try_from(index)
            .map_err(|_| TchError::Shape("tensor index is out of range".into()))?;
        self.handle.get(index).map(Self::from_handle).map_err(TchError::Torch)
    }

    /// Gets the sub-tensor at the given index.
    pub fn get(&self, index: i64) -> Tensor {
        self.f_get(index).unwrap()
    }

    /// Copies values from the argument tensor to the input tensor.
    pub fn f_copy_(&mut self, src: &Tensor) -> Result<(), TchError> {
        self.handle.copy_from(&src.handle).map_err(TchError::Torch)
    }

    /// Copies values from the argument tensor to the input tensor.
    pub fn copy_(&mut self, src: &Tensor) {
        self.f_copy_(src).unwrap()
    }

    /// Returns a string representation for the tensor.
    ///
    /// The representation will contain all the tensor element hence may be huge for
    /// large tensors.
    pub fn to_string(&self, lw: i64) -> Result<String, TchError> {
        let s =
            unsafe_torch_err!(ptr_to_string(torch_sys::at_to_string(self.c_tensor(), lw as c_int)));
        match s {
            None => Err(TchError::Kind("nullptr representation".to_string())),
            Some(s) => Ok(s),
        }
    }
}

impl Default for Tensor {
    fn default() -> Self {
        Self::new()
    }
}

impl std::convert::AsRef<Tensor> for Tensor {
    fn as_ref(&self) -> &Self {
        self
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum Reduction {
    /// Do not reduce.
    None,
    /// Mean of losses.
    Mean,
    /// Sum of losses.
    Sum,
    /// Escape hatch in case new options become available.
    Other(i64),
}

impl Reduction {
    // This has to stay in sync with
    // pytorch/aten/src/ATen/core/Reduction.h
    pub fn to_int(self) -> i64 {
        match self {
            Reduction::None => 0,
            Reduction::Mean => 1,
            Reduction::Sum => 2,
            Reduction::Other(i) => i,
        }
    }
}
