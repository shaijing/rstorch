use crate::utils::ptr_to_string;
use crate::{Device, Kind, RthError, kind};
use libc::{c_char, c_int, c_void};
use rth_sys::*;

/// A tensor object.
#[must_use]
pub struct Tensor {
    pub(crate) c_tensor: *mut CTensor,
}

unsafe impl Send for Tensor {}

#[derive(Default)]
pub(crate) struct NamedTensors {
    tensors: Vec<(String, Tensor)>,
    error: Option<RthError>,
}

impl NamedTensors {
    pub(crate) fn finish(self) -> crate::Result<Vec<(String, Tensor)>> {
        match self.error {
            Some(error) => Err(error),
            None => Ok(self.tensors),
        }
    }
}

pub(crate) extern "C" fn add_callback(
    data: *mut c_void,
    name: *const c_char,
    c_tensor: *mut CTensor,
) {
    let tensor = Tensor { c_tensor };
    let output = unsafe { &mut *data.cast::<NamedTensors>() };
    if output.error.is_some() {
        return;
    }
    let name = unsafe { std::ffi::CStr::from_ptr(name) };
    match name.to_str() {
        Ok(name) => output.tensors.push((name.replace('|', "."), tensor)),
        Err(error) => {
            output.error = Some(RthError::Context {
                context: "tensor archive contains an invalid UTF-8 name".into(),
                source: Box::new(error),
            });
        }
    }
}

impl Tensor {
    /// Creates a new tensor.
    pub fn new() -> Tensor {
        let c_tensor = unsafe_torch!(at_new_tensor());
        Tensor { c_tensor }
    }

    /// Takes ownership of a native C++ tensor wrapper.
    ///
    /// # Safety
    /// The pointer must be non-null, uniquely owned, and allocated by the
    /// LibTorch bridge. This tensor takes responsibility for releasing it.
    pub unsafe fn from_ptr(c_tensor: *mut CTensor) -> Self {
        Self { c_tensor }
    }

    /// Makes an owned shallow clone of a native C++ tensor wrapper.
    ///
    /// # Safety
    /// The pointer must refer to a live native tensor for this call.
    pub unsafe fn clone_from_ptr(c_tensor: *mut CTensor) -> Self {
        let c_tensor = unsafe { at_shallow_clone(c_tensor) };
        crate::utils::read_and_clean_error().unwrap();
        Self { c_tensor }
    }

    /// Returns a pointer to the underlying C++ tensor.
    ///
    /// The caller must ensures that the Rust tensor object outlives
    /// this pointer.
    pub fn as_ptr(&self) -> *const CTensor {
        self.c_tensor
    }

    /// Returns a mutable pointer to the underlying C++ tensor.
    ///
    /// The caller must ensures that the Rust tensor object outlives
    /// this pointer.
    pub fn as_mut_ptr(&mut self) -> *mut CTensor {
        self.c_tensor
    }

    /// Returns the shape of the input tensor.
    pub fn size(&self) -> Vec<i64> {
        self.dimensions(0)
    }

    /// Returns the tensor size for single dimension tensors.
    pub fn size1(&self) -> Result<i64, RthError> {
        match self.size().as_slice() {
            &[s0] => Ok(s0),
            size => Err(RthError::Shape(format!("expected one dim, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for two dimension tensors.
    pub fn size2(&self) -> Result<(i64, i64), RthError> {
        match self.size().as_slice() {
            &[s0, s1] => Ok((s0, s1)),
            size => Err(RthError::Shape(format!("expected two dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for three dimension tensors.
    pub fn size3(&self) -> Result<(i64, i64, i64), RthError> {
        match self.size().as_slice() {
            &[s0, s1, s2] => Ok((s0, s1, s2)),
            size => Err(RthError::Shape(format!("expected three dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for four dimension tensors.
    pub fn size4(&self) -> Result<(i64, i64, i64, i64), RthError> {
        match self.size().as_slice() {
            &[s0, s1, s2, s3] => Ok((s0, s1, s2, s3)),
            size => Err(RthError::Shape(format!("expected four dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for five dimension tensors.
    pub fn size5(&self) -> Result<(i64, i64, i64, i64, i64), RthError> {
        match self.size().as_slice() {
            &[s0, s1, s2, s3, s4] => Ok((s0, s1, s2, s3, s4)),
            size => Err(RthError::Shape(format!("expected five dims, got {size:?}"))),
        }
    }

    /// Returns the tensor sizes for six dimension tensors.
    pub fn size6(&self) -> Result<(i64, i64, i64, i64, i64, i64), RthError> {
        match self.size().as_slice() {
            &[s0, s1, s2, s3, s4, s5] => Ok((s0, s1, s2, s3, s4, s5)),
            size => Err(RthError::Shape(format!("expected six dims, got {size:?}"))),
        }
    }

    /// Returns the stride of the input tensor.
    pub fn stride(&self) -> Vec<i64> {
        self.dimensions(1)
    }

    fn dimensions(&self, use_stride: c_int) -> Vec<i64> {
        let mut output = Vec::new();
        loop {
            let count = unsafe_torch!(at_tensor_dimensions(
                self.c_tensor,
                use_stride,
                if output.is_empty() { std::ptr::null_mut() } else { output.as_mut_ptr() },
                output.len(),
            ));
            if count <= output.len() {
                output.truncate(count);
                return output;
            }
            output.resize(count, 0);
        }
    }

    /// Returns the tensor strides for single dimension tensors.
    pub fn stride1(&self) -> Result<i64, RthError> {
        match self.stride().as_slice() {
            &[s0] => Ok(s0),
            size => Err(RthError::Shape(format!("expected one dim, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for two dimension tensors.
    pub fn stride2(&self) -> Result<(i64, i64), RthError> {
        match self.stride().as_slice() {
            &[s0, s1] => Ok((s0, s1)),
            size => Err(RthError::Shape(format!("expected two dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for three dimension tensors.
    pub fn stride3(&self) -> Result<(i64, i64, i64), RthError> {
        match self.stride().as_slice() {
            &[s0, s1, s2] => Ok((s0, s1, s2)),
            size => Err(RthError::Shape(format!("expected three dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for four dimension tensors.
    pub fn stride4(&self) -> Result<(i64, i64, i64, i64), RthError> {
        match self.stride().as_slice() {
            &[s0, s1, s2, s3] => Ok((s0, s1, s2, s3)),
            size => Err(RthError::Shape(format!("expected four dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for five dimension tensors.
    pub fn stride5(&self) -> Result<(i64, i64, i64, i64, i64), RthError> {
        match self.stride().as_slice() {
            &[s0, s1, s2, s3, s4] => Ok((s0, s1, s2, s3, s4)),
            size => Err(RthError::Shape(format!("expected five dims, got {size:?}"))),
        }
    }

    /// Returns the tensor strides for six dimension tensors.
    pub fn stride6(&self) -> Result<(i64, i64, i64, i64, i64, i64), RthError> {
        match self.stride().as_slice() {
            &[s0, s1, s2, s3, s4, s5] => Ok((s0, s1, s2, s3, s4, s5)),
            size => Err(RthError::Shape(format!("expected six dims, got {size:?}"))),
        }
    }

    /// Returns the kind of elements stored in the input tensor. Returns
    /// an error on undefined tensors and unsupported data types.
    pub fn f_kind(&self) -> Result<Kind, RthError> {
        let kind = unsafe_torch_err!(at_scalar_type(self.c_tensor));
        Kind::from_c_int(kind)
    }

    /// Returns the kind of elements stored in the input tensor. Panics
    /// an error on undefined tensors and unsupported data types.
    pub fn kind(&self) -> Kind {
        self.f_kind().unwrap()
    }

    /// Returns the device on which the input tensor is located.
    pub fn device(&self) -> Device {
        self.f_device().unwrap()
    }

    pub fn f_device(&self) -> Result<Device, RthError> {
        Ok(Device::from_c_int(unsafe_torch_err!(at_device(self.c_tensor))))
    }

    /// Prints the input tensor.
    ///
    /// Caution: this uses the C++ printer which prints the whole tensor even if
    /// it is very large.
    pub fn print(&self) {
        unsafe_torch!(at_print(self.c_tensor))
    }

    /// Returns a double value on tensors holding a single element. An error is
    /// returned otherwise.
    pub fn f_double_value(&self, idx: &[i64]) -> Result<f64, RthError> {
        Ok(unsafe_torch_err!({
            at_double_value_at_indexes(self.c_tensor, idx.as_ptr(), idx.len() as i32)
        }))
    }

    /// Returns an int value on tensors holding a single element. An error is
    /// returned otherwise.
    pub fn f_int64_value(&self, idx: &[i64]) -> Result<i64, RthError> {
        Ok(unsafe_torch_err!({
            at_int64_value_at_indexes(self.c_tensor, idx.as_ptr(), idx.len() as i32)
        }))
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
        unsafe_torch!(at_requires_grad(self.c_tensor)) != 0
    }

    /// Returns the address of the first element of this tensor.
    pub fn data_ptr(&self) -> *mut c_void {
        unsafe_torch!(at_data_ptr(self.c_tensor))
    }

    /// Returns true if the tensor is defined.
    pub fn defined(&self) -> bool {
        unsafe_torch!(at_defined(self.c_tensor) != 0)
    }

    /// Returns true if the tensor is compatible with MKL-DNN (oneDNN).
    pub fn is_mkldnn(&self) -> bool {
        unsafe_torch!(at_is_mkldnn(self.c_tensor) != 0)
    }

    /// Returns true if the tensor is sparse.
    pub fn is_sparse(&self) -> bool {
        unsafe_torch!(at_is_sparse(self.c_tensor) != 0)
    }

    /// Copies `numel` elements from `self` to `dst`.
    pub fn f_copy_data_u8(&self, dst: &mut [u8], numel: usize) -> Result<(), RthError> {
        let elt_size = self.f_kind()?.elt_size_in_bytes();
        if numel.checked_mul(elt_size).is_none_or(|bytes| dst.len() < bytes) {
            return Err(RthError::Shape(format!("slice len < {numel} elements")));
        }
        unsafe_torch_err!(at_tensor_copy_bytes(
            self.c_tensor,
            dst.as_mut_ptr(),
            dst.len(),
            numel,
            -1,
        ));
        Ok(())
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
    ) -> Result<(), RthError> {
        if T::KIND != self.f_kind()? {
            return Err(RthError::Kind(format!(
                "incoherent elt kind, {:?} != {:?}",
                self.f_kind(),
                T::KIND
            )));
        }
        if dst.len() < numel {
            return Err(RthError::Shape(format!("slice len < {numel}")));
        }
        unsafe_torch_err!(at_tensor_copy_bytes(
            self.c_tensor,
            dst.as_mut_ptr().cast(),
            std::mem::size_of_val(dst),
            numel,
            T::KIND.c_int(),
        ));
        Ok(())
    }

    /// Copies `numel` elements from `self` to `dst`.
    pub fn copy_data<T: kind::Element>(&self, dst: &mut [T], numel: usize) {
        self.f_copy_data(dst, numel).unwrap()
    }

    // This is similar to vec_... but faster as it directly blits the data.
    /// Converts a slice to a tensor.
    pub fn f_from_slice<T: kind::Element>(data: &[T]) -> Result<Tensor, RthError> {
        let len = i64::try_from(data.len())
            .map_err(|_| RthError::Shape("tensor slice is too long".into()))?;
        let c_tensor = unsafe_torch_err!(at_tensor_from_bytes(
            data.as_ptr().cast(),
            std::mem::size_of_val(data),
            [len].as_ptr(),
            1,
            T::KIND.c_int(),
        ));
        Ok(Tensor { c_tensor })
    }

    /// Converts a slice to a tensor.
    pub fn from_slice<T: kind::Element>(data: &[T]) -> Tensor {
        Self::f_from_slice(data).unwrap()
    }

    /// Converts some byte data to a tensor with some specified kind and shape.
    pub fn f_from_data_size(data: &[u8], size: &[i64], kind: Kind) -> Result<Tensor, RthError> {
        let c_tensor = unsafe_torch_err!(at_tensor_from_bytes(
            data.as_ptr(),
            data.len(),
            size.as_ptr(),
            size.len(),
            kind.c_int(),
        ));
        Ok(Tensor { c_tensor })
    }

    /// Moves a Rust vector into CPU tensor storage without copying its elements.
    /// Native tensor aliases keep the allocation alive. The storage cannot be resized.
    pub fn f_from_owned_vec<T: rth_sys::tensor::TensorElement>(
        data: Vec<T>,
        shape: &[i64],
    ) -> Result<Self, RthError> {
        Self::f_from_owned_vec_in(data, shape)
    }

    /// Moves a Rust vector and its allocator into CPU tensor storage without copying.
    /// Native tensor aliases keep the allocation alive. The storage cannot be resized.
    /// LibTorch may release the allocation on another thread.
    pub fn f_from_owned_vec_in<T, A>(data: Vec<T, A>, shape: &[i64]) -> Result<Self, RthError>
    where
        T: rth_sys::tensor::TensorElement,
        A: std::alloc::Allocator + Send + 'static,
    {
        unsafe extern "C" fn release<T, A: std::alloc::Allocator>(owner: *mut c_void) {
            // The native constructor consumes exactly one owner created below.
            unsafe { drop(Box::from_raw(owner.cast::<Vec<T, A>>())) };
        }

        if data.is_empty() {
            return Self::f_from_data_size(&[], shape, Kind::from_c_int(T::KIND)?);
        }
        let mut owner = Box::new(data);
        let ptr = owner.as_mut_ptr().cast();
        let bytes = std::mem::size_of_val(owner.as_slice());
        let owner = Box::into_raw(owner).cast();
        let c_tensor = unsafe_torch_err!(at_tensor_from_owned_data(
            ptr,
            bytes,
            shape.as_ptr(),
            shape.len(),
            T::KIND,
            owner,
            release::<T, A>,
        ));
        Ok(Tensor { c_tensor })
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
    ) -> Result<Tensor, RthError> {
        let data = data as *const c_void;
        #[allow(unused_unsafe)]
        let c_tensor = unsafe_torch_err!(at_tensor_of_blob(
            data,
            size.as_ptr(),
            size.len(),
            strides.as_ptr(),
            strides.len(),
            kind.c_int(),
            device.c_int()
        ));
        Ok(Tensor { c_tensor })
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
        let c_tensor = unsafe_torch!(at_shallow_clone(self.c_tensor));
        Tensor { c_tensor }
    }

    /// Gets the sub-tensor at the given index.
    pub fn f_get(&self, index: i64) -> Result<Tensor, RthError> {
        let index = i32::try_from(index)
            .map_err(|_| RthError::Shape("tensor index is out of range".into()))?;
        let c_tensor = unsafe_torch_err!(at_get(self.c_tensor, index));
        Ok(Tensor { c_tensor })
    }

    /// Gets the sub-tensor at the given index.
    pub fn get(&self, index: i64) -> Tensor {
        self.f_get(index).unwrap()
    }

    /// Copies values from the argument tensor to the input tensor.
    pub fn f_copy_(&mut self, src: &Tensor) -> Result<(), RthError> {
        unsafe_torch_err!(at_copy_(self.c_tensor, src.c_tensor));
        Ok(())
    }

    /// Copies values from the argument tensor to the input tensor.
    pub fn copy_(&mut self, src: &Tensor) {
        self.f_copy_(src).unwrap()
    }

    /// Returns a string representation for the tensor.
    ///
    /// The representation will contain all the tensor element hence may be huge for
    /// large tensors.
    pub fn to_string(&self, lw: i64) -> Result<String, RthError> {
        let s = unsafe_torch_err!(ptr_to_string(rth_sys::at_to_string(self.c_tensor, lw as c_int)));
        match s {
            None => Err(RthError::Kind("nullptr representation".to_string())),
            Some(s) => Ok(s),
        }
    }
}

impl Default for Tensor {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        unsafe { at_free(self.c_tensor) };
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;
    use std::mem::ManuallyDrop;

    #[test]
    fn named_tensor_callback_returns_invalid_utf8_as_an_error() -> crate::Result<()> {
        let tensor = ManuallyDrop::new(Tensor::f_from_slice(&[1i64])?);
        let mut output = NamedTensors::default();
        add_callback(
            (&mut output as *mut NamedTensors).cast(),
            b"invalid\xff\0".as_ptr().cast(),
            tensor.c_tensor,
        );
        let error = output.finish().unwrap_err();
        assert!(error.source().is_some_and(|source| source.is::<std::str::Utf8Error>()));
        Ok(())
    }
}
