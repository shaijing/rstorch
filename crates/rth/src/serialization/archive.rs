use super::ReadSeekAdapter;
use crate::tensor::{NamedTensors, add_callback};
use crate::utils::with_native_file;
use crate::{Device, RthError, Tensor};
use libc::c_void;
use rth_sys::io::ReadStream;
use rth_sys::*;
use std::io::{Read, Seek, Write};
use std::path::Path;

impl Tensor {
    /// Loads a tensor from a file.
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn load<T: AsRef<Path>>(path: T) -> Result<Tensor, RthError> {
        with_native_file(path.as_ref(), "load tensor from", |path| {
            let c_tensor = unsafe_torch_err!(at_load(path.as_ptr()));
            Ok(Tensor { c_tensor })
        })
    }

    /// Loads a tensor from a stream.
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn load_from_stream<T: Read + Seek>(stream: T) -> Result<Tensor, RthError> {
        let adapter = ReadSeekAdapter::new(stream);
        let boxed_stream: Box<Box<dyn ReadStream>> = Box::new(Box::new(adapter));
        let c_tensor =
            unsafe_torch_err!(at_load_from_stream(Box::into_raw(boxed_stream) as *mut c_void,));
        Ok(Tensor { c_tensor })
    }

    /// Saves a tensor to a file.
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn save<T: AsRef<Path>>(&self, path: T) -> Result<(), RthError> {
        with_native_file(path.as_ref(), "save tensor to", |path| {
            unsafe_torch_err!(at_save(self.c_tensor, path.as_ptr()));
            Ok(())
        })
    }

    /// Saves a tensor to a stream.
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn save_to_stream<W: Write>(&self, stream: W) -> Result<(), RthError> {
        let boxed_stream: Box<Box<dyn Write>> = Box::new(Box::new(stream));
        unsafe_torch_err!(at_save_to_stream(
            self.c_tensor,
            Box::into_raw(boxed_stream) as *mut c_void,
        ));
        Ok(())
    }

    /// Saves some named tensors to a file
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn save_multi<S: AsRef<str>, T: AsRef<Tensor>, P: AsRef<Path>>(
        named_tensors: &[(S, T)],
        path: P,
    ) -> Result<(), RthError> {
        with_native_file(path.as_ref(), "save tensor archive to", |path| {
            let c_tensors =
                named_tensors.iter().map(|nt| nt.1.as_ref().c_tensor).collect::<Vec<_>>();
            let names = named_tensors
                .iter()
                .map(|nt| nt.0.as_ref().replace('.', "|").into_bytes())
                .map(std::ffi::CString::new)
                .collect::<Result<Vec<_>, _>>()?;
            let name_ptrs = names.iter().map(|n| n.as_ptr()).collect::<Vec<_>>();
            unsafe_torch_err!(at_save_multi(
                c_tensors.as_ptr(),
                name_ptrs.as_ptr(),
                names.len() as i32,
                path.as_ptr(),
            ));
            Ok(())
        })
    }

    /// Saves some named tensors to a stream
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn save_multi_to_stream<S: AsRef<str>, T: AsRef<Tensor>, W: Write>(
        named_tensors: &[(S, T)],
        stream: W,
    ) -> Result<(), RthError> {
        let c_tensors = named_tensors.iter().map(|nt| nt.1.as_ref().c_tensor).collect::<Vec<_>>();
        let names = named_tensors
            .iter()
            .map(|nt| nt.0.as_ref().replace('.', "|").into_bytes())
            .map(std::ffi::CString::new)
            .collect::<Result<Vec<_>, _>>()?;
        let name_ptrs = names.iter().map(|n| n.as_ptr()).collect::<Vec<_>>();
        let boxed_stream: Box<Box<dyn Write>> = Box::new(Box::new(stream));
        unsafe_torch_err!(at_save_multi_to_stream(
            c_tensors.as_ptr(),
            name_ptrs.as_ptr(),
            names.len() as i32,
            Box::into_raw(boxed_stream) as *mut c_void,
        ));
        Ok(())
    }

    /// Loads some named tensors from a file
    ///
    /// The file format is the same as the one used for modules in the PyTorch C++ API.
    /// It commonly uses the .ot extension.
    pub fn load_multi<T: AsRef<Path>>(path: T) -> Result<Vec<(String, Tensor)>, RthError> {
        with_native_file(path.as_ref(), "load tensor archive from", |path| {
            let mut tensors = NamedTensors::default();
            unsafe_torch_err!(at_load_callback(
                path.as_ptr(),
                (&mut tensors as *mut NamedTensors).cast(),
                add_callback
            ));
            tensors.finish()
        })
    }

    /// Loads some named tensors from a file to a given device
    ///
    /// The file format is the same as the one used for modules in the PyTorch C++ API.
    /// It commonly uses the .ot extension.
    pub fn load_multi_with_device<T: AsRef<Path>>(
        path: T,
        device: Device,
    ) -> Result<Vec<(String, Tensor)>, RthError> {
        with_native_file(path.as_ref(), "load tensor archive from", |path| {
            let mut tensors = NamedTensors::default();
            unsafe_torch_err!(at_load_callback_with_device(
                path.as_ptr(),
                (&mut tensors as *mut NamedTensors).cast(),
                add_callback,
                device.c_int(),
            ));
            tensors.finish()
        })
    }

    /// Loads some named tensors from a zip file
    ///
    /// The expected file format is a zip archive containing a data.pkl file describing
    /// the embedded tensors. These are commonly used with the .bin extension to export
    /// PyTorch models and weights using the Python api.
    pub fn loadz_multi<T: AsRef<Path>>(path: T) -> Result<Vec<(String, Tensor)>, RthError> {
        with_native_file(path.as_ref(), "load PyTorch ZIP archive from", |path| {
            let mut tensors = NamedTensors::default();
            unsafe_torch_err!(at_loadz_callback(
                path.as_ptr(),
                (&mut tensors as *mut NamedTensors).cast(),
                add_callback
            ));
            tensors.finish()
        })
    }

    /// Loads some named tensors from a zip file to a given device
    ///
    /// The expected file format is a zip archive containing a data.pkl file describing
    /// the embedded tensors. These are commonly used with the .bin extension to export
    /// PyTorch models and weights using the Python api.
    pub fn loadz_multi_with_device<T: AsRef<Path>>(
        path: T,
        device: Device,
    ) -> Result<Vec<(String, Tensor)>, RthError> {
        with_native_file(path.as_ref(), "load PyTorch ZIP archive from", |path| {
            let mut tensors = NamedTensors::default();
            unsafe_torch_err!(at_loadz_callback_with_device(
                path.as_ptr(),
                (&mut tensors as *mut NamedTensors).cast(),
                add_callback,
                device.c_int(),
            ));
            tensors.finish()
        })
    }

    /// Loads some named tensors from a stream
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn load_multi_from_stream<T: Read + Seek>(
        stream: T,
    ) -> Result<Vec<(String, Tensor)>, RthError> {
        let adapter = ReadSeekAdapter::new(stream);
        let boxed_stream: Box<Box<dyn ReadStream>> = Box::new(Box::new(adapter));
        let mut tensors = NamedTensors::default();
        unsafe_torch_err!(at_load_from_stream_callback(
            Box::into_raw(boxed_stream) as *mut c_void,
            (&mut tensors as *mut NamedTensors).cast(),
            add_callback,
            false,
            0,
        ));
        tensors.finish()
    }

    /// Loads some named tensors from a stream to a given device
    ///
    /// The file format is the same as the one used by the PyTorch C++ API.
    pub fn load_multi_from_stream_with_device<T: Read + Seek>(
        stream: T,
        device: Device,
    ) -> Result<Vec<(String, Tensor)>, RthError> {
        let adapter = ReadSeekAdapter::new(stream);
        let boxed_stream: Box<Box<dyn ReadStream>> = Box::new(Box::new(adapter));
        let mut tensors = NamedTensors::default();
        unsafe_torch_err!(at_load_from_stream_callback(
            Box::into_raw(boxed_stream) as *mut c_void,
            (&mut tensors as *mut NamedTensors).cast(),
            add_callback,
            true,
            device.c_int(),
        ));
        tensors.finish()
    }
}
