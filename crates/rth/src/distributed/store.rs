use super::{error, millis};
use crate::{Result, Tensor};
use libc::c_void;
use rth_sys::distributed as ffi;
use std::{ffi::CString, path::Path, ptr::NonNull, sync::Arc, time::Duration};

#[derive(Debug, Clone)]
pub struct Store(Arc<StoreHandle>);

#[derive(Debug)]
struct StoreHandle(NonNull<c_void>);

// c10d stores provide thread-safe set, get and wait operations.
unsafe impl Send for StoreHandle {}
unsafe impl Sync for StoreHandle {}

impl Drop for StoreHandle {
    fn drop(&mut self) {
        unsafe { ffi::at_dist_store_free(self.0.as_ptr()) }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct TcpStoreOptions {
    pub port: u16,
    pub is_server: bool,
    pub workers: Option<i32>,
    pub wait_for_workers: bool,
    pub timeout: Duration,
}

impl Default for TcpStoreOptions {
    fn default() -> Self {
        Self {
            port: 29500,
            is_server: false,
            workers: None,
            wait_for_workers: true,
            timeout: Duration::from_secs(300),
        }
    }
}

impl Store {
    /// In-memory rendezvous for participants in the same process.
    pub fn hash(timeout: Duration) -> Result<Self> {
        Self::new(unsafe_torch_err!(ffi::at_dist_hash_store(millis(timeout)?)))
    }

    /// File-backed rendezvous. Use a distinct path for each run.
    pub fn file(path: impl AsRef<Path>, workers: i32, timeout: Duration) -> Result<Self> {
        if workers <= 0 {
            return Err(error("FileStore requires a positive worker count"));
        }
        let path = CString::new(path.as_ref().as_os_str().as_encoded_bytes())?;
        Self::new(unsafe_torch_err!(ffi::at_dist_file_store(
            path.as_ptr(),
            workers,
            millis(timeout)?
        )))
    }

    /// TCP rendezvous. A server can request an ephemeral port with port zero.
    pub fn tcp(host: &str, options: TcpStoreOptions) -> Result<Self> {
        if options.workers.is_some_and(|workers| workers <= 0)
            || (!options.is_server && options.port == 0)
        {
            return Err(error("invalid TCPStore worker count or port"));
        }
        let host = CString::new(host)?;
        Self::new(unsafe_torch_err!(ffi::at_dist_tcp_store(
            host.as_ptr(),
            options.port,
            options.is_server,
            options.workers.unwrap_or(0),
            options.wait_for_workers,
            millis(options.timeout)?,
        )))
    }

    pub fn tcp_port(&self) -> Result<u16> {
        Ok(unsafe_torch_err!(ffi::at_dist_tcp_port(self.raw())))
    }

    /// Shares the store with a prefix prepended to each key.
    pub fn with_prefix(&self, prefix: &str) -> Result<Self> {
        let prefix = CString::new(prefix)?;
        Self::new(unsafe_torch_err!(ffi::at_dist_prefix_store(prefix.as_ptr(), self.raw())))
    }

    pub fn set(&self, key: &str, value: &[u8]) -> Result<()> {
        let key = CString::new(key)?;
        unsafe_torch_err!(ffi::at_dist_store_set(
            self.raw(),
            key.as_ptr(),
            value.as_ptr(),
            value.len()
        ));
        Ok(())
    }

    pub fn get(&self, key: &str) -> Result<Vec<u8>> {
        let key = CString::new(key)?;
        let data = unsafe_torch_err!(ffi::at_dist_store_get(self.raw(), key.as_ptr()));
        Vec::try_from(&unsafe { Tensor::from_ptr(data) })
    }

    pub fn add(&self, key: &str, increment: i64) -> Result<i64> {
        let key = CString::new(key)?;
        Ok(unsafe_torch_err!(ffi::at_dist_store_add(self.raw(), key.as_ptr(), increment)))
    }

    pub fn delete(&self, key: &str) -> Result<bool> {
        let key = CString::new(key)?;
        Ok(unsafe_torch_err!(ffi::at_dist_store_delete(self.raw(), key.as_ptr())))
    }

    pub fn check(&self, keys: &[&str]) -> Result<bool> {
        let keys = keys
            .iter()
            .map(|key| CString::new(*key))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let pointers: Vec<_> = keys.iter().map(|key| key.as_ptr()).collect();
        Ok(unsafe_torch_err!(ffi::at_dist_store_check(
            self.raw(),
            pointers.as_ptr(),
            pointers.len()
        )))
    }

    pub fn wait(&self, keys: &[&str], timeout: Option<Duration>) -> Result<()> {
        let keys = keys
            .iter()
            .map(|key| CString::new(*key))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let pointers: Vec<_> = keys.iter().map(|key| key.as_ptr()).collect();
        let timeout = timeout.map(millis).transpose()?.unwrap_or(-1);
        unsafe_torch_err!(ffi::at_dist_store_wait(
            self.raw(),
            pointers.as_ptr(),
            pointers.len(),
            timeout
        ));
        Ok(())
    }

    fn new(raw: *mut c_void) -> Result<Self> {
        NonNull::new(raw)
            .map(|value| Self(Arc::new(StoreHandle(value))))
            .ok_or_else(|| error("c10d store creation failed"))
    }

    pub(super) fn raw(&self) -> *mut c_void {
        self.0 .0.as_ptr()
    }
}
