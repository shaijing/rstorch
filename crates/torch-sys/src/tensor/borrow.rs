//! Borrowed native tensor handles for FFI arguments.

use super::{CTensor, TensorHandle};
use std::marker::PhantomData;
use std::ptr::NonNull;

/// A borrowed native Tensor handle. The original owner keeps it alive.
#[derive(Clone, Copy, Debug)]
pub struct TensorRef<'a> {
    pointer: NonNull<CTensor>,
    _owner: PhantomData<&'a TensorHandle>,
}

impl<'a> From<&'a TensorHandle> for TensorRef<'a> {
    fn from(tensor: &'a TensorHandle) -> Self {
        tensor.as_tensor_ref()
    }
}

impl<'a> TensorRef<'a> {
    pub(super) fn new(pointer: NonNull<CTensor>, _owner: &'a TensorHandle) -> Self {
        Self { pointer, _owner: PhantomData }
    }

    /// Returns a borrowed pointer. Access through it requires the native contract.
    pub fn as_ptr(self) -> *mut CTensor {
        self.pointer.as_ptr()
    }
}

const INLINE_CAPACITY: usize = 8;

/// Keeps the input handles borrowed until the native call completes.
pub(crate) struct TensorPointers<'a> {
    storage: Pointers,
    _borrow: PhantomData<TensorRef<'a>>,
}

enum Pointers {
    Inline { values: [*mut CTensor; INLINE_CAPACITY], len: usize },
    Heap(Vec<*mut CTensor>),
}

impl<'a> TensorPointers<'a> {
    #[inline]
    pub(crate) fn new(values: impl IntoIterator<Item = TensorRef<'a>>) -> Self {
        Self::collect(values.into_iter().map(Some))
    }

    #[inline]
    pub(crate) fn optional(values: impl IntoIterator<Item = Option<TensorRef<'a>>>) -> Self {
        Self::collect(values.into_iter())
    }

    #[inline]
    fn collect(values: impl Iterator<Item = Option<TensorRef<'a>>>) -> Self {
        let mut pointers =
            values.map(|value| value.map_or(std::ptr::null_mut(), TensorRef::as_ptr));
        let storage = if pointers.size_hint().0 > INLINE_CAPACITY {
            Pointers::Heap(pointers.collect())
        } else {
            let mut values = [std::ptr::null_mut(); INLINE_CAPACITY];
            let mut len = 0;
            while len < INLINE_CAPACITY {
                let Some(pointer) = pointers.next() else {
                    break;
                };
                values[len] = pointer;
                len += 1;
            }
            match pointers.next() {
                None => Pointers::Inline { values, len },
                Some(pointer) => {
                    let mut heap = Vec::from(values);
                    heap.push(pointer);
                    heap.extend(pointers);
                    Pointers::Heap(heap)
                }
            }
        };
        Self { storage, _borrow: PhantomData }
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const *mut CTensor {
        match &self.storage {
            Pointers::Inline { values, .. } => values.as_ptr(),
            Pointers::Heap(values) => values.as_ptr(),
        }
    }

    #[inline]
    pub(crate) fn len_i32(&self) -> Result<i32, String> {
        let len = match &self.storage {
            Pointers::Inline { len, .. } => *len,
            Pointers::Heap(values) => values.len(),
        };
        i32::try_from(len).map_err(|_| "ATen tensor list is too long".into())
    }
}
