//! Scalar representations accepted by safe native slice constructors.

mod private {
    pub trait Sealed {}
}

/// A Rust primitive that can be copied directly to and from native Tensor storage.
pub trait TensorElement: private::Sealed + Send + 'static {
    /// LibTorch's scalar type code.
    const KIND: i32;
}

macro_rules! tensor_elements {
    ($($ty:ty => $kind:literal),+ $(,)?) => {
        $(
            impl private::Sealed for $ty {}
            impl TensorElement for $ty {
                const KIND: i32 = $kind;
            }
        )+
    };
}

tensor_elements!(
    u8 => 0,
    i8 => 1,
    i16 => 2,
    i32 => 3,
    i64 => 4,
    f32 => 6,
    f64 => 7,
    bool => 11,
);
