use crate::Tensor;

/// Padding along each spatial axis, or padding derived from the kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvPadding<const D: usize> {
    Explicit([i64; D]),
    Valid,
    Same,
}

#[derive(Debug, Clone, Copy)]
pub struct ConvOptions<const D: usize> {
    pub stride: [i64; D],
    pub padding: ConvPadding<D>,
    pub dilation: [i64; D],
    pub groups: i64,
}

impl<const D: usize> Default for ConvOptions<D> {
    fn default() -> Self {
        Self { stride: [1; D], padding: ConvPadding::Explicit([0; D]), dilation: [1; D], groups: 1 }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ConvTransposeOptions<const D: usize> {
    pub stride: [i64; D],
    pub padding: [i64; D],
    pub output_padding: [i64; D],
    pub dilation: [i64; D],
    pub groups: i64,
}

impl<const D: usize> Default for ConvTransposeOptions<D> {
    fn default() -> Self {
        Self {
            stride: [1; D],
            padding: [0; D],
            output_padding: [0; D],
            dilation: [1; D],
            groups: 1,
        }
    }
}

macro_rules! convolution {
    ($conv:ident, $padding:ident, $transpose:ident, $dim:literal) => {
        #[doc = concat!("Applies a ", stringify!($dim), "-dimensional convolution.")]
        pub fn $conv(
            input: &Tensor,
            weight: &Tensor,
            bias: Option<&Tensor>,
            options: ConvOptions<$dim>,
        ) -> Tensor {
            let ConvOptions { stride, padding, dilation, groups } = options;
            if let ConvPadding::Explicit(padding) = padding {
                input.$conv(weight, bias, &stride[..], &padding[..], &dilation[..], groups)
            } else {
                let padding = if padding == ConvPadding::Same { "same" } else { "valid" };
                input.$padding(weight, bias, &stride[..], padding, &dilation[..], groups)
            }
        }

        #[doc = concat!("Applies a ", stringify!($dim), "-dimensional transposed convolution.")]
        pub fn $transpose(
            input: &Tensor,
            weight: &Tensor,
            bias: Option<&Tensor>,
            options: ConvTransposeOptions<$dim>,
        ) -> Tensor {
            input.$transpose(
                weight,
                bias,
                &options.stride[..],
                &options.padding[..],
                &options.output_padding[..],
                options.groups,
                &options.dilation[..],
            )
        }
    };
}

convolution!(conv1d, conv1d_padding, conv_transpose1d, 1);
convolution!(conv2d, conv2d_padding, conv_transpose2d, 2);
convolution!(conv3d, conv3d_padding, conv_transpose3d, 3);

pub fn bilinear(
    input1: &Tensor,
    input2: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Tensor {
    Tensor::bilinear(input1, input2, weight, bias)
}
