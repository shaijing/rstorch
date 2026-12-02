//! Sparse tensor constructors and operations.

include!(concat!(env!("OUT_DIR"), "/sparse.rs"));

/// Checks COO dimensions, indices and coalescing without changing global state.
pub fn check_coo_invariants(
    indices: &Tensor,
    values: &Tensor,
    size: &[i64],
    coalesced: bool,
) -> crate::Result<()> {
    Tensor::f_internal_validate_sparse_coo_tensor_args(indices, values, size, coalesced, false)
}

/// Checks the indices, blocks and dimensions of a compressed sparse tensor.
pub fn check_compressed_invariants(
    compressed_indices: &Tensor,
    plain_indices: &Tensor,
    values: &Tensor,
    size: &[i64],
    layout: Layout,
) -> crate::Result<()> {
    if !matches!(
        layout,
        Layout::SparseCsr | Layout::SparseCsc | Layout::SparseBsr | Layout::SparseBsc
    ) {
        return Err(RthError::Shape("expected a CSR, CSC, BSR or BSC layout".into()));
    }
    Tensor::f_internal_validate_sparse_compressed_tensor_args(
        compressed_indices,
        plain_indices,
        values,
        size,
        layout,
        false,
    )
}

/// CUTLASS packed sparse matrix and its metadata. Multiplication uses the
/// native CUDA kernels and their device, dtype, and alignment constraints.
#[derive(Debug)]
pub struct SemiStructuredTensor {
    values: Tensor,
    metadata: Tensor,
    shape: [i64; 2],
}

/// Packs consecutive 2:4 groups for Half, BFloat16 and Int8, or 1:2 groups
/// for Float. Each group must have the exact number of nonzero entries.
pub fn to_sparse_semi_structured(input: &Tensor) -> crate::Result<SemiStructuredTensor> {
    let (rows, cols) = input.size2()?;
    let (group, row_alignment, col_alignment) = match input.kind() {
        Kind::Half | Kind::BFloat16 => (4, 32, 16),
        Kind::Int8 => (4, 16, 32),
        Kind::Float => (2, 32, 8),
        _ => return Err(RthError::Shape("unsupported semi-structured dtype".into())),
    };
    if !input.device().is_cuda()
        || rows == 0
        || cols == 0
        || rows % row_alignment != 0
        || cols % col_alignment != 0
    {
        return Err(RthError::Shape(
            "semi-structured conversion requires a nonempty aligned CUDA matrix".into(),
        ));
    }
    let counts = input.f_ne(0)?.f_reshape([rows, cols / group, group])?.f_sum_dim_intlist(
        &[-1i64][..],
        false,
        Kind::Int64,
    )?;
    if counts.f_ne(group / 2)?.f_any()?.f_int64_value(&[])? != 0 {
        return Err(RthError::Shape(
            "every semi-structured group must be exactly half nonzero".into(),
        ));
    }
    let (values, metadata) = Tensor::f_internal_to_sparse_semi_structured(&input.f_contiguous()?)?;
    Ok(SemiStructuredTensor { values, metadata, shape: [rows, cols] })
}

impl SemiStructuredTensor {
    pub fn values(&self) -> &Tensor {
        &self.values
    }
    pub fn metadata(&self) -> &Tensor {
        &self.metadata
    }
    pub fn shape(&self) -> [i64; 2] {
        self.shape
    }

    pub fn mm(&self, other: &Tensor, out_kind: Option<Kind>) -> crate::Result<Tensor> {
        if other.size2()?.0 != self.shape[1] {
            return Err(RthError::Shape(
                "semi-structured matrix product has mismatched inner dimensions".into(),
            ));
        }
        Tensor::f_internal_sparse_semi_structured_mm(&self.values, &self.metadata, other, out_kind)
    }

    pub fn linear(
        &self,
        input: &Tensor,
        bias: Option<&Tensor>,
        out_kind: Option<Kind>,
    ) -> crate::Result<Tensor> {
        let mut output_shape = input.size();
        if output_shape.pop() != Some(self.shape[1]) {
            return Err(RthError::Shape(
                "semi-structured linear input has the wrong feature size".into(),
            ));
        }
        output_shape.push(self.shape[0]);
        let rhs = input.f_reshape([-1, self.shape[1]])?.f_contiguous()?.f_transpose(0, 1)?;
        let output = match bias {
            Some(bias) => bias.f_internal_sparse_semi_structured_addmm(
                &self.values,
                &self.metadata,
                &rhs,
                1,
                1,
                out_kind,
            )?,
            None => self.mm(&rhs, out_kind)?,
        };
        output.f_transpose(0, 1)?.f_reshape(output_shape)
    }
}
