//! Nested tensor construction and conversion.

include!(concat!(env!("OUT_DIR"), "/nested.rs"));

/// A packed batch of tensors whose leading dimension varies across rows.
///
/// Values use the shape `[total_length, ...]` and offsets include the final
/// length. Ordinary dense operations apply to the values without padding.
#[derive(Debug)]
pub struct JaggedTensor {
    values: Tensor,
    offsets: Vec<i64>,
}

impl JaggedTensor {
    pub fn from_offsets(values: Tensor, offsets: Vec<i64>) -> crate::Result<Self> {
        if !values.defined()
            || values.dim() == 0
            || offsets.first() != Some(&0)
            || !offsets.is_sorted()
            || offsets.last() != Some(&values.size()[0])
        {
            return Err(jagged_error(
                "offsets must be nondecreasing, start at zero, and end at the leading values size",
            ));
        }
        Ok(Self { values, offsets })
    }

    /// Converts a one-dimensional Int64 offsets tensor to the packed representation.
    pub fn from_offset_tensor(values: Tensor, offsets: &Tensor) -> crate::Result<Self> {
        if offsets.dim() != 1 || offsets.kind() != Kind::Int64 {
            return Err(jagged_error("offsets must be a one-dimensional Int64 tensor"));
        }
        Self::from_offsets(values, Vec::<i64>::try_from(&offsets.f_to_device(Device::Cpu)?)?)
    }

    /// Packs rows with equal trailing shape, dtype, and device.
    pub fn from_rows(rows: &[Tensor]) -> crate::Result<Self> {
        let first = rows
            .first()
            .filter(|row| row.defined() && row.dim() > 0)
            .ok_or_else(|| jagged_error("provide at least one non-scalar row"))?;
        let shape = first.size();
        let mut offsets = vec![0i64];
        let mut count = 0i64;
        for row in rows {
            if !row.defined()
                || row.dim() == 0
                || row.size()[1..] != shape[1..]
                || row.kind() != first.kind()
                || row.device() != first.device()
            {
                return Err(jagged_error(
                    "jagged rows must share trailing shape, dtype, and device",
                ));
            }
            count = count
                .checked_add(row.size()[0])
                .ok_or_else(|| jagged_error("jagged length overflow"))?;
            offsets.push(count);
        }
        Self::from_offsets(Tensor::f_cat(rows, 0)?, offsets)
    }

    /// Packs slices of the sequence dimension of a dense `[batch, length, ...]` tensor.
    pub fn from_padded(input: &Tensor, starts: &[i64], lengths: &[i64]) -> crate::Result<Self> {
        let shape = input.size();
        if shape.len() < 2 || starts.len() != lengths.len() || starts.len() != shape[0] as usize {
            return Err(jagged_error("provide one start and length per batch row"));
        }
        if starts.is_empty() {
            return Self::from_offsets(input.f_flatten(0, 1)?, vec![0]);
        }
        let rows = input
            .f_unbind(0)?
            .into_iter()
            .zip(starts.iter().zip(lengths))
            .map(|(row, (&start, &length))| row.f_narrow(0, start, length))
            .collect::<crate::Result<Vec<_>>>()?;
        Self::from_rows(&rows)
    }

    pub fn values(&self) -> &Tensor {
        &self.values
    }

    pub fn offsets(&self) -> &[i64] {
        &self.offsets
    }

    pub fn offsets_tensor(&self) -> crate::Result<Tensor> {
        Tensor::f_from_slice(&self.offsets)?.f_to_device(self.values.device())
    }

    pub fn to_rows(&self) -> crate::Result<Vec<Tensor>> {
        self.offsets
            .windows(2)
            .map(|offset| self.values.f_narrow(0, offset[0], offset[1] - offset[0]))
            .collect()
    }

    pub fn to_padded(&self, padding: f64, length: Option<i64>) -> crate::Result<Tensor> {
        let max = self.offsets.windows(2).map(|offset| offset[1] - offset[0]).max().unwrap_or(0);
        let length = length.unwrap_or(max);
        if length < max {
            return Err(jagged_error("padded length cannot truncate a row"));
        }
        let mut pad = vec![0; self.values.dim() * 2];
        let last = pad.len() - 1;
        let rows = self.to_rows()?;
        if rows.is_empty() {
            let mut shape = vec![0, length];
            shape.extend_from_slice(&self.values.size()[1..]);
            return self.values.f_reshape(shape);
        }
        let padded = rows
            .iter()
            .map(|row| {
                pad[last] = length - row.size()[0];
                row.f_pad(&pad[..], "constant", padding)
            })
            .collect::<crate::Result<Vec<_>>>()?;
        Tensor::f_stack(&padded, 0)
    }

    /// Narrows the ragged sequence dimension independently in each row.
    pub fn narrow(&self, starts: &[i64], lengths: &[i64]) -> crate::Result<Self> {
        if starts.len() != lengths.len() || starts.len() + 1 != self.offsets.len() {
            return Err(jagged_error("provide one start and length per jagged row"));
        }
        if starts.is_empty() {
            return Self::from_offsets(self.values.shallow_clone(), vec![0]);
        }
        let rows = self
            .to_rows()?
            .into_iter()
            .zip(starts.iter().zip(lengths))
            .map(|(row, (&start, &length))| row.f_narrow(0, start, length))
            .collect::<crate::Result<Vec<_>>>()?;
        Self::from_rows(&rows)
    }

    /// Selects elements per row, flattening each selected row as in masked_select.
    pub fn masked_select(&self, mask: &Self) -> crate::Result<Self> {
        if self.offsets != mask.offsets || mask.values.kind() != Kind::Bool {
            return Err(jagged_error("a jagged mask must be boolean and share the row offsets"));
        }
        if self.offsets.len() == 1 {
            return Self::from_offsets(self.values.f_reshape([0])?, vec![0]);
        }
        let rows = self
            .to_rows()?
            .into_iter()
            .zip(mask.to_rows()?)
            .map(|(row, mask)| row.f_masked_select(&mask))
            .collect::<crate::Result<Vec<_>>>()?;
        Self::from_rows(&rows)
    }
}

fn jagged_error(message: &str) -> RthError {
    RthError::Shape(message.into())
}
