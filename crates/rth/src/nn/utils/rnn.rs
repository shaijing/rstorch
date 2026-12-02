//! Padding, packing and restoring variable-length batches.
//!
//! ```
//! use rth::{Device, Tensor, nn::{self, PackedRNN}};
//! use rth::nn::utils::rnn::{pack_sequence, pad_packed_sequence};
//!
//! # fn main() -> rth::Result<()> {
//! let store = nn::VarStore::new(Device::Cpu);
//! let lstm = nn::lstm(store.root(), 1, 4, Default::default());
//! let rows = [
//!     Tensor::from_slice(&[1.0f32]).reshape([1, 1]),
//!     Tensor::from_slice(&[2.0f32, 3.0]).reshape([2, 1]),
//! ];
//! let packed = pack_sequence(&rows, false)?;
//! let (output, state) = lstm.seq_packed(&packed)?;
//! let (padded, lengths) = pad_packed_sequence(&output, true, 0.0, None)?;
//! assert_eq!(padded.size(), [2, 2, 4]);
//! assert_eq!(Vec::<i64>::try_from(&lengths)?, [1, 2]);
//! assert_eq!(state.h().size(), [1, 2, 4]);
//! # Ok(())
//! # }
//! ```

use crate::{Device, Kind, Result, RthError, Tensor};
use std::borrow::Borrow;

#[derive(Debug, Clone, Copy)]
pub struct PackOptions {
    pub batch_first: bool,
    pub enforce_sorted: bool,
}

impl Default for PackOptions {
    fn default() -> Self {
        Self { batch_first: false, enforce_sorted: true }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub enum PaddingSide {
    Left,
    #[default]
    Right,
}

/// A variable-length batch packed by time step, in decreasing length order.
/// Batch sizes stay on CPU. Permutations follow the packed data's device.
#[derive(Debug)]
pub struct PackedSequence {
    data: Tensor,
    batch_sizes: Tensor,
    sorted_indices: Option<Tensor>,
    unsorted_indices: Option<Tensor>,
    batch_size: i64,
    rows: i64,
}

impl PackedSequence {
    pub fn data(&self) -> &Tensor {
        &self.data
    }

    /// Returns an independent copy of the CPU Int64 batch sizes.
    pub fn batch_sizes(&self) -> Result<Tensor> {
        self.batch_sizes.f_clone_with_memory_format(None)
    }

    /// Indexes the original batch to produce packed order.
    pub fn sorted_indices(&self) -> Result<Option<Tensor>> {
        copy_index(&self.sorted_indices)
    }

    /// Indexes packed order to restore the original batch.
    pub fn unsorted_indices(&self) -> Result<Option<Tensor>> {
        copy_index(&self.unsorted_indices)
    }

    pub fn batch_size(&self) -> i64 {
        self.batch_size
    }

    pub fn max_sequence_length(&self) -> i64 {
        self.batch_sizes.size()[0]
    }

    /// Replaces packed values, preserving the lengths and original batch order.
    /// Use this after a row-wise operation such as an embedding or projection.
    pub fn with_data(&self, data: Tensor) -> Result<Self> {
        self.check_data(&data)?;
        let move_index = |index: &Option<Tensor>| {
            index.as_ref().map(|index| index.f_to_device(data.device())).transpose()
        };
        Ok(Self {
            sorted_indices: move_index(&self.sorted_indices)?,
            unsorted_indices: move_index(&self.unsorted_indices)?,
            data,
            batch_sizes: self.batch_sizes.shallow_clone(),
            batch_size: self.batch_size,
            rows: self.rows,
        })
    }

    pub fn to_device(&self, device: Device) -> Result<Self> {
        self.with_data(self.data.f_to_device(device)?)
    }

    pub(crate) fn kernel_input(&self) -> Result<(&Tensor, &Tensor)> {
        self.check_data(&self.data)?;
        Ok((&self.data, &self.batch_sizes))
    }

    pub(crate) fn sort_batch(&self, value: &Tensor, dim: i64) -> Result<Tensor> {
        reorder(value, dim, self.sorted_indices.as_ref())
    }

    pub(crate) fn restore_batch(&self, value: &Tensor, dim: i64) -> Result<Tensor> {
        reorder(value, dim, self.unsorted_indices.as_ref())
    }

    fn check_data(&self, data: &Tensor) -> Result<()> {
        if !data.defined() || data.dim() == 0 || data.size()[0] != self.rows {
            return Err(shape_error("packed data must preserve the number of rows"));
        }
        Ok(())
    }
}

fn copy_index(index: &Option<Tensor>) -> Result<Option<Tensor>> {
    index.as_ref().map(|index| index.f_clone_with_memory_format(None)).transpose()
}

fn reorder(value: &Tensor, dim: i64, index: Option<&Tensor>) -> Result<Tensor> {
    match index {
        Some(index) => value.f_index_select(dim, &index.f_to_device(value.device())?),
        None => Ok(value.shallow_clone()),
    }
}

/// Returns the inverse of a one-dimensional Int64 permutation on its device.
pub fn invert_permutation(permutation: &Tensor) -> Result<Tensor> {
    if !permutation.defined() || permutation.dim() != 1 || permutation.kind() != Kind::Int64 {
        return Err(shape_error("expected a one-dimensional Int64 permutation"));
    }
    let (sorted, inverse) = permutation.f_sort(0, false)?;
    let expected = Tensor::f_arange(sorted.size()[0], (Kind::Int64, permutation.device()))?;
    if !sorted.f_equal(&expected)? {
        return Err(shape_error("permutation must contain each index exactly once"));
    }
    Ok(inverse)
}

/// Packs a right-padded batch. Lengths may be shorter than its padded time axis.
/// With sorting enabled by `enforce_sorted = false`, equal lengths preserve
/// their original relative order.
pub fn pack_padded_sequence(
    input: &Tensor,
    lengths: &[i64],
    options: PackOptions,
) -> Result<PackedSequence> {
    let (batch_axis, time_axis) = axes(options.batch_first);
    let shape = check_lengths(input, lengths, options.batch_first, 1)?;
    if lengths.is_empty() {
        return Err(shape_error("cannot pack an empty batch"));
    }
    let lengths = Tensor::f_from_slice(lengths)?;
    let (data, batch_sizes, sorted_indices, unsorted_indices) = if options.enforce_sorted {
        let (data, batch_sizes) =
            input.f_internal_pack_padded_sequence(&lengths, options.batch_first)?;
        (data, batch_sizes, None, None)
    } else {
        let (lengths, indices) = lengths.f_sort_stable(true, 0, true)?;
        let inverse = invert_permutation(&indices)?.f_to_device(input.device())?;
        let indices = indices.f_to_device(input.device())?;
        let input = input.f_index_select(batch_axis, &indices)?;
        let (data, batch_sizes) =
            input.f_internal_pack_padded_sequence(&lengths, options.batch_first)?;
        (data, batch_sizes, Some(indices), Some(inverse))
    };
    debug_assert!(batch_sizes.size()[0] <= shape[time_axis as usize]);
    Ok(PackedSequence {
        rows: data.size()[0],
        data,
        batch_sizes,
        sorted_indices,
        unsorted_indices,
        batch_size: shape[batch_axis as usize],
    })
}

/// Tensor-length overload. Lengths must be a one-dimensional CPU Int64 tensor.
pub fn pack_padded_sequence_tensor(
    input: &Tensor,
    lengths: &Tensor,
    options: PackOptions,
) -> Result<PackedSequence> {
    if !lengths.defined()
        || lengths.dim() != 1
        || lengths.kind() != Kind::Int64
        || lengths.device() != Device::Cpu
    {
        return Err(shape_error("lengths must be a one-dimensional CPU Int64 tensor"));
    }
    pack_padded_sequence(input, &Vec::<i64>::try_from(lengths)?, options)
}

/// Unpacks into the original order and returns CPU Int64 sequence lengths.
pub fn pad_packed_sequence(
    packed: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<i64>,
) -> Result<(Tensor, Tensor)> {
    let (data, batch_sizes) = packed.kernel_input()?;
    let max_length = packed.max_sequence_length();
    let length = total_length.unwrap_or(max_length);
    if length < max_length {
        return Err(shape_error("total_length is shorter than the longest packed sequence"));
    }
    let (output, lengths) = Tensor::f_internal_pad_packed_sequence(
        data,
        batch_sizes,
        batch_first,
        padding_value,
        length,
    )?;
    Ok((packed.restore_batch(&output, axes(batch_first).0)?, packed.restore_batch(&lengths, 0)?))
}

pub fn pad_sequence<T: Borrow<Tensor>>(
    sequences: &[T],
    batch_first: bool,
    padding_value: f64,
    side: PaddingSide,
) -> Result<Tensor> {
    let first =
        sequences.first().ok_or_else(|| shape_error("provide at least one sequence"))?.borrow();
    if !first.defined() || first.dim() == 0 {
        return Err(shape_error("sequences must have a time dimension"));
    }
    let shape = first.size();
    for sequence in sequences {
        let sequence = sequence.borrow();
        if !sequence.defined()
            || sequence.dim() == 0
            || sequence.size()[1..] != shape[1..]
            || sequence.kind() != first.kind()
            || sequence.device() != first.device()
        {
            return Err(shape_error("sequences must share their trailing shape, dtype and device"));
        }
    }
    let side = match side {
        PaddingSide::Left => "left",
        PaddingSide::Right => "right",
    };
    Tensor::f_pad_sequence(sequences, batch_first, padding_value, side)
}

pub fn unpad_sequence(
    padded: &Tensor,
    lengths: &[i64],
    batch_first: bool,
    side: PaddingSide,
) -> Result<Vec<Tensor>> {
    let shape = check_lengths(padded, lengths, batch_first, 0)?;
    let (batch_axis, time_axis) = axes(batch_first);
    let time = shape[time_axis as usize];
    padded
        .f_unbind(batch_axis)?
        .into_iter()
        .zip(lengths)
        .map(|(row, &length)| {
            let start = if matches!(side, PaddingSide::Left) { time - length } else { 0 };
            row.f_narrow(0, start, length)
        })
        .collect()
}

pub fn pack_sequence<T: Borrow<Tensor>>(
    sequences: &[T],
    enforce_sorted: bool,
) -> Result<PackedSequence> {
    let padded = pad_sequence(sequences, true, 0., PaddingSide::Right)?;
    let lengths = sequences.iter().map(|sequence| sequence.borrow().size()[0]).collect::<Vec<_>>();
    pack_padded_sequence(&padded, &lengths, PackOptions { batch_first: true, enforce_sorted })
}

pub fn unpack_sequence(packed: &PackedSequence) -> Result<Vec<Tensor>> {
    let (padded, lengths) = pad_packed_sequence(packed, true, 0., None)?;
    unpad_sequence(&padded, &Vec::<i64>::try_from(&lengths)?, true, PaddingSide::Right)
}

fn check_lengths(
    input: &Tensor,
    lengths: &[i64],
    batch_first: bool,
    minimum: i64,
) -> Result<Vec<i64>> {
    if !input.defined() || input.dim() < 2 {
        return Err(shape_error("padded input must have batch and time dimensions"));
    }
    let (batch_axis, time_axis) = axes(batch_first);
    let shape = input.size();
    if lengths.len() != shape[batch_axis as usize] as usize
        || lengths.iter().any(|&length| !(minimum..=shape[time_axis as usize]).contains(&length))
    {
        return Err(shape_error(
            "provide one valid length per batch entry within the padded time dimension",
        ));
    }
    Ok(shape)
}

fn axes(batch_first: bool) -> (i64, i64) {
    if batch_first {
        (0, 1)
    } else {
        (1, 0)
    }
}

fn shape_error(message: &str) -> RthError {
    RthError::Shape(message.into())
}
