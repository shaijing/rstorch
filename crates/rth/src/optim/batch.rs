use super::optimizer::error;
use super::{OptimizerExecution, OptimizerParameter};
use crate::{Device, Kind, MemoryFormat, Result, Tensor};
use std::collections::HashMap;

pub(super) fn update_batches<S>(
    params: &mut [OptimizerParameter<'_, S>],
    execution: OptimizerExecution,
    mut eager: impl FnMut(&mut OptimizerParameter<'_, S>) -> Result<()>,
    mut batched: impl FnMut(OptimizerExecution, &mut [&mut OptimizerParameter<'_, S>]) -> Result<()>,
) -> Result<()> {
    let mode = if execution == OptimizerExecution::Fused {
        execution
    } else {
        OptimizerExecution::Foreach
    };
    let mut indices = HashMap::new();
    let mut batches: Vec<Vec<_>> = Vec::new();
    let mut singles = Vec::new();
    for entry in params {
        let device = entry.parameter.device();
        let sparse = entry.gradient.is_sparse();
        if execution == OptimizerExecution::Eager
            || (execution == OptimizerExecution::Auto && !device.is_cuda())
            || (mode == OptimizerExecution::Foreach && sparse)
        {
            singles.push(entry);
            continue;
        }
        let kind = entry.parameter.f_kind()?;
        let empty = entry.parameter.numel() == 0;
        if mode == OptimizerExecution::Fused
            && (sparse
                || !matches!(device, Device::Cpu | Device::Cuda(_))
                || !matches!(kind, Kind::Half | Kind::BFloat16 | Kind::Float | Kind::Double)
                || (!empty
                    && (!entry
                        .parameter
                        .f_is_contiguous_with_memory_format(MemoryFormat::Contiguous)?
                        || !entry
                            .gradient
                            .f_is_contiguous_with_memory_format(MemoryFormat::Contiguous)?)))
        {
            return Err(error("fused optimizer requires contiguous real floating-point parameters and gradients on CPU or CUDA"));
        }
        if mode == OptimizerExecution::Fused && empty {
            singles.push(entry);
            continue;
        }
        let index = *indices.entry((device, kind)).or_insert_with(|| {
            batches.push(Vec::new());
            batches.len() - 1
        });
        batches[index].push(entry);
    }
    for entry in singles {
        eager(entry)?;
    }
    for batch in &mut batches {
        batched(mode, batch)?;
    }
    Ok(())
}

pub(super) fn tensors<S>(batch: &[&mut OptimizerParameter<'_, S>]) -> (Vec<Tensor>, Vec<Tensor>) {
    batch
        .iter()
        .map(|entry| (entry.parameter.shallow_clone(), entry.gradient.shallow_clone()))
        .unzip()
}
