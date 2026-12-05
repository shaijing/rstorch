use std::fs;
use std::path::{Path, PathBuf};

use rth::{Result, Tensor};

use super::{ImageTargets, checked_path, invalid};
use crate::datasets::mat;

/// Opens an extracted Semantic Boundaries Dataset segmentation split. Targets
/// are HW byte tensors with the original class IDs.
pub fn sbd_segmentation(
    root: impl AsRef<Path>,
    split: &str,
) -> Result<ImageTargets<PathBuf, Tensor>> {
    Ok(ImageTargets::new(sbd_paths(root.as_ref(), split)?, |path| {
        read_ground_truth(path, "Segmentation")
    }))
}

/// Opens an extracted Semantic Boundaries Dataset boundary split. Targets are
/// byte tensors with one HW edge map per class.
pub fn sbd_boundaries(
    root: impl AsRef<Path>,
    split: &str,
) -> Result<ImageTargets<PathBuf, Tensor>> {
    Ok(ImageTargets::new(sbd_paths(root.as_ref(), split)?, |path| {
        read_ground_truth(path, "Boundaries")
    }))
}

fn sbd_paths(root: &Path, split: &str) -> Result<Vec<(PathBuf, PathBuf)>> {
    if !matches!(split, "train" | "val" | "train_noval") {
        return Err(invalid(format!("unknown SBD split {split}")));
    }
    let root = if root.join("img").is_dir() {
        root.to_path_buf()
    } else {
        root.join("benchmark_RELEASE/dataset")
    };
    let ids = fs::read_to_string(root.join(format!("{split}.txt")))?;
    ids.lines()
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(|id| {
            Ok((
                checked_path(&root.join("img"), format!("{id}.jpg"))?,
                checked_path(&root.join("cls"), format!("{id}.mat"))?,
            ))
        })
        .collect()
}

fn read_ground_truth(path: &Path, field: &str) -> Result<Tensor> {
    let variables = mat::read(path)?;
    let [record] = mat::field(&variables, "GTcls")?.structs()? else {
        return Err(invalid("SBD GTcls must be a scalar MATLAB struct"));
    };
    let values = mat::field(record, field)?;
    if field == "Segmentation" {
        let (height, width, _) = matrix_size(&values.dims)?;
        return Tensor::f_from_slice(values.bytes()?)?
            .f_reshape([width as i64, height as i64])?
            .f_transpose(0, 1)?
            .f_contiguous();
    }
    let cells = values.cells()?;
    if cells.len() != 20 {
        return Err(invalid("expected 20 SBD boundary classes"));
    }
    let mut planes = Vec::with_capacity(cells.len());
    for cell in cells {
        let (height, width, count) = matrix_size(&cell.dims)?;
        let (rows, columns, values) = cell.sparse()?;
        let mut mask = vec![0u8; count];
        for (column, interval) in columns.windows(2).enumerate() {
            for index in interval[0]..interval[1] {
                mask[rows[index] * width + column] = u8::from(values[index] != 0.0);
            }
        }
        planes.push(Tensor::f_from_slice(&mask)?.f_reshape([height as i64, width as i64])?);
    }
    Tensor::f_stack(&planes, 0)
}

fn matrix_size(dims: &[usize]) -> Result<(usize, usize, usize)> {
    let &[height, width] = dims else { return Err(invalid("SBD plane must be two-dimensional")) };
    let count = height
        .checked_mul(width)
        .filter(|&count| count <= 64 * 1024 * 1024)
        .ok_or_else(|| invalid("SBD plane exceeds the supported size"))?;
    Ok((height, width, count))
}
