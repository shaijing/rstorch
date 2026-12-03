//! Export vision operators and tensor-only TorchScript graphs to ONNX opset 16.
//!
//! Export uses a Python interpreter with `onnx` installed. Exporting a
//! TorchScript graph also requires a matching PyTorch installation. ONNX
//! models can subsequently run without Python or LibTorch in an ONNX runtime.
//!
//! ```no_run
//! use rth_vision::ops::onnx::{OnnxExporter, Operator};
//!
//! # fn main() -> rth::Result<()> {
//! OnnxExporter::new("python3").export_operator(
//!     Operator::Nms { iou_threshold: 0.5 },
//!     "nms.onnx",
//! )?;
//! # Ok(())
//! # }
//! ```

use std::path::Path;
use std::process::Command;

use rth::{CModule, Result, RthError, Tensor};
use serde::Serialize;

use super::invalid;

/// Explicit ONNX mappings for operators whose Rust implementations read tensor
/// values on the host.
///
/// Inputs are Float32. NMS takes XYXY `boxes[N, 4]` and finite `scores[N]`,
/// returning Int64 indices in descending score order. Equal-score ordering
/// can depend on the runtime. RoI operators take `features[B, C, H, W]` and
/// packed `rois[K, 5]` in batch-index, XYXY order. All counts and feature
/// dimensions are dynamic. RoI batch indices must be integral and in range.
#[derive(Debug, Clone, Copy, Serialize)]
#[serde(tag = "operator", rename_all = "snake_case")]
pub enum Operator {
    Nms { iou_threshold: f32 },
    RoiAlign { output_size: [i64; 2], spatial_scale: f32, sampling_ratio: i64, aligned: bool },
    RoiPool { output_size: [i64; 2], spatial_scale: f32 },
}

/// A tensor name and the axes that should remain symbolic in the exported graph.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct TensorAxes<'a> {
    pub name: &'a str,
    /// Pairs of axis index and ONNX dimension name.
    pub dynamic_axes: &'a [(usize, &'a str)],
}

/// Uses the selected Python environment to write checked ONNX models.
pub struct OnnxExporter<'a> {
    python: &'a Path,
}

impl<'a> OnnxExporter<'a> {
    pub fn new(python: &'a (impl AsRef<Path> + ?Sized)) -> Self {
        Self { python: python.as_ref() }
    }

    /// Exports a dynamic, standalone graph without tracing sample inputs.
    pub fn export_operator(&self, operator: Operator, output: impl AsRef<Path>) -> Result<()> {
        match operator {
            Operator::Nms { iou_threshold } => {
                if !(0.0..=1.0).contains(&iou_threshold) {
                    return Err(invalid("NMS IoU threshold must be in [0, 1]"));
                }
            }
            Operator::RoiAlign { output_size, spatial_scale, .. }
            | Operator::RoiPool { output_size, spatial_scale } => {
                if output_size.iter().any(|&size| size <= 0)
                    || !spatial_scale.is_finite()
                    || spatial_scale <= 0.0
                {
                    return Err(invalid(
                        "RoI output dimensions and spatial scale must be positive",
                    ));
                }
            }
        }
        self.export(output.as_ref(), "operator", &operator, |_| Ok(()))
    }

    /// Exports a TorchScript module's tensor graph with explicitly named dynamic axes.
    ///
    /// Supply one example tensor per input and one specification per output.
    /// Marking axes dynamic does not undo shape-dependent Rust control flow or
    /// host tensor reads already captured by tracing. Use [Self::export_operator]
    /// for the explicit NMS and RoI mappings.
    pub fn export_traced(
        &self,
        module: &CModule,
        inputs: &[(&Tensor, TensorAxes<'_>)],
        outputs: &[TensorAxes<'_>],
        output: impl AsRef<Path>,
    ) -> Result<()> {
        let input_axes: Vec<_> = inputs.iter().map(|(_, axes)| *axes).collect();
        if outputs.is_empty() {
            return Err(invalid("ONNX export needs at least one output"));
        }
        self.export(output.as_ref(), "traced", &(input_axes, outputs), |work| {
            module.save(work.join("module.pt"))?;
            let samples: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(index, (tensor, _))| (index.to_string(), *tensor))
                .collect();
            Tensor::save_multi(&samples, work.join("inputs.pt"))
        })
    }

    fn export(
        &self,
        output: &Path,
        mode: &str,
        config: &impl Serialize,
        prepare: impl FnOnce(&Path) -> Result<()>,
    ) -> Result<()> {
        crate::error::with_path("export ONNX model to", output, || {
            let parent = output
                .parent()
                .filter(|path| !path.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."));
            let work = tempfile::tempdir_in(parent)?;
            prepare(work.path())?;
            let config = serde_json::to_string(config)
                .map_err(|err| crate::error::external_error("encode ONNX export options", err))?;
            let report = Command::new(self.python)
                .args(["-I", "-c", include_str!("onnx/export.py"), mode, &config])
                .arg(work.path())
                .output()
                .map_err(|err| {
                    crate::error::external_error(
                        format!("start ONNX exporter with {}", self.python.display()),
                        err,
                    )
                })?;
            if !report.status.success() {
                return Err(RthError::FileFormat(format!(
                    "ONNX exporter exited with {}: {}",
                    report.status,
                    String::from_utf8_lossy(&report.stderr).trim()
                )));
            }
            std::fs::rename(work.path().join("model.onnx"), output)?;
            Ok(())
        })
    }
}
