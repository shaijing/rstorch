use std::path::Path;
use std::process::Command;

use rth::{CModule, Device, Kind, Reduction, Tensor};
use rth_vision::ops::onnx::{OnnxExporter, Operator, TensorAxes};
use rth_vision::ops::{box_iou, nms, roi_align, roi_pool, sigmoid_focal_loss};
use serde_json::{Value, json};

#[test]
fn invalid_onnx_options_fail_before_starting_python() -> rth::Result<()> {
    let scratch = tempfile::tempdir()?;
    let output = scratch.path().join("invalid.onnx");
    let exporter = OnnxExporter::new("nonexistent-python");
    assert!(
        exporter
            .export_operator(Operator::Nms { iou_threshold: f32::NAN }, &output)
            .unwrap_err()
            .to_string()
            .contains("IoU threshold")
    );
    assert!(!output.exists());
    std::fs::write(&output, b"previous model")?;
    let error =
        exporter.export_operator(Operator::Nms { iou_threshold: 0.5 }, &output).unwrap_err();
    assert!(error.to_string().contains("start ONNX exporter"));
    assert_eq!(std::fs::read(&output)?, b"previous model");
    Ok(())
}

#[test]
#[ignore = "requires Python with PyTorch, onnx and onnxruntime"]
fn runtime_matches_native_ops_at_dynamic_shapes() -> anyhow::Result<()> {
    let python = std::env::var_os("RTH_ONNX_PYTHON").unwrap_or_else(|| "python3".into());
    let exporter = OnnxExporter::new(Path::new(&python));
    let scratch = tempfile::tempdir()?;
    let root = scratch.path();
    let mut models = Vec::new();

    let nms_path = root.join("nms.onnx");
    exporter.export_operator(Operator::Nms { iou_threshold: 0.5 }, &nms_path)?;
    let boxes =
        Tensor::from_slice(&[0f32, 0., 4., 4., 0., 0., 4., 4., 5., 5., 8., 8., 9., 9., 12., 12.])
            .view([4, 4]);
    let scores = Tensor::from_slice(&[0.8f32, 0.9, 0.7, -2.0]);
    let nms_cases = [4, 2, 0]
        .into_iter()
        .map(|count| {
            let b = boxes.narrow(0, 0, count);
            let s = scores.narrow(0, 0, count);
            case(&[&b, &s], &nms(&b, &s, 0.5)?)
        })
        .collect::<rth::Result<Vec<_>>>()?;
    models.push(json!({"path": nms_path, "cases": nms_cases}));

    for (name, operator) in [
        (
            "align",
            Operator::RoiAlign {
                output_size: [2, 3],
                spatial_scale: 0.75,
                sampling_ratio: 2,
                aligned: true,
            },
        ),
        (
            "align_adaptive",
            Operator::RoiAlign {
                output_size: [2, 3],
                spatial_scale: 0.75,
                sampling_ratio: -1,
                aligned: false,
            },
        ),
        ("pool", Operator::RoiPool { output_size: [2, 3], spatial_scale: 0.75 }),
    ] {
        let path = root.join(format!("{name}.onnx"));
        exporter.export_operator(operator, &path)?;
        let mut cases = Vec::new();
        for (b, c, h, w, k) in [(1, 1, 4, 5, 1), (2, 3, 7, 6, 3), (2, 2, 5, 4, 0)] {
            let input = (Tensor::arange(b * c * h * w, (Kind::Float, Device::Cpu)) * 0.1 - 5.0)
                .view([b, c, h, w]);
            let rois = Tensor::from_slice(&[
                0f32, 0.5, 0.2, 4.0, 3.0, 1., 1.5, 0., 5.5, 4.5, 0., -2., -1., 2.0, 2.5,
            ])
            .view([3, 5])
            .narrow(0, 0, k);
            let output = match operator {
                Operator::RoiAlign { output_size, spatial_scale, sampling_ratio, aligned } => {
                    roi_align(
                        &input,
                        &rois,
                        output_size,
                        spatial_scale.into(),
                        sampling_ratio,
                        aligned,
                    )?
                }
                Operator::RoiPool { output_size, spatial_scale } => {
                    roi_pool(&input, &rois, output_size, spatial_scale.into())?
                }
                _ => unreachable!(),
            };
            cases.push(case(&[&input, &rois], &output)?);
        }
        models.push(json!({"path": path, "cases": cases}));
    }

    let box_axes = TensorAxes { name: "a", dynamic_axes: &[(0, "n")] };
    let other_axes = TensorAxes { name: "b", dynamic_axes: &[(0, "m")] };
    let path = root.join("iou.onnx");
    let a = boxes.narrow(0, 0, 2);
    let b = boxes.narrow(0, 1, 3);
    let module = CModule::create_by_tracing(
        "BoxIou",
        "forward",
        &[a.shallow_clone(), b.shallow_clone()],
        &mut |args| vec![box_iou(&args[0], &args[1]).unwrap()],
    )?;
    exporter.export_traced(
        &module,
        &[(&a, box_axes), (&b, other_axes)],
        &[TensorAxes { name: "iou", dynamic_axes: &[(0, "n"), (1, "m")] }],
        &path,
    )?;
    let a2 = boxes.narrow(0, 0, 3);
    let b2 = boxes.narrow(0, 1, 1);
    let empty = boxes.narrow(0, 0, 0);
    models.push(json!({"path": path, "cases": [
        case(&[&a, &b], &box_iou(&a, &b)?)?,
        case(&[&a2, &b2], &box_iou(&a2, &b2)?)?,
        case(&[&empty, &b], &box_iou(&empty, &b)?)?,
    ]}));

    let path = root.join("focal.onnx");
    let focal = |logits: &Tensor, labels: &Tensor| {
        sigmoid_focal_loss(logits, labels, 0.25, 2., Reduction::None)
    };
    let logits = Tensor::from_slice(&[-1f32, 0.2, 2.]);
    let labels = Tensor::from_slice(&[0f32, 1., 0.]);
    let module = CModule::create_by_tracing(
        "FocalLoss",
        "forward",
        &[logits.shallow_clone(), labels.shallow_clone()],
        &mut |args| vec![focal(&args[0], &args[1]).unwrap()],
    )?;
    exporter.export_traced(
        &module,
        &[
            (&logits, TensorAxes { name: "logits", dynamic_axes: &[(0, "items")] }),
            (&labels, TensorAxes { name: "labels", dynamic_axes: &[(0, "items")] }),
        ],
        &[TensorAxes { name: "loss", dynamic_axes: &[(0, "items")] }],
        &path,
    )?;
    let logits2 = Tensor::from_slice(&[-4f32, 3., 0., -0.2, 1.5]);
    let labels2 = Tensor::from_slice(&[1f32, 0., 1., 0., 1.]);
    models.push(json!({"path": path, "cases": [
        case(&[&logits, &labels], &focal(&logits, &labels)?)?,
        case(&[&logits2, &labels2], &focal(&logits2, &labels2)?)?,
    ]}));

    let manifest = root.join("cases.json");
    std::fs::write(&manifest, serde_json::to_vec(&models)?)?;
    let result = Command::new(&python)
        .args(["-I", "-c", r#"
import json, sys
import numpy as np
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1

def tensor(data):
    return np.asarray(data["values"], dtype=data["dtype"]).reshape(data["shape"])

for model in json.load(open(sys.argv[1])):
    runtime = ort.InferenceSession(model["path"], options, providers=["CPUExecutionProvider"])
    names = [value.name for value in runtime.get_inputs()]
    for case in model["cases"]:
        feeds = dict(zip(names, map(tensor, case["inputs"]), strict=True))
        (actual,) = runtime.run(None, feeds)
        expected = tensor(case["output"])
        assert actual.shape == expected.shape, (model["path"], actual.shape, expected.shape)
        assert actual.dtype == expected.dtype, (model["path"], actual.dtype, expected.dtype)
        if expected.dtype == np.int64:
            np.testing.assert_array_equal(actual, expected, err_msg=model["path"])
        else:
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6, err_msg=model["path"])
"#]).arg(manifest).output()?;
    anyhow::ensure!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    Ok(())
}

fn case(inputs: &[&Tensor], expected: &Tensor) -> rth::Result<Value> {
    fn tensor(value: &Tensor) -> rth::Result<Value> {
        let flat = value.f_reshape([-1])?;
        let (dtype, values) = if value.f_kind()? == Kind::Int64 {
            ("int64", json!(Vec::<i64>::try_from(flat)?))
        } else {
            ("float32", json!(Vec::<f32>::try_from(flat)?))
        };
        Ok(json!({"dtype": dtype, "shape": value.size(), "values": values}))
    }
    let inputs = inputs.iter().map(|value| tensor(value)).collect::<rth::Result<Vec<_>>>()?;
    Ok(json!({"inputs": inputs, "output": tensor(expected)?}))
}
