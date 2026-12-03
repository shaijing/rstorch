"""Emit ONNX graphs for the rth-vision export API."""

import json
import sys
from pathlib import Path

import onnx
from onnx import TensorProto as T
from onnx.helper import make_graph, make_model, make_node, make_opsetid, make_tensor, make_tensor_value_info

OPSET = 16


def operator_graph(config):
    operator = config["operator"]
    nodes, constants = [], []

    def constant(name, dtype, values, shape=None):
        constants.append(make_tensor(name, dtype, [len(values)] if shape is None else shape, values))
        return name

    def node(op, inputs, output, **attrs):
        nodes.append(make_node(op, inputs, [output], **attrs))
        return output

    def info(name, shape, dtype=T.FLOAT):
        return make_tensor_value_info(name, dtype, shape)

    if operator == "nms":
        inputs = [info("boxes", ["boxes", 4]), info("scores", ["boxes"])]
        outputs = [info("indices", ["kept"], T.INT64)]
        # ONNX expects YXYX and scores with batch and class dimensions.
        boxes = node("Gather", ["boxes", constant("yxyx", T.INT64, [1, 0, 3, 2])], "corners", axis=1)
        boxes = node("Unsqueeze", [boxes, constant("axis0", T.INT64, [0])], "batched_boxes")
        scores = node("Unsqueeze", ["scores", constant("axes01", T.INT64, [0, 1])], "batched_scores")
        shape = node("Shape", ["boxes"], "box_shape")
        count = node("Gather", [shape, constant("zero", T.INT64, [0], [])], "max_output")
        threshold = constant("iou_threshold", T.FLOAT, [config["iou_threshold"]], [])
        score_floor = constant("score_floor", T.FLOAT, [float("-inf")], [])
        selected = node("NonMaxSuppression", [boxes, scores, count, threshold, score_floor], "selected")
        node("Gather", [selected, constant("box_column", T.INT64, [2], [])], "indices", axis=1)
    else:
        height, width = config["output_size"]
        inputs = [info("features", ["batch", "channels", "height", "width"]), info("rois", ["rois", 5])]
        outputs = [info("pooled", ["rois", "channels", height, width])]
        scale = config["spatial_scale"]
        if operator == "roi_align":
            boxes = node("Gather", ["rois", constant("corners", T.INT64, [1, 2, 3, 4])], "boxes", axis=1)
            ids = node("Gather", ["rois", constant("batch_column", T.INT64, [0], [])], "float_ids", axis=1)
            ids = node("Cast", [ids], "batch_ids", to=T.INT64)
            node("RoiAlign", ["features", boxes, ids], "pooled", mode="avg",
                 output_height=height, output_width=width, spatial_scale=scale,
                 sampling_ratio=max(0, config["sampling_ratio"]),
                 coordinate_transformation_mode="half_pixel" if config["aligned"] else "output_half_pixel")
        elif operator == "roi_pool":
            node("MaxRoiPool", ["features", "rois"], "pooled", pooled_shape=[height, width], spatial_scale=scale)
        else:
            raise ValueError(f"unknown operator {operator!r}")
    graph = make_graph(nodes, f"rth_vision_{operator}", inputs, outputs, constants)
    # IR 8 accompanies opset 16 and remains readable by older runtimes.
    return make_model(graph, producer_name="rth-vision", ir_version=8, opset_imports=[make_opsetid("", OPSET)])


def export_traced(work, config, output):
    import torch

    inputs, outputs = config
    tensors = inputs + outputs
    names = [item["name"] for item in tensors]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError("ONNX input and output names must be nonempty and unique")
    axes = {}
    for item in tensors:
        dimensions = dict(item["dynamic_axes"])
        if len(dimensions) != len(item["dynamic_axes"]) or any(not symbol for symbol in dimensions.values()):
            raise ValueError(f"invalid dynamic axes for {item['name']!r}")
        if dimensions:
            axes[item["name"]] = dimensions

    module = torch.jit.load(str(work / "module.pt"), map_location="cpu").eval()
    saved = torch.jit.load(str(work / "inputs.pt"), map_location="cpu").state_dict()
    examples = tuple(saved[str(i)] for i in range(len(inputs)))
    for item, example in zip(inputs, examples):
        if any(axis >= example.ndim for axis, _ in item["dynamic_axes"]):
            raise ValueError(f"dynamic axis outside rank of {item['name']!r}")
    torch.onnx.export(module, examples, str(output), dynamo=False, opset_version=OPSET,
                      input_names=names[:len(inputs)], output_names=names[len(inputs):],
                      dynamic_axes=axes)
    if any(path.name not in {"model.onnx", "module.pt", "inputs.pt"} for path in work.iterdir()):
        raise ValueError("ONNX export produced sidecar files; only self-contained models are supported")
    graph = onnx.load(output, load_external_data=False).graph
    actual = {value.name: value for value in [*graph.input, *graph.output]}
    for name, dimensions in axes.items():
        if name not in actual:
            raise ValueError(f"dynamic tensor {name!r} is absent from the exported graph")
        shape = actual[name].type.tensor_type.shape.dim
        for index, symbol in dimensions.items():
            if index >= len(shape) or shape[index].dim_param != symbol:
                raise ValueError(f"axis {index} of {name!r} did not retain dynamic dimension {symbol!r}")


def main():
    mode, config, work = sys.argv[1:]
    config, work = json.loads(config), Path(work)
    output = work / "model.onnx"
    if mode == "operator":
        onnx.save(operator_graph(config), output)
    elif mode == "traced":
        export_traced(work, config, output)
    else:
        raise ValueError(f"unknown export mode {mode!r}")
    onnx.checker.check_model(str(output))


if __name__ == "__main__":
    main()
