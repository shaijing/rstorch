"""Prepare torchvision model assets for native rstorch inference."""

import argparse
import json
import math
import re
from pathlib import Path


# Historical filenames use identifier suffixes that are not SHA-256 prefixes.
# These full digests were computed from the official PyTorch artifacts.
LEGACY_CHECKSUMS = {
    "mobilenet_v2_qnnpack_37f702c5.pth": "a9225f174880dcd1a662adaa01ea71b06b6a78822d3a4a5a4bd2d4ee5709a8da",
    "resnet18_fbgemm_16fa66dd.pth": "cb49c85dd85abbad8382db8eeee48cdd298d8b9f9237f3853fe4af66207f2f41",
    "resnet50_fbgemm_bf931d71.pth": "65db0956194f44865dc7eb696cc024754eaf5ab48b94415757219c8f35004933",
    "resnext101_32x8_fbgemm_09835ccf.pth": "5c736dec5658ce70633becde723b16438c8fb8723f915630a144189bf2286124",
}


def catalog(output):
    """Snapshot weight metadata from the locally installed torchvision."""
    import torchvision
    from torchvision import models

    category_sets = []
    weights = []
    for name in models.list_models():
        enum = models.get_model_weights(name)
        for weight in enum:
            meta = weight.meta
            categories = meta.get("categories")
            index = None
            if categories is not None:
                if categories not in category_sets:
                    category_sets.append(categories)
                index = category_sets.index(categories)
            preset = weight.transforms()
            params = {}
            for field in ("crop_size", "resize_size", "mean", "std", "interpolation", "antialias"):
                value = getattr(preset, field, None)
                if value is not None:
                    params[field] = value.value if field == "interpolation" else value
            checksum = LEGACY_CHECKSUMS.get(weight.url.rsplit("/", 1)[-1])
            if checksum is None:
                match = re.search(r"-([a-f0-9]{8,64})\.pth$", weight.url)
                if match is None:
                    raise ValueError(f"Missing SHA-256 prefix for {weight.url}")
                checksum = match[1]
            weights.append({
                "model": name,
                "version": weight.name,
                "enum_name": type(weight).__name__,
                "default": weight is enum.DEFAULT,
                "url": weight.url,
                "sha256_prefix": checksum,
                "category_set": index,
                "parameter_count": meta.get("num_params"),
                "min_size": meta.get("min_size"),
                "backend": meta.get("backend"),
                "recipe": meta.get("recipe"),
                "metrics": {
                    dataset: {metric: value for metric, value in values.items() if math.isfinite(value)}
                    for dataset, values in meta.get("_metrics", {}).items()
                },
                "preset": {"kind": type(preset).__name__, **params},
            })
    output.write_text(
        json.dumps({
            "torchvision_version": torchvision.__version__.split("+")[0],
            "weights": weights,
            "categories": category_sets,
        }, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )


def convert_state_dict(path, output):
    """Convert a tensor checkpoint to a plain dict understood by LibTorch."""
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
        state = state["state_dict"]
    if not isinstance(state, dict) or not all(
        isinstance(key, str) and isinstance(value, torch.Tensor) for key, value in state.items()
    ):
        raise ValueError("expected a named tensor state dict; use quantized for packed modules")
    torch.save(dict(state), output)


def export(args):
    import torch
    from torchvision import models

    torch.set_num_threads(args.threads)
    if args.hub_dir is not None:
        torch.hub.set_dir(args.hub_dir)
    torch.manual_seed(0)
    weights = None if args.random_weights else models.get_model_weights(args.model)[args.weights]
    if args.command == "quantized":
        if args.model not in models.list_models(module=models.quantization):
            raise ValueError(f"{args.model!r} is not a quantized torchvision model")
        backend = weights.meta.get("backend") if weights is not None else None
        if backend and backend not in torch.backends.quantized.supported_engines:
            raise RuntimeError(f"PyTorch build does not support the weight backend {backend}")
        model = models.get_model(args.model, weights=weights, quantize=True).eval()
        strict = True
    else:
        from torchvision.models.feature_extraction import create_feature_extractor

        model = models.get_model(args.model, weights=weights).eval()
        return_nodes = {}
        for entry in args.node:
            node, _, alias = entry.partition("=")
            if not node or node in return_nodes:
                raise ValueError(f"Invalid or repeated feature node {node!r}")
            return_nodes[node] = alias or node
        if len(set(return_nodes.values())) != len(return_nodes):
            raise ValueError("feature aliases must be distinct")
        model = create_feature_extractor(model, return_nodes=return_nodes).eval()
        strict = False
    preset = weights.transforms() if weights is not None else None
    crop = getattr(preset, "crop_size", None)
    short = (299 if "inception" in args.model else 224) if crop is None else crop[-1]
    h, w = args.size or (short, short)
    example = torch.zeros((1, 3, h, w), dtype=torch.float32)
    with torch.inference_mode():
        traced = torch.jit.trace(model, example, strict=strict)
        traced.save(str(args.output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    metadata = commands.add_parser("catalog", help="snapshot locally installed weight metadata")
    metadata.add_argument("output", type=Path)
    state = commands.add_parser("state-dict", help="convert a tensor-only PyTorch checkpoint")
    state.add_argument("checkpoint", type=Path)
    state.add_argument("output", type=Path)
    for command in ("quantized", "features"):
        model = commands.add_parser(command)
        model.add_argument("model")
        model.add_argument("output", type=Path)
        model.add_argument("--weights", default="DEFAULT")
        model.add_argument("--random-weights", action="store_true")
        model.add_argument("--size", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"))
        model.add_argument("--threads", type=int, default=2)
        model.add_argument("--hub-dir", type=Path)
        if command == "features":
            model.add_argument("--node", action="append", required=True, help="node or node=output")
    args = parser.parse_args()
    if args.command == "catalog":
        catalog(args.output)
    elif args.command == "state-dict":
        convert_state_dict(args.checkpoint, args.output)
    else:
        export(args)


if __name__ == "__main__":
    main()
