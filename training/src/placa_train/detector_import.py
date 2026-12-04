"""Rebuild a trainable PyTorch PlateDetector from a shipped ``detector.onnx`` (when the original .pt checkpoint is not at hand).

The exporter folds every BatchNorm into the convolution before it, so the ONNX holds plain ``Conv`` nodes with weight and bias.
Here the k-th ONNX convolution is matched to the k-th convolution the PyTorch model *executes* (not the k-th declared: the
lateral convolutions are declared in a different order than they run), each weight is copied, and the bias goes where the
BatchNorm used to add its shift: the BatchNorm becomes an identity (mean 0, variance 1 - eps, scale 1) with ``beta = bias``.

The result is checked against ONNX Runtime on random inputs before it is returned: if the mapping were wrong the outputs
would not agree, so a wrong rebuild cannot go unnoticed.

    python -m placa_train.detector_import models/detector.onnx data/detector/base.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from torch import nn

from .detector_model import INPUT_HEIGHT, INPUT_WIDTH, PlateDetector, PlateDetectorInference

TOLERANCE_SCORES = 1e-4
TOLERANCE_BOX_PX = 1e-2


def _execution_order(model: PlateDetector) -> list[tuple[str, nn.Conv2d]]:
    order: list[tuple[str, nn.Conv2d]] = []
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: order.append((name, mod)))
             for name, m in model.named_modules() if isinstance(m, nn.Conv2d)]
    with torch.no_grad():
        model.eval()(torch.zeros(1, 1, INPUT_HEIGHT, INPUT_WIDTH))
    for h in hooks:
        h.remove()
    return order


def _bn_after(model: PlateDetector, conv_name: str) -> nn.BatchNorm2d | None:
    """The BatchNorm that follows ``conv_name`` in its Sequential, if any (convolutions in ``_conv`` blocks have one)."""
    parent_name, _, index = conv_name.rpartition(".")
    parent = dict(model.named_modules())[parent_name]
    if isinstance(parent, nn.Sequential) and index.isdigit() and int(index) + 1 < len(parent) and isinstance(parent[int(index) + 1], nn.BatchNorm2d):
        return parent[int(index) + 1]
    return None


def from_onnx(path: Path, width: int = 16) -> PlateDetector:
    graph = onnx.load(str(path)).graph
    weights = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and node.attribute:  # some exporters keep small tensors as Constant nodes
            weights.setdefault(node.output[0], numpy_helper.to_array(node.attribute[0].t))
        elif node.op_type == "Identity" and node.input[0] in weights:  # identical tensors are stored once and aliased
            weights[node.output[0]] = weights[node.input[0]]
    convs = [n for n in graph.node if n.op_type == "Conv"]
    model = PlateDetector(width=width)
    order = _execution_order(model)
    if len(convs) != len(order):
        raise ValueError(f"{path} has {len(convs)} convolutions, a width-{width} PlateDetector runs {len(order)}")

    for node, (name, conv) in zip(convs, order, strict=True):
        w, b = weights[node.input[1]], weights[node.input[2]]
        if tuple(w.shape) != tuple(conv.weight.shape):
            raise ValueError(f"shape mismatch at {name}: onnx {tuple(w.shape)} vs torch {tuple(conv.weight.shape)}")
        with torch.no_grad():
            conv.weight.copy_(torch.from_numpy(np.array(w)))
            bn = _bn_after(model, name)
            if bn is not None:
                bn.running_mean.zero_()
                bn.running_var.fill_(1.0 - bn.eps)  # sqrt(var + eps) == 1
                bn.weight.fill_(1.0)
                bn.bias.copy_(torch.from_numpy(np.array(b)))
            else:
                conv.bias.copy_(torch.from_numpy(np.array(b)))
    check_against_onnx(model, path)
    return model


def check_against_onnx(model: PlateDetector, path: Path, trials: int = 3) -> None:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    wrapper = PlateDetectorInference(model).eval()
    rng = np.random.default_rng(0)
    for _ in range(trials):
        x = rng.random((1, 1, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.float32)
        scores, boxes = session.run(["scores", "boxes"], {"image": x})
        with torch.no_grad():
            s, b = wrapper(torch.from_numpy(x))
        meaningful = np.maximum(s.numpy(), scores) >= 0.1
        score_diff = float(np.abs(s.numpy() - scores)[meaningful].max(initial=0.0))
        box_diff = float(np.abs(b.numpy() - boxes).max())
        if score_diff > TOLERANCE_SCORES or box_diff > TOLERANCE_BOX_PX:
            raise RuntimeError(f"rebuilt model disagrees with the ONNX: scores {score_diff:g}, boxes {box_diff:g} px")


def main() -> None:
    p = argparse.ArgumentParser(description="Rebuild a PyTorch PlateDetector checkpoint from a detector ONNX.")
    p.add_argument("onnx", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, default=16)
    args = p.parse_args()
    model = from_onnx(args.onnx, args.width)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "width": args.width}, args.out)
    print(f"{args.out}: rebuilt and verified against {args.onnx.name}")


if __name__ == "__main__":
    main()
