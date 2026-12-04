"""Export a detector checkpoint to ONNX and verify it against PyTorch.

Contract with Emplaca.Onnx:
  input  "image":  float32 [N, 1, 320, 512], grayscale scaled to [0, 1] (letterboxed: aspect kept, padded with 114/255)
  output "scores": float32 [N, 1, 80, 128], objectness after sigmoid; non-zero only at local maxima
  output "boxes":  float32 [N, 4, 80, 128], x1, y1, x2, y2 in input pixels for the plate centered at each cell
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from .detector_model import INPUT_HEIGHT, INPUT_WIDTH, OUT_HEIGHT, OUT_WIDTH, STRIDE, PlateDetector, PlateDetectorInference

LETTERBOX_PAD = 114


def export(checkpoint: Path, out: Path, opset: int = 17) -> Path:
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = PlateDetector(width=ckpt["width"])
    model.load_state_dict(ckpt["model"])
    wrapper = PlateDetectorInference(model).eval()

    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 1, INPUT_HEIGHT, INPUT_WIDTH)
    torch.onnx.export(
        wrapper, (dummy,), str(out),
        input_names=["image"], output_names=["scores", "boxes"],
        dynamic_axes={"image": {0: "batch"}, "scores": {0: "batch"}, "boxes": {0: "batch"}},
        opset_version=opset, dynamo=False,
    )

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    batch = torch.rand(3, 1, INPUT_HEIGHT, INPUT_WIDTH)
    with torch.no_grad():
        exp_scores, exp_boxes = wrapper(batch)
    scores, boxes = session.run(["scores", "boxes"], {"image": batch.numpy()})
    # Near-ties between neighbouring cells can pick a different local maximum under different float rounding;
    # that only happens at scores far below any detection threshold, so compare the meaningful peaks only.
    meaningful = np.maximum(exp_scores.numpy(), scores) >= 0.1
    score_diff = float(np.abs(exp_scores.numpy() - scores)[meaningful].max(initial=0.0))
    box_diff = float(np.abs(exp_boxes.numpy() - boxes).max())  # pixels, values up to ~500
    if score_diff > 1e-4 or box_diff > 1e-2:
        raise RuntimeError(f"ONNX output differs from PyTorch: scores {score_diff:g}, boxes {box_diff:g} px")

    out.with_suffix(".json").write_text(
        json.dumps({
            "input": "image", "outputs": ["scores", "boxes"],
            "input_shape": [None, 1, INPUT_HEIGHT, INPUT_WIDTH],
            "output_shapes": {"scores": [None, 1, OUT_HEIGHT, OUT_WIDTH], "boxes": [None, 4, OUT_HEIGHT, OUT_WIDTH]},
            "stride": STRIDE,
            "preprocess": f"grayscale, letterbox to {INPUT_WIDTH}x{INPUT_HEIGHT} (keep aspect, pad {LETTERBOX_PAD}), divide by 255",
        }, indent=2),
        encoding="utf-8",
    )
    print(f"{out} ({out.stat().st_size / 1e6:.2f} MB), max |onnx - torch|: scores {score_diff:.2e}, boxes {box_diff:.2e} px")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Export a trained detector to ONNX.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("models/detector.onnx"))
    args = p.parse_args()
    export(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
