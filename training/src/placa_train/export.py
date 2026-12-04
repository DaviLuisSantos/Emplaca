"""Export a checkpoint to ONNX and verify it against PyTorch.

Contract with Emplaca.Onnx:
  input  "image":  float32 [N, 1, 64, 192], grayscale scaled to [0, 1]
  output "probs":  float32 [N, 7, 36],      softmax per position, symbols in "0-9A-Z" order
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from placa_synth.plates import ALPHABET, PLATE_LENGTH

from .model import IMAGE_HEIGHT, IMAGE_WIDTH, PlateRecognizer, PlateRecognizerProbs


def export(checkpoint: Path, out: Path, opset: int = 17) -> Path:
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = PlateRecognizer(width=ckpt["width"])
    model.load_state_dict(ckpt["model"])
    wrapper = PlateRecognizerProbs(model).eval()

    out.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(2, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
    torch.onnx.export(
        wrapper, (dummy,), str(out),
        input_names=["image"], output_names=["probs"],
        dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
        opset_version=opset, dynamo=False,
    )

    # Parity check: ONNX Runtime must reproduce PyTorch on inputs it was not traced with.
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    batch = torch.rand(5, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
    expected = wrapper(batch).detach().numpy()
    actual = session.run(["probs"], {"image": batch.numpy()})[0]
    max_diff = float(np.abs(expected - actual).max())
    if max_diff > 1e-4:
        raise RuntimeError(f"ONNX output differs from PyTorch by {max_diff:g}")

    out.with_suffix(".json").write_text(
        json.dumps({
            "input": "image", "output": "probs",
            "input_shape": [None, 1, IMAGE_HEIGHT, IMAGE_WIDTH],
            "output_shape": [None, PLATE_LENGTH, len(ALPHABET)],
            "alphabet": ALPHABET,
            "preprocess": "grayscale, resize to 192x64 (INTER_AREA when shrinking, bicubic otherwise), divide by 255",
        }, indent=2),
        encoding="utf-8",
    )
    print(f"{out} ({out.stat().st_size / 1e6:.1f} MB), max |onnx - torch| = {max_diff:.2e}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Export a trained recognizer to ONNX.")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("models/recognizer.onnx"))
    args = p.parse_args()
    export(args.checkpoint, args.out)


if __name__ == "__main__":
    main()
