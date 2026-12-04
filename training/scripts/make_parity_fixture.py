"""Create a Python<->.NET parity fixture for a recognizer model.

    python scripts/make_parity_fixture.py models/recognizer.onnx ../models/recognizer.parity.json

For N synthetic validation plates it stores the exact 64x192 grayscale input, the probabilities the ONNX model
produces under onnxruntime, and the plate text after the (Python port of the) syntactic decoder. The .NET test
suite replays the inputs through OnnxPlateRecognizer + PlateDecoder and must match both.
Regenerate whenever the model file changes.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from placa_synth.fonts import discover_fonts
from placa_synth.generate import GenerateOptions, make_sample
from placa_train.metrics import constrained_decode
from placa_train.model import IMAGE_HEIGHT, IMAGE_WIDTH
from placa_train.train import VAL_SEED


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=40)
    args = p.parse_args()

    opts = GenerateOptions(count=args.count, seed=VAL_SEED, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
    pools = discover_fonts(opts.font_dir)
    samples = [make_sample(i, opts, pools) for i in range(args.count)]
    gray = np.stack([cv2.cvtColor(s.image, cv2.COLOR_RGB2GRAY) for s in samples])  # (N, 64, 192) uint8

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    batch = (gray.astype(np.float32) / 255.0)[:, None]
    probs = session.run(["probs"], {"image": batch})[0]

    decoded = constrained_decode(probs)
    fixture = {
        "model": args.model.name,
        "width": IMAGE_WIDTH,
        "height": IMAGE_HEIGHT,
        "samples": [
            {
                "truth": s.spec.text,
                "decoded": d,
                "image": base64.b64encode(g.tobytes()).decode("ascii"),
                "probs": np.round(pr, 7).tolist(),
            }
            for s, d, g, pr in zip(samples, decoded, gray, probs, strict=True)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture), encoding="utf-8")
    correct = sum(s.spec.text == d for s, d in zip(samples, decoded))
    print(f"{args.out}: {args.count} samples, {correct} decoded correctly ({args.out.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
