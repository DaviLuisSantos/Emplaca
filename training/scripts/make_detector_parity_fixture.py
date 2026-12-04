"""Create a Python<->.NET parity fixture for a detector model.

    python scripts/make_detector_parity_fixture.py models/detector.onnx ../models/detector.parity.json

For N synthetic validation scenes it stores the exact 320x512 grayscale input and the detections (score >= 0.3, after NMS)
that onnxruntime + the Python decoder produce. The .NET test suite replays the frames through OnnxPlateDetector and must
get the same boxes. Regenerate whenever the model file changes.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from placa_synth.fonts import discover_fonts
from placa_synth.scene import SCENE_HEIGHT, SCENE_WIDTH, SceneOptions, make_scene
from placa_train.detector_metrics import decode, match
from placa_train.detector_train import VAL_SEED

THRESHOLD = 0.3


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=24)
    args = p.parse_args()

    opts = SceneOptions(seed=VAL_SEED)
    pools = discover_fonts(opts.font_dir)
    scenes = [make_scene(i, opts, pools) for i in range(args.count)]
    batch = (np.stack([s.image for s in scenes]).astype(np.float32) / 255.0)[:, None]

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    scores, boxes = session.run(["scores", "boxes"], {"image": batch})
    detections = decode(scores, boxes, THRESHOLD)

    fixture = {
        "model": args.model.name, "width": SCENE_WIDTH, "height": SCENE_HEIGHT, "threshold": THRESHOLD,
        "samples": [
            {
                "image": base64.b64encode(s.image.tobytes()).decode("ascii"),
                "truth": np.round(s.boxes, 3).tolist(),
                "detections": np.round(d, 4).tolist(),  # x1, y1, x2, y2, score
            }
            for s, d in zip(scenes, detections, strict=True)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(fixture), encoding="utf-8")
    m = match(detections, [s.boxes for s in scenes])
    print(f"{args.out}: {args.count} scenes, precision {m['precision']:.2f} recall {m['recall']:.2f} "
          f"({args.out.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
