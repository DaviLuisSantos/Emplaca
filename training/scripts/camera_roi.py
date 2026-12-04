"""Where each camera sees plates: one tile region per camera and resolution, from the training frames.

    python scripts/camera_roi.py --out ../data/rois.json a=../data/real:../data/combined/runs/a_train_tiled.jsonl \
        a=../data/sites/a2:../data/combined/runs/a2_train_tiled.jsonl b=../data/sites/b:../data/combined/runs/b_train_tiled.jsonl

The same key twice (two batches of one installation) pools their boxes.

Takes, per site, a dataset and a tiled pipeline run over its TRAIN frames, keeps the boxes read exactly as the file-name plate
(p >= 0.5), and per (site, camera, frame size) writes the rectangle that holds 99% of them (0.5th to 99.5th percentile of the box
edges) grown by one median plate width on every side. That rectangle is what `emplaca read --tile-roi x1,y1,x2,y2` takes for that
camera: the tiles cover only the road, the whole-frame pass still covers everything. Groups with fewer than --min-plates boxes are
left out (no region: tile the whole frame).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from placa_train.pipeline_yield import READ, load_frames, read_run


def region(boxes: np.ndarray, width: int, height: int) -> tuple[int, int, int, int]:
    """boxes: (N, 4) x1, y1, x2, y2 -> the region x1, y1, x2, y2 inside the frame."""
    margin = float(np.median(boxes[:, 2] - boxes[:, 0]))
    return (max(0, int(np.percentile(boxes[:, 0], 0.5) - margin)), max(0, int(np.percentile(boxes[:, 1], 0.5) - margin)),
            min(width, int(np.percentile(boxes[:, 2], 99.5) + margin)), min(height, int(np.percentile(boxes[:, 3], 99.5) + margin)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sites", nargs="+", metavar="KEY=DATASET:TRAIN_RUN")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--min-plates", type=int, default=30)
    args = p.parse_args()
    boxes: dict[str, list] = defaultdict(list)
    sizes: dict[str, tuple[int, int]] = {}
    for item in args.sites:
        key, _, rest = item.partition("=")
        dataset, _, run_path = rest.partition(":")
        frames, run = load_frames(Path(dataset), "train"), read_run(Path(run_path))
        for name, f in frames.items():
            group = f"{key}:{f['camera']}:{f['width']}x{f['height']}"
            sizes[group] = (int(f["width"]), int(f["height"]))
            for plate in run.get(name, []):
                if plate["plate"] == f["plate_hint"] and plate["probability"] >= READ:
                    b = plate["box"]
                    boxes[group].append((b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]))
    out = {g: region(np.array(b), *sizes[g]) for g, b in sorted(boxes.items()) if len(b) >= args.min_plates}
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for g, r in out.items():
        print(f"{g:<36} {len(boxes[g]):>5} plates  ->  --tile-roi {','.join(map(str, r))}")


if __name__ == "__main__":
    main()
