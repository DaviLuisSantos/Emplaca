"""Training scenes for the detector from the real captures, with pseudo-labels (there are no hand-drawn boxes).

    python -m placa_train.detector_real data/real --recognizer data/finetune/run2/recognizer_candidate.onnx --out data/detector/real

What is a label here
  * POSITIVE: a box the current detector produced whose crop the (much better) recognizer reads EXACTLY as the event's plate
    (the file name) with probability >= ``min_prob``. Two independent signals agree, so it is almost surely a plate.
  * NEGATIVE: everything else in the frame. That is what teaches "red bricks, bumpers and façades are not plates".
  * A frame is skipped when it has no positive, or when it has another detection that could be a second, real plate
    (probability >= ``other_prob`` and not overlapping the positive): treating a real plate as background would punish the
    detector for finding it.

What this cannot do: it cannot teach the detector to find plates it already misses, because those never become positives.
It improves precision and robustness (real appearance, real clutter); recall needs boxes drawn by a person.

The header burned into the 1280x720 cameras is blanked before use (same rule as ``emplaca --mask-header``), so the detector never
sees the plate text written in it. Frames are letterboxed to 512x320 exactly as ``OnnxPlateDetector`` does at inference.
Output shards have the format of ``detector_pack`` (images, boxes, counts), so ``detector_train.load_scenes`` reads them.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from placa_synth.scene import MAX_PLATES, SCENE_HEIGHT, SCENE_WIDTH

from .detector_metrics import iou
from .evalreal import predict_onnx
from .realdata import load_gray_crop
from .split import frame_header_rows, header_overlap

PAD_VALUE = 114  # OnnxPlateDetector.PadValue


def letterbox(gray: np.ndarray) -> tuple[np.ndarray, float, int, int]:
    """Same geometry as ``OnnxPlateDetector.Letterbox``: keep the aspect, pad with gray, center with integer offsets."""
    h, w = gray.shape
    scale = min(SCENE_WIDTH / w, SCENE_HEIGHT / h)
    nw = min(max(int(round(w * scale)), 1), SCENE_WIDTH)
    nh = min(max(int(round(h * scale)), 1), SCENE_HEIGHT)
    pad_x, pad_y = (SCENE_WIDTH - nw) // 2, (SCENE_HEIGHT - nh) // 2
    canvas = np.full((SCENE_HEIGHT, SCENE_WIDTH), PAD_VALUE, np.uint8)
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = cv2.resize(gray, (nw, nh), interpolation=interp)
    return canvas, scale, pad_x, pad_y


def mask_header(gray: np.ndarray, rows: int) -> np.ndarray:
    """The frame with its top ``rows`` rows (burned-in header text) set to black."""
    if rows:
        gray = gray.copy()
        gray[:rows] = 0
    return gray


def _box(row: dict) -> tuple[float, float, float, float]:
    x, y, w, h = (float(row[k]) for k in ("x", "y", "w", "h"))
    return x, y, x + w, y + h


def mine_frames(dataset: Path, recognizer: Path, split: str, min_prob: float = 0.5, other_prob: float = 0.1,
                exclude_cameras: tuple[str, ...] = ()) -> tuple[dict[str, list[tuple]], Counter]:
    """{image_path: [positive boxes (x1, y1, x2, y2) in frame pixels]} for the usable frames of ``split`` and a tally of why others were not."""
    with (dataset / "split_frames.csv").open(encoding="utf-8", newline="") as f:
        frames = {r["image_path"]: r for r in csv.DictReader(f)
                  if r["split"] == split and r["kept"] == "1" and not r["camera"].endswith(exclude_cameras)}
    with (dataset / "crops.csv").open(encoding="utf-8", newline="") as f:
        crops = [r for r in csv.DictReader(f) if r["image_path"] in frames]

    texts, joint = predict_onnx(recognizer, np.stack([load_gray_crop(dataset / r["crop_path"]) for r in crops])) if crops else ([], [])
    by_frame: dict[str, list[tuple[dict, str, float]]] = defaultdict(list)
    for r, t, p in zip(crops, texts, joint):
        if not header_overlap(frame_header_rows(frames[r["image_path"]]), float(r["y"])):  # boxes on the burned-in text are not scene content
            by_frame[r["image_path"]].append((r, t, float(p)))

    kept: dict[str, list[tuple]] = {}
    tally: Counter = Counter()
    for image_path, frame in frames.items():
        dets = by_frame.get(image_path, [])
        positives = [r for r, t, p in dets if t == frame["plate_hint"] and p >= min_prob]
        if not positives:
            tally["no confirmed plate"] += 1
            continue
        pos_boxes = [_box(r) for r in positives]
        rivals = [r for r, t, p in dets if p >= other_prob and not any(r is q for q in positives)
                  and all(iou(np.array(_box(r)), np.array(b)) <= 0.1 for b in pos_boxes)]
        if rivals:
            tally["another plausible plate in the frame"] += 1
            continue
        tally["usable"] += 1
        kept[image_path] = pos_boxes[:MAX_PLATES]
    return kept, tally


def build(dataset: Path, recognizer: Path, out_dir: Path, split: str, min_prob: float = 0.5, shard_size: int = 500,
          exclude_cameras: tuple[str, ...] = ()) -> dict:
    mined, tally = mine_frames(dataset, recognizer, split, min_prob, exclude_cameras=exclude_cameras)
    with (dataset / "split_frames.csv").open(encoding="utf-8", newline="") as f:
        meta = {r["image_path"]: r for r in csv.DictReader(f)}
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.npz"):
        old.unlink()

    paths = sorted(mined)
    for shard, start in enumerate(range(0, len(paths), shard_size)):
        chunk = paths[start:start + shard_size]
        images = np.empty((len(chunk), SCENE_HEIGHT, SCENE_WIDTH), np.uint8)
        boxes = np.zeros((len(chunk), MAX_PLATES, 4), np.float32)
        counts = np.zeros(len(chunk), np.uint8)
        for k, image_path in enumerate(chunk):
            gray = cv2.imread(str(dataset / image_path), cv2.IMREAD_GRAYSCALE)
            canvas, scale, pad_x, pad_y = letterbox(mask_header(gray, frame_header_rows(meta[image_path])))
            images[k] = canvas
            for j, (x1, y1, x2, y2) in enumerate(mined[image_path]):
                boxes[k, j] = [x1 * scale + pad_x, y1 * scale + pad_y, x2 * scale + pad_x, y2 * scale + pad_y]
            counts[k] = len(mined[image_path])
        np.savez(out_dir / f"shard_{shard:04d}.npz", images=images, boxes=boxes, counts=counts, labels=counts)
    plates = len({meta[p]["plate"] for p in paths})
    (out_dir / "complete.json").write_text(json.dumps({"frames": len(paths), "plates": plates, "split": split, "tally": dict(tally)}), encoding="utf-8")
    return {"frames": len(paths), "plates": plates, "tally": dict(tally)}


def main() -> None:
    p = argparse.ArgumentParser(description="Pseudo-labelled detector scenes from the real captures.")
    p.add_argument("dataset", type=Path)
    p.add_argument("--recognizer", type=Path, required=True, help="recognizer ONNX used to confirm plates (the best one)")
    p.add_argument("--out", type=Path, required=True, help="output folder; train/ and val/ are written inside")
    p.add_argument("--min-prob", type=float, default=0.5)
    p.add_argument("--exclude-cameras", nargs="*", default=[], metavar="SUFFIX", help="leave these cameras out (a generalization proxy)")
    args = p.parse_args()
    for split in ("train", "val"):
        r = build(args.dataset, args.recognizer, args.out / split, split, args.min_prob, exclude_cameras=tuple(args.exclude_cameras))
        print(f"{split}: {r['frames']} frames from {r['plates']} plates | {r['tally']}")


if __name__ == "__main__":
    main()
