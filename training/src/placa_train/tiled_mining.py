"""Small plates found by the tiled detector, turned into training data for the detector and the recognizer.

    emplaca read data/real/eval_frames_train --json --tile 640 --tile-always --mask-header 1280:48 ... > data/real/train_tiled.jsonl
    python -m placa_train.tiled_mining data/real --train-run data/real/train_tiled.jsonl --val-run data/real/val_tiled.jsonl \\
        --scenes data/detector/real_tiled --crops

Confirmation is the same rule as ``detector_real``: a box is a positive when the recognizer reads it EXACTLY as the event's plate with
probability >= ``min_prob`` (the readings are the ones in the run file, made by the recognizer given to the CLI). A frame is skipped
when it has another plausible plate that is not one of the positives.

What it writes
  scenes   detector scenes at the scale tiles are looked at (window 640x400 -> 512x320, scale 0.8): windows that contain a confirmed
           plate entirely, and plate-free windows from the same frames as negatives. Training the detector on these teaches it, at
           the scale it will be used, what small real plates and real clutter look like.
  crops    ``split_crops_tiled.csv`` + ``crops_tiled/``: crops of the boxes the tiled run produced that are not already in
           ``crops.csv``, for the recognizer. Same columns as ``split_crops.csv``; the header-free, split and cap rules are the same.

Plates are confirmed by the file name, so this only mines plates that are found AND read: it makes the detector and recognizer better at
small plates they can already be coaxed into reading; it does not teach anything about plates that stay unreadable.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from placa_synth.scene import MAX_PLATES, SCENE_HEIGHT, SCENE_WIDTH

from .detector_real import PAD_VALUE, letterbox, mask_header
from .pipeline_yield import read_run
from .split import frame_header_rows, header_overlap

TILE_WIDTH, TILE_HEIGHT = 640, 400
CROP_MARGIN = 0.08
CAP_PER_PLATE = 20  # extra small-plate crops kept per plate (a stable pseudo-random subset)

TILED_CROP_COLUMNS = ["crop_path", "image_path", "plate", "split", "kept", "header_overlap", "camera", "day", "plate_hint", "det_conf",
                      "w", "h", "pred_plate", "pred_prob", "matches_hint"]


def _box(p: dict) -> tuple[float, float, float, float]:
    b = p["box"]
    return b["x"], b["y"], b["x"] + b["width"], b["y"] + b["height"]


def _iou(a: tuple, b: tuple) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def load_frames(dataset: Path, split: str, exclude_cameras: tuple[str, ...] = ()) -> dict[str, dict]:
    with (dataset / "split_frames.csv").open(encoding="utf-8", newline="") as f:
        return {Path(r["image_path"]).name: r for r in csv.DictReader(f)
                if r["split"] == split and r["kept"] == "1" and not r["camera"].endswith(exclude_cameras)}


def confirm(frames: dict[str, dict], run: dict[str, list[dict]], min_prob: float = 0.5, other_prob: float = 0.1) -> tuple[dict, Counter]:
    """{frame name: (positives, others)} for the usable frames, both as lists of run records, and a tally of why others were not."""
    usable: dict[str, tuple[list[dict], list[dict]]] = {}
    tally: Counter = Counter()
    for name, frame in frames.items():
        plates = [p for p in run.get(name, []) if not header_overlap(frame_header_rows(frame), p["box"]["y"])]
        positives = [p for p in plates if p.get("plate") == frame["plate_hint"] and (p.get("probability") or 0) >= min_prob]
        if not positives:
            tally["no confirmed plate"] += 1
            continue
        rivals = [p for p in plates if p not in positives and (p.get("probability") or 0) >= other_prob
                  and all(_iou(_box(p), _box(q)) <= 0.1 for q in positives)]
        if rivals:
            tally["another plausible plate in the frame"] += 1
            continue
        tally["usable"] += 1
        usable[name] = (positives, [p for p in plates if p not in positives])
    return usable, tally


def _window(rng: random.Random, frame_w: int, frame_h: int, inside: tuple | None = None) -> tuple[int, int]:
    """Top-left of a 640x400 window; with ``inside`` the window contains that box entirely (as far as the frame allows)."""
    max_x, max_y = max(frame_w - TILE_WIDTH, 0), max(frame_h - TILE_HEIGHT, 0)
    if inside is None:
        return rng.randint(0, max_x), rng.randint(0, max_y)
    x1, y1, x2, y2 = inside
    lo_x, hi_x = max(0, int(np.ceil(x2)) - TILE_WIDTH), min(max_x, int(np.floor(x1)))
    lo_y, hi_y = max(0, int(np.ceil(y2)) - TILE_HEIGHT), min(max_y, int(np.floor(y1)))
    return rng.randint(lo_x, max(lo_x, hi_x)), rng.randint(lo_y, max(lo_y, hi_y))


def _intersects(window: tuple, box: tuple) -> bool:
    return window[0] < box[2] and box[0] < window[2] and window[1] < box[3] and box[1] < window[3]


def _scene(gray: np.ndarray, x0: int, y0: int, boxes: list[tuple]) -> tuple[np.ndarray, np.ndarray, int] | None:
    """The window at (x0, y0) as a 512x320 scene with the boxes that lie fully inside it; None if a box is only partly inside."""
    h, w = gray.shape
    tile = gray[y0:y0 + TILE_HEIGHT, x0:x0 + TILE_WIDTH]
    scaled, scale, pad_x, pad_y = letterbox(tile)
    out = []
    for x1, y1, x2, y2 in boxes:
        ix = min(x2, x0 + TILE_WIDTH) - max(x1, x0)
        iy = min(y2, y0 + TILE_HEIGHT) - max(y1, y0)
        if ix <= 0 or iy <= 0:
            continue
        if ix * iy < 0.999 * (x2 - x1) * (y2 - y1):
            return None  # a plate cut by the window border is not a clean positive nor a clean negative
        out.append([(x1 - x0) * scale + pad_x, (y1 - y0) * scale + pad_y, (x2 - x0) * scale + pad_x, (y2 - y0) * scale + pad_y])
    boxes_arr = np.zeros((MAX_PLATES, 4), np.float32)
    for k, b in enumerate(out[:MAX_PLATES]):
        boxes_arr[k] = b
    return scaled, boxes_arr, min(len(out), MAX_PLATES)


def build_scenes(dataset: Path, split: str, run_path: Path, out_dir: Path, seed: int = 0, negatives_per_positive: float = 0.5,
                 min_prob: float = 0.5, shard_size: int = 500, exclude_cameras: tuple[str, ...] = ()) -> dict:
    frames = load_frames(dataset, split, exclude_cameras)
    usable, tally = confirm(frames, read_run(run_path), min_prob)
    rng = random.Random(seed)
    images, boxes, counts = [], [], []
    for name in sorted(usable):
        positives, others = usable[name]
        frame = frames[name]
        gray = cv2.imread(str(dataset / frame["image_path"]), cv2.IMREAD_GRAYSCALE)
        gray = mask_header(gray, frame_header_rows(frame))
        h, w = gray.shape
        pos_boxes = [_box(p) for p in positives]
        # whole-frame scene: the same as detector_real, with the small plates now labeled
        canvas, scale, pad_x, pad_y = letterbox(gray)
        whole = np.zeros((MAX_PLATES, 4), np.float32)
        for k, (x1, y1, x2, y2) in enumerate(pos_boxes[:MAX_PLATES]):
            whole[k] = [x1 * scale + pad_x, y1 * scale + pad_y, x2 * scale + pad_x, y2 * scale + pad_y]
        images.append(canvas); boxes.append(whole); counts.append(min(len(pos_boxes), MAX_PLATES))
        # tile scenes around each positive, and plate-free windows as negatives
        for box in pos_boxes[:2]:
            for _ in range(6):
                x0, y0 = _window(rng, w, h, box)
                scene = _scene(gray, x0, y0, pos_boxes)
                if scene is not None:
                    images.append(scene[0]); boxes.append(scene[1]); counts.append(scene[2])
                    break
        wanted = int(round(negatives_per_positive * min(len(pos_boxes), 2)))
        guard = [_box(p) for p in positives + others if (p.get("probability") or 0) >= 0.05]
        for _ in range(wanted):
            for _ in range(30):
                x0, y0 = _window(rng, w, h)
                window = (x0, y0, x0 + TILE_WIDTH, y0 + TILE_HEIGHT)
                if not any(_intersects(window, b) for b in guard):
                    scene = _scene(gray, x0, y0, [])
                    images.append(scene[0]); boxes.append(scene[1]); counts.append(0)
                    break

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard_*.npz"):
        old.unlink()
    for shard, start in enumerate(range(0, len(images), shard_size)):
        sl = slice(start, start + shard_size)
        c = np.asarray(counts[sl], np.uint8)
        np.savez(out_dir / f"shard_{shard:04d}.npz", images=np.stack(images[sl]), boxes=np.stack(boxes[sl]), counts=c, labels=c)
    summary = {"frames": len(usable), "scenes": len(images), "with_plate": int(sum(c > 0 for c in counts)), "tally": dict(tally)}
    (out_dir / "complete.json").write_text(json.dumps(summary), encoding="utf-8")
    return summary


def build_crops(dataset: Path, runs: dict[str, Path]) -> dict:
    """Crops of the tiled runs' boxes that are new (not in crops.csv), with the columns of split_crops.csv.

    ``runs`` maps a split ("train", "val") to the output of ``emplaca read --json --tile ...`` over that split's kept frames."""
    with (dataset / "crops.csv").open(encoding="utf-8", newline="") as f:
        existing: dict[str, list[tuple]] = {}
        for r in csv.DictReader(f):
            x, y, w, h = (float(r[k]) for k in ("x", "y", "w", "h"))
            existing.setdefault(Path(r["image_path"]).name, []).append((x, y, x + w, y + h))
    out_dir = dataset / "crops_tiled"
    out_dir.mkdir(exist_ok=True)
    rows: list[list] = []
    for split, run_path in runs.items():
        frames, run = load_frames(dataset, split), read_run(run_path)
        for name, frame in sorted(frames.items()):
            gray = None
            for p in run.get(name, []):
                box = _box(p)
                if any(_iou(box, e) > 0.5 for e in existing.get(name, [])):
                    continue  # the whole-frame pass already produced this crop
                if gray is None:
                    gray = cv2.imread(str(dataset / frame["image_path"]), cv2.IMREAD_GRAYSCALE)
                x1, y1, x2, y2 = box
                bw, bh = x2 - x1, y2 - y1
                left, top = max(int(np.floor(x1 - bw * CROP_MARGIN)), 0), max(int(np.floor(y1 - bh * CROP_MARGIN)), 0)
                right = min(int(np.ceil(x2 + bw * CROP_MARGIN)), gray.shape[1])
                bottom = min(int(np.ceil(y2 + bh * CROP_MARGIN)), gray.shape[0])
                if right <= left or bottom <= top:
                    continue
                crop_name = f"crops_tiled/tcrop_{len(rows) + 1:06d}.png"
                cv2.imwrite(str(dataset / crop_name), gray[top:bottom, left:right], [cv2.IMWRITE_PNG_COMPRESSION, 3])
                text = p.get("plate") or ""
                rows.append([crop_name, frame["image_path"], frame["plate"], split, 0, int(header_overlap(frame_header_rows(frame), y1)),
                             frame["camera"], frame["day"], frame["plate_hint"], f"{p.get('detection') or 0:.3f}", f"{bw:.1f}", f"{bh:.1f}",
                             text, f"{p.get('probability') or 0:.4f}", int(text == frame["plate_hint"])])
    # per-plate cap: a stable pseudo-random subset among the header-free crops
    by_plate: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        if r[5] == 0:
            by_plate.setdefault(r[2], []).append(i)
    for indices in by_plate.values():
        indices.sort(key=lambda i: hashlib.sha256(rows[i][0].encode()).hexdigest())
        for i in indices[:CAP_PER_PLATE]:
            rows[i][4] = 1
    with (dataset / "split_crops_tiled.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(TILED_CROP_COLUMNS)
        w.writerows(rows)
    return {"crops": len(rows), "kept": sum(r[4] for r in rows), "kept_reading_the_name": sum(1 for r in rows if r[4] and r[14])}


def main() -> None:
    p = argparse.ArgumentParser(description="Turn the small plates found by the tiled detector into training data.")
    p.add_argument("dataset", type=Path)
    p.add_argument("--train-run", type=Path, required=True, help="`emplaca read --json --tile 640 --tile-always` over the kept train frames")
    p.add_argument("--val-run", type=Path, required=True, help="the same over the kept validation frames")
    p.add_argument("--scenes", type=Path, default=None, help="write detector scenes to <this folder>/train and /val")
    p.add_argument("--crops", action="store_true", help="also write crops_tiled/ and split_crops_tiled.csv for the recognizer")
    p.add_argument("--exclude-cameras", nargs="*", default=[], metavar="SUFFIX", help="leave these cameras out of the scenes (a generalization proxy)")
    args = p.parse_args()
    if args.scenes:
        for split, run in (("train", args.train_run), ("val", args.val_run)):
            print(f"scenes {split}:", build_scenes(args.dataset, split, run, args.scenes / split, exclude_cameras=tuple(args.exclude_cameras)))
    if args.crops:
        print("crops:", build_crops(args.dataset, {"train": args.train_run, "val": args.val_run}))


if __name__ == "__main__":
    main()
