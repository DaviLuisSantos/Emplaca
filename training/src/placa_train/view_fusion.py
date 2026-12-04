"""Does reading a plate through several crops of the same box help? An offline experiment on boxes the pipeline already found.

    python -m placa_train.view_fusion data/real data/real/combo_d2r3_tiled.jsonl --recognizer data/finetune/run3/recognizer_candidate.onnx

Today every box is read once, through a crop with a margin of 8% of the box around it. The detector's box is not exact, and the
recognizer is sensitive to how the plate sits in the crop, so reading the same box through several margins (and fusing the
distributions) is a cheap test-time augmentation. This script replays it on the boxes of a ``emplaca read --json`` run, without
touching the pipeline, and reports the yield (a box read EXACTLY as the event's plate with probability >= 0.5) per setting.

Fusion modes: ``mean`` averages the probabilities of the views; ``log`` multiplies them (a geometric mean, renormalized), which
sharpens agreement and punishes disagreement. The syntactic decoder then runs on the fused distributions as usual.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from placa_synth.plates import ALPHABET

from .crops import crop_box
from .detector_real import mask_header
from .split import frame_header_rows
from .metrics import constrained_decode
from .model import IMAGE_HEIGHT, IMAGE_WIDTH
from .pipeline_yield import READ, load_frames, read_run


def fuse(views: np.ndarray, mode: str = "mean") -> np.ndarray:
    """views: (K, 7, 36) probabilities of one box seen through K crops -> (7, 36) fused, each position summing to 1."""
    if mode == "mean":
        out = views.mean(axis=0)
    elif mode == "log":
        logs = np.log(np.maximum(views, 1e-6)).mean(axis=0)
        out = np.exp(logs - logs.max(axis=-1, keepdims=True))
    else:
        raise ValueError(f"unknown fusion mode '{mode}'")
    return out / out.sum(axis=-1, keepdims=True)


def prepare(crop: np.ndarray) -> np.ndarray:
    """A grayscale crop as the recognizer's input: 192x64, INTER_AREA when shrinking, bicubic otherwise (training preprocessing)."""
    interp = cv2.INTER_AREA if crop.shape[0] > IMAGE_HEIGHT else cv2.INTER_CUBIC
    return cv2.resize(crop, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=interp)


def read_boxes(recognizer: Path, crops: list[np.ndarray]) -> np.ndarray:
    """(N, 7, 36) probabilities for N prepared crops."""
    session = ort.InferenceSession(str(recognizer), providers=["CPUExecutionProvider"])
    out = []
    for start in range(0, len(crops), 256):
        x = (np.stack(crops[start:start + 256]).astype(np.float32) / 255.0)[:, None]
        out.append(session.run(["probs"], {"image": x})[0])
    return np.concatenate(out) if out else np.zeros((0, 7, len(ALPHABET)), np.float32)


def joint(probs: np.ndarray, text: str) -> float:
    return float(math.prod(probs[k, ALPHABET.index(c)] for k, c in enumerate(text)))


def evaluate(dataset: Path, run_path: Path, recognizer: Path, split: str, settings: list[tuple[str, tuple[float, ...], str]]) -> dict[str, dict]:
    """For each (name, margins, mode): yield, confident reads and their precision, over the kept frames of ``split``."""
    frames, run = load_frames(dataset, split), read_run(run_path)
    items = []  # one entry per box: frame name, the box, and one crop per margin of the union of all settings
    margins = sorted({m for _, ms, _ in settings for m in ms})
    for name, frame in frames.items():
        boxes = run.get(name, [])
        if not boxes:
            continue
        gray = mask_header(cv2.imread(str(dataset / frame["image_path"]), cv2.IMREAD_GRAYSCALE), frame_header_rows(frame))
        h, w = gray.shape
        for p in boxes:
            b = p["box"]
            crops = {}
            for m in margins:
                box = crop_box(b["x"], b["y"], b["width"], b["height"], w, h, m)
                if box is not None:
                    crops[m] = prepare(gray[box[1]:box[3], box[0]:box[2]])
            if crops:
                items.append((name, crops))

    flat, index = [], {}
    for i, (_, crops) in enumerate(items):
        for m, crop in crops.items():
            index[(i, m)] = len(flat)
            flat.append(crop)
    probs = read_boxes(recognizer, flat)

    results = {}
    for label, ms, mode in settings:
        yielded, confident, right, total_boxes = set(), 0, 0, 0
        for i, (name, crops) in enumerate(items):
            views = [probs[index[(i, m)]] for m in ms if (i, m) in index]
            if not views:
                continue
            fused = fuse(np.stack(views), mode)
            text = constrained_decode(fused[None])[0]
            p = joint(fused, text)
            hint = frames[name]["plate_hint"]
            total_boxes += 1
            if p >= 0.9:
                confident += 1
                right += text == hint
            if text == hint and p >= READ:
                yielded.add(name)
        results[label] = {"yield": len(yielded) / max(len(frames), 1), "boxes": total_boxes, "confident": confident, "confident_right": right}
    return results


SETTINGS = [
    ("1 view  margin 0.08 (today)", (0.08,), "mean"),
    ("1 view  margin 0.00", (0.0,), "mean"),
    ("1 view  margin 0.16", (0.16,), "mean"),
    ("3 views 0.04/0.08/0.16  mean", (0.04, 0.08, 0.16), "mean"),
    ("3 views 0.04/0.08/0.16  log", (0.04, 0.08, 0.16), "log"),
    ("3 views 0.00/0.08/0.16  mean", (0.0, 0.08, 0.16), "mean"),
    ("5 views 0.0..0.24      mean", (0.0, 0.06, 0.12, 0.18, 0.24), "mean"),
    ("5 views 0.0..0.24      log", (0.0, 0.06, 0.12, 0.18, 0.24), "log"),
]


def main() -> None:
    p = argparse.ArgumentParser(description="Offline test of multi-crop fusion on the boxes of a pipeline run.")
    p.add_argument("dataset", type=Path)
    p.add_argument("run", type=Path, help="output of `emplaca read --json` over the kept frames of the split")
    p.add_argument("--recognizer", type=Path, required=True)
    p.add_argument("--split", default="test")
    args = p.parse_args()
    results = evaluate(args.dataset, args.run, args.recognizer, args.split, SETTINGS)
    print(f"{'setting':<34}{'yield':>8}{'confident reads':>17}{'  precision':>12}")
    for label, r in results.items():
        precision = f"{r['confident_right'] / r['confident']:.1%}" if r["confident"] else "-"
        print(f"{label:<34}{r['yield']:>8.1%}{r['confident']:>17}{precision:>12}")


if __name__ == "__main__":
    main()
