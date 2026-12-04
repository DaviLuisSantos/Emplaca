"""Read the boxes of a stored pipeline run with other recognizers, without running the detector again.

The boxes of an ``emplaca read --json`` run depend only on the detector, so any recognizer can be tried on the very same boxes:
each box is cut from the frame the way PlatePipeline does (header blanked, 8% margin), prepared like the training crops, read and
decoded with the syntactic decoder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from placa_synth.plates import ALPHABET

from .crops import CROP_MARGIN, crop_box
from .detector_real import mask_header
from .metrics import constrained_decode
from .split import frame_header_rows
from .view_fusion import prepare, read_boxes


@dataclass
class Box:
    frame: str                      # frame file name (the key of load_frames / read_run)
    stored: str                     # the reading stored in the run
    crop: np.ndarray                # prepared crop (192x64 gray)
    raw: np.ndarray | None = None   # the crop at frame resolution (kept only when asked, for people to look at)
    readings: dict[str, tuple[str, float]] = field(default_factory=dict)  # recognizer -> (text, joint probability)


def cut_boxes(dataset: Path, frames: dict[str, dict], run: dict[str, list[dict]], keep_raw: bool = False) -> list[Box]:
    """One Box per box of the run, over the given frames (a frame without boxes adds nothing)."""
    out = []
    for name, f in frames.items():
        boxes = run.get(name, [])
        if not boxes:
            continue
        gray = mask_header(cv2.imread(str(dataset / f["image_path"]), cv2.IMREAD_GRAYSCALE), frame_header_rows(f))
        h, w = gray.shape
        for b in boxes:
            box = crop_box(b["box"]["x"], b["box"]["y"], b["box"]["width"], b["box"]["height"], w, h, CROP_MARGIN)
            if box is not None:
                raw = gray[box[1]:box[3], box[0]:box[2]]
                out.append(Box(name, b["plate"], prepare(raw), raw.copy() if keep_raw else None))
    return out


def read_all(boxes: list[Box], recognizers: dict[str, Path]) -> list[Box]:
    """Fills ``readings`` of every box with every recognizer; returns the same list."""
    if not boxes:
        return boxes
    crops = [b.crop for b in boxes]
    for name, model in recognizers.items():
        probs = read_boxes(model, crops)
        for b, p, text in zip(boxes, probs, constrained_decode(probs)):
            b.readings[name] = (text, math.prod(float(p[j, ALPHABET.index(c)]) for j, c in enumerate(text)))
    return boxes
