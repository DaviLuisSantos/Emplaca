"""Real plate crops as training/validation arrays, shared by the fine-tuning and the evaluation on verified crops.

A crop is turned into the recognizer's input exactly as at inference: grayscale, resized to 192x64 (INTER_AREA when shrinking,
bicubic otherwise).
"""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from .data import encode
from .model import IMAGE_HEIGHT, IMAGE_WIDTH


def hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b)) if len(a) == len(b) else max(len(a), len(b))


def load_gray_crop(path: Path) -> np.ndarray:
    """uint8 [64, 192]."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"cannot read crop {path}")
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        interp = cv2.INTER_AREA if image.shape[0] > IMAGE_HEIGHT else cv2.INTER_CUBIC
        image = cv2.resize(image, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=interp)
    return image


def select_real(dataset: Path, split: str, max_hamming: int | None = None, tables: tuple[str, ...] = ("split_crops.csv",),
                exclude_cameras: tuple[str, ...] = (), apply_fixes: bool = True) -> list[dict]:
    """Kept crops of ``split`` that are outside the burned-in header, with a valid plate in the file name.

    ``max_hamming`` keeps only the crops whose reading by the model that made ``crops.csv`` is at most that many characters from
    the name. About a quarter of the crops are not plates at all (ground, bumper...) and some belong to another vehicle; a reading
    close to the name is strong evidence that the crop shows that plate, so this removes nearly all of them. It also removes
    plates the model gets badly wrong: repeat the selection with a better model to bring them in.

    ``tables`` lists the crop tables to read (all with the columns of ``split_crops.csv``). ``exclude_cameras`` drops every crop whose
    camera address ends with one of the given suffixes (e.g. ``(".14", ".15")``): a leave-camera-out experiment.

    For the train split, ``label_fixes.csv`` (from ``placa_train.plate_review``) replaces the names a person corrected and drops
    the plates nobody could read with certainty or that are really a validation/test vehicle; ``apply_fixes=False`` returns the
    names as they are.
    """
    rows: list[dict] = []
    for table in tables:  # more than one when extra crops (e.g. the small plates of the tiled detector) are added
        with (dataset / table).open(encoding="utf-8", newline="") as f:
            rows += [r for r in csv.DictReader(f) if r["split"] == split and r["kept"] == "1" and r["header_overlap"] == "0"]
    if exclude_cameras:
        rows = [r for r in rows if not r["camera"].endswith(exclude_cameras)]
    if apply_fixes and split == "train":
        rows = apply_label_fixes(dataset, rows)
    if max_hamming is not None:
        rows = [r for r in rows if hamming(r["pred_plate"], r["plate_hint"]) <= max_hamming]
    return rows


def apply_label_fixes(dataset: Path, rows: list[dict]) -> list[dict]:
    """``rows`` with the reviewed names of ``label_fixes.csv`` applied (original name kept in ``plate_hint_original``)."""
    path = dataset / "label_fixes.csv"
    if not path.exists():
        return rows
    with path.open(encoding="utf-8", newline="") as f:
        fixes = {r["plate"]: r for r in csv.DictReader(f)}
    out = []
    for r in rows:
        fix = fixes.get(r["plate"])
        if fix is None:
            out.append(r)
        elif fix["verdict"] not in ("unreadable", "other_split"):
            correct = fix["plate_correct"]
            out.append(r if correct == r["plate_hint"] else {**r, "plate_hint": correct, "plate_hint_original": r["plate_hint"]})
    return out


def load_crops(dataset: Path, rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """(images uint8 [N, 64, 192], labels int64 [N, 7]); the label is the plate as printed (the file name)."""
    images = np.stack([load_gray_crop(dataset / r["crop_path"]) for r in rows]) if rows else np.zeros((0, IMAGE_HEIGHT, IMAGE_WIDTH), np.uint8)
    labels = np.stack([encode(r["plate_hint"]) for r in rows]) if rows else np.zeros((0, 7), np.int64)
    return images, labels


def reread(dataset: Path, rows: list[dict], model: Path) -> list[dict]:
    """The same rows with ``pred_plate``/``pred_prob`` replaced by what ``model`` (a recognizer ONNX) reads from each crop now.

    Used to repeat the selection with a better model: the plates the first model got badly wrong are the ones this brings in."""
    from .evalreal import predict_onnx  # imported here: evalreal itself uses this module

    if not rows:
        return []
    texts, joint = predict_onnx(model, np.stack([load_gray_crop(dataset / r["crop_path"]) for r in rows]))
    return [{**r, "pred_plate": t, "pred_prob": f"{p:.6f}"} for r, t, p in zip(rows, texts, joint)]


def name_counts(dataset: Path, split: str = "train") -> Counter:
    """How many frames of ``split`` carry each plate name (valid-looking names only)."""
    with (dataset / "split_frames.csv").open(encoding="utf-8", newline="") as f:
        return Counter(r["plate_hint"] for r in csv.DictReader(f) if r["split"] == split)


def relabel(rows: list[dict], counts: Counter, min_count: int = 10, ratio: int = 5, max_hamming: int = 2) -> tuple[list[dict], int]:
    """Fix file names that the partner's system misread, by majority vote across the dataset.

    When the model reads a plate that differs from the name by at most ``max_hamming`` characters AND that reading is itself a
    name seen at least ``min_count`` times and ``ratio`` times more often than the name given, the reading replaces the name
    (the vehicle was registered under a misread variant a few times). The original name is kept in ``plate_hint_original``.
    Returns the rows and how many were changed."""
    out, changed = [], 0
    for r in rows:
        read, name = r["pred_plate"], r["plate_hint"]
        if read != name and hamming(read, name) <= max_hamming and counts[read] >= max(min_count, ratio * counts[name]):
            out.append({**r, "plate_hint": read, "plate_hint_original": name})
            changed += 1
        else:
            out.append(r)
    return out, changed
