"""Synthetic gate-camera frames for training the plate detector: plates pasted into cluttered scenes.

The plates come from ``make_sample`` (so they carry every recognizer augmentation: perspective, dirt, glare, IR,
blur...). The scene around them is procedural: vehicle-like panels, lights, bumper edges and, importantly,
*distractors* that look a bit like plates (signs, stickers, text on rectangles) so the detector learns
"plate", not "any rectangle with letters". Ground truth is the pasted box.

This is the weakest link of the synthetic pipeline: real frames are richer than any procedural background.
Evaluate the detector on real images before trusting it.
"""

from __future__ import annotations

import string
from dataclasses import dataclass

import cv2
import numpy as np

from .augment import AugmentConfig, _background, _jpeg
from .fonts import discover_fonts
from .generate import GenerateOptions, make_sample

SCENE_HEIGHT = 320
SCENE_WIDTH = 512
MAX_PLATES = 4

# The plate crop already carries its own jitter/IR/blur; keep the paste tight so the box is the plate.
_PLATE_AUGMENT = AugmentConfig(margin=(0.0, 0.02), max_corner_jitter=0.05, max_rotation_deg=6.0)


@dataclass(frozen=True)
class SceneOptions:
    seed: int = 0
    height: int = SCENE_HEIGHT
    width: int = SCENE_WIDTH
    plate_width: tuple[float, float] = (36.0, 230.0)  # pixels, log-uniform
    p_none: float = 0.12  # frames without a plate (pure negatives)
    p_two: float = 0.12
    font_dir: object = None


@dataclass(frozen=True)
class Scene:
    image: np.ndarray  # uint8 [H, W] grayscale
    boxes: np.ndarray  # float32 [N, 4] x1, y1, x2, y2 in pixels
    texts: tuple[str, ...] = ()  # plate text of each box


def make_scene(index: int, opts: SceneOptions = SceneOptions(), pools: dict | None = None) -> Scene:
    """Deterministic: the same (seed, index) always yields the same scene."""
    pools = pools or discover_fonts(opts.font_dir)
    rng = np.random.default_rng([opts.seed, index, 7])
    h, w = opts.height, opts.width

    roll = rng.random()
    n_plates = 0 if roll < opts.p_none else 2 if roll > 1 - opts.p_two else 1

    night = rng.random() < 0.3
    canvas = _scene_background(h, w, rng, night)

    plate_opts = GenerateOptions(count=0, seed=opts.seed + 1, height=64, augment=_PLATE_AUGMENT, font_dir=opts.font_dir)
    boxes: list[tuple[float, float, float, float]] = []
    texts: list[str] = []
    for k in range(n_plates):
        _place_plate(canvas, boxes, texts, make_sample(index * MAX_PLATES + k, plate_opts, pools), rng, opts, night)

    return Scene(_finish(canvas, rng), np.asarray(boxes, np.float32).reshape(-1, 4), tuple(texts))


# --- Background ----------------------------------------------------------------------------

def _scene_background(h: int, w: int, rng: np.random.Generator, night: bool) -> np.ndarray:
    canvas = _background(h, w, rng).astype(np.float32)
    for _ in range(int(rng.integers(3, 10))):
        _random_shape(canvas, rng)
    for _ in range(int(rng.integers(0, 4))):
        _distractor(canvas, rng)
    if night:
        canvas *= rng.uniform(0.15, 0.55)
        if rng.random() < 0.7:  # headlights / street lamps
            for _ in range(int(rng.integers(1, 4))):
                _light(canvas, rng)
    return canvas


def _color(rng: np.random.Generator) -> tuple[float, float, float]:
    return tuple(float(v) for v in rng.uniform(0, 1, 3))


def _random_shape(canvas: np.ndarray, rng: np.random.Generator) -> None:
    h, w = canvas.shape[:2]
    kind = int(rng.integers(0, 4))
    x, y = int(rng.integers(-20, w)), int(rng.integers(-20, h))
    sw, sh = int(rng.integers(15, w // 2)), int(rng.integers(8, h // 2))
    if kind == 0:
        cv2.rectangle(canvas, (x, y), (x + sw, y + sh), _color(rng), -1)
    elif kind == 1:
        cv2.ellipse(canvas, (x, y), (sw // 2 + 4, sh // 2 + 4), float(rng.uniform(0, 180)), 0, 360, _color(rng), -1)
    elif kind == 2:
        cv2.line(canvas, (x, y), (x + sw, y + int(rng.integers(-sh, sh + 1))), _color(rng), int(rng.integers(1, 6)))
    else:
        pts = (rng.random((4, 2)) * [sw, sh] + [x, y]).astype(np.int32)
        cv2.fillConvexPoly(canvas, pts, _color(rng))


def _light(canvas: np.ndarray, rng: np.random.Generator) -> None:
    h, w = canvas.shape[:2]
    center = (int(rng.integers(0, w)), int(rng.integers(0, h)))
    glow = np.zeros(canvas.shape[:2], np.float32)
    cv2.circle(glow, center, int(rng.integers(3, 14)), 1.0, -1)
    glow = cv2.GaussianBlur(glow, (0, 0), rng.uniform(3, 12)) * rng.uniform(1.5, 4.0)
    canvas += glow[..., None]


def _distractor(canvas: np.ndarray, rng: np.random.Generator) -> None:
    """A rectangle with characters on it that is not a plate: signs, stickers, painted numbers."""
    h, w = canvas.shape[:2]
    dw = int(rng.uniform(30, 200))
    dh = int(dw * rng.uniform(0.2, 0.8))
    x, y = int(rng.integers(0, max(1, w - dw))), int(rng.integers(0, max(1, h - dh)))
    panel = rng.choice([(1, 1, 1), (0.05, 0.05, 0.05), (0.1, 0.2, 0.7), (0.9, 0.8, 0.1), (0.8, 0.1, 0.1), (0.1, 0.5, 0.2)])
    ink = (1.0 - panel) if rng.random() < 0.7 else _color(rng)
    patch = np.empty((dh, dw, 3), np.uint8)  # putText only draws on 8-bit images
    patch[:] = (np.asarray(panel) * 255).astype(np.uint8)
    text = "".join(rng.choice(list(string.ascii_uppercase + string.digits), int(rng.integers(2, 9))))
    scale = dh / 28.0
    cv2.putText(patch, text, (3, int(dh * 0.75)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                tuple(int(v * 255) for v in ink), max(1, int(scale * 2)), cv2.LINE_AA)
    canvas[y:y + dh, x:x + dw] = patch.astype(np.float32) / 255.0


# --- Plate placement ------------------------------------------------------------------------

def _place_plate(canvas: np.ndarray, boxes: list, texts: list, sample, rng: np.random.Generator, opts: SceneOptions, night: bool,
                 placement: tuple[int, int, int] | None = None) -> None:
    h, w = canvas.shape[:2]
    plate = sample.image  # RGB uint8, ~64 px tall
    if sample.ir:
        plate = np.repeat(cv2.cvtColor(plate, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
    lo, hi = np.log(opts.plate_width[0]), np.log(opts.plate_width[1])
    for _ in range(1 if placement else 20):  # a few attempts to find a free spot
        if placement:
            x, y, pw = placement
            pw = min(pw, w - 4)
            ph = max(6, round(pw * plate.shape[0] / plate.shape[1]))
            ph, pw = min(ph, h - 4), (pw if ph < h - 4 else round((h - 4) * plate.shape[1] / plate.shape[0]))
            x, y = int(np.clip(x, 2, w - pw - 2)), int(np.clip(y, 2, h - ph - 2))  # tall (moto) plates do not fit the planned path
        else:
            pw = int(np.exp(rng.uniform(lo, hi)))
            ph = max(6, round(pw * plate.shape[0] / plate.shape[1]))
            if pw >= w - 4 or ph >= h - 4:
                continue
            x, y = int(rng.integers(2, w - pw - 1)), int(rng.integers(2, h - ph - 1))
        if any(_overlaps((x, y, x + pw, y + ph), b, pad=0.4) for b in boxes):
            continue
        interp = cv2.INTER_AREA if pw < plate.shape[1] else cv2.INTER_CUBIC
        patch = cv2.resize(plate, (pw, ph), interpolation=interp).astype(np.float32) / 255.0
        if night and not sample.ir:
            patch *= rng.uniform(0.3, 0.9)
        if rng.random() < 0.7:
            _vehicle_context(canvas, x, y, pw, ph, rng, night)
        canvas[y:y + ph, x:x + pw] = patch
        boxes.append((float(x), float(y), float(x + pw), float(y + ph)))
        texts.append(sample.spec.text)
        return


def _overlaps(a: tuple, b: tuple, pad: float) -> bool:
    pw, ph = (a[2] - a[0]) * pad, (a[3] - a[1]) * pad
    return not (a[2] + pw < b[0] or b[2] + pw < a[0] or a[3] + ph < b[1] or b[3] + ph < a[1])


def _vehicle_context(canvas: np.ndarray, x: int, y: int, pw: int, ph: int, rng: np.random.Generator, night: bool) -> None:
    """Bumper / trunk panel around the plate, with lights to the sides."""
    h, w = canvas.shape[:2]
    gx, gy = int(pw * rng.uniform(0.3, 1.4)), int(ph * rng.uniform(0.5, 2.5))
    paint = np.asarray(_color(rng), np.float32) * (rng.uniform(0.15, 0.6) if night else 1.0)
    cv2.rectangle(canvas, (max(0, x - gx), max(0, y - gy)), (min(w, x + pw + gx), min(h, y + ph + gy)),
                  tuple(float(v) for v in paint), -1)
    if rng.random() < 0.6:
        for side in (-1, 1):
            cx = x + pw // 2 + side * int(pw * rng.uniform(0.9, 1.5))
            cy = y + int(ph * rng.uniform(-0.3, 0.8))
            col = tuple(float(v) for v in rng.uniform(0.5, 1.0, 3) * (1.0 if not night else rng.uniform(0.6, 1.5)))
            cv2.ellipse(canvas, (cx, cy), (max(3, int(pw * 0.2)), max(2, int(ph * 0.5))), 0, 0, 360, col, -1)


# --- Sensor / digitization ---------------------------------------------------------------------

def _finish(canvas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    gray = cv2.cvtColor(np.clip(canvas, 0, 1).astype(np.float32), cv2.COLOR_RGB2GRAY)
    if rng.random() < 0.5:
        gray = np.clip(gray ** rng.uniform(0.7, 1.5) * rng.uniform(0.8, 1.2) + rng.uniform(-0.1, 0.1), 0, 1)
    if rng.random() < 0.3:
        gray = cv2.GaussianBlur(gray, (0, 0), rng.uniform(0.5, 1.6))
    if rng.random() < 0.2:
        length = int(rng.integers(3, 12))
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1.0 / length
        gray = cv2.filter2D(gray, -1, kernel)
    if rng.random() < 0.3:
        h, w = gray.shape
        f = rng.uniform(0.4, 0.8)
        small = cv2.resize(gray, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.5:
        gray = gray + rng.normal(0, rng.uniform(0.01, 0.05), gray.shape).astype(np.float32)
    out = (np.clip(gray, 0, 1) * 255).astype(np.uint8)
    if rng.random() < 0.5:
        out = cv2.cvtColor(_jpeg(cv2.cvtColor(out, cv2.COLOR_GRAY2RGB), int(rng.integers(20, 85))), cv2.COLOR_RGB2GRAY)
    return out


def contact_sheet(opts: SceneOptions, cols: int = 3, rows: int = 4) -> np.ndarray:
    """Grid of scenes with ground-truth boxes drawn, for visual inspection."""
    pools = discover_fonts(opts.font_dir)
    tiles = []
    for i in range(cols * rows):
        scene = make_scene(i, opts, pools)
        tile = cv2.cvtColor(scene.image, cv2.COLOR_GRAY2BGR)
        for x1, y1, x2, y2 in scene.boxes:
            cv2.rectangle(tile, (int(x1) - 1, int(y1) - 1), (int(x2) + 1, int(y2) + 1), (0, 255, 0), 1)
        tiles.append(tile)
    h, w = tiles[0].shape[:2]
    sheet = np.full((rows * (h + 4) + 4, cols * (w + 4) + 4, 3), 40, np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[4 + r * (h + 4):4 + r * (h + 4) + h, 4 + c * (w + 4):4 + c * (w + 4) + w] = tile
    return sheet



def write_frames(out_dir, count: int, opts: SceneOptions, start: int = 0) -> None:
    """Writes ``count`` frames as PNG plus ``labels.csv`` (image_path, plate_text, x1, y1, x2, y2) for ``emplaca bench``.

    Only frames with at least one plate are kept; ``plate_text`` and the box are those of the first plate."""
    import csv
    from pathlib import Path

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    pools = discover_fonts(opts.font_dir)
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "plate_text", "x1", "y1", "x2", "y2", "plates"])
        written, index = 0, start
        while written < count:
            scene = make_scene(index, opts, pools)
            index += 1
            if not scene.texts:
                continue
            rel = f"images/{written:06d}.png"
            cv2.imwrite(str(out / rel), scene.image)
            writer.writerow([rel, scene.texts[0], *[f"{v:.1f}" for v in scene.boxes[0]], len(scene.texts)])
            written += 1


def make_sequence(index: int, frames: int, opts: SceneOptions = SceneOptions(), pools: dict | None = None,
                  far: bool = False) -> list[Scene]:
    """One vehicle approaching the camera: the same plate in ``frames`` consecutive frames, growing and moving.

    Background, bumper context, font and day/night are fixed for the sequence; what changes per frame is the plate's
    size and position and its degradation (blur, noise, dirt, glare, geometry), as for a real vehicle on a gate camera."""
    from random import Random

    from .plates import random_spec

    pools = pools or discover_fonts(opts.font_dir)
    h, w = opts.height, opts.width
    seq_rng = np.random.default_rng([opts.seed, index, 11])
    spec = random_spec(Random(opts.seed * 7919 + index))
    night = seq_rng.random() < 0.3

    # Plate width in the first and last frame. ``far``: the vehicle stops short (a gate camera mounted high or wide), so the
    # plate never gets large and no single frame is good.
    w0, w1 = (seq_rng.uniform(30, 45), seq_rng.uniform(60, 100)) if far else (seq_rng.uniform(40, 70), seq_rng.uniform(150, 230))
    ph1 = w1 / 3.1
    x0 = seq_rng.uniform(0.15, 0.6) * (w - w1)
    y0 = seq_rng.uniform(0.2, 0.5) * (h - ph1)
    x1 = np.clip(x0 + seq_rng.uniform(-0.3, 0.3) * w, 2, w - w1 - 2)
    y1 = np.clip(y0 + seq_rng.uniform(0.0, 0.3) * h, 2, h - ph1 - 2)

    plate_augment = AugmentConfig(**{**_PLATE_AUGMENT.__dict__, "p_ir": 1.0 if night else 0.0})
    plate_opts = GenerateOptions(count=0, seed=opts.seed + 1, height=64, augment=plate_augment, font_dir=opts.font_dir)

    scenes = []
    for f in range(frames):
        t = f / max(frames - 1, 1)
        pw = int(round(w0 * (w1 / w0) ** t))
        x, y = int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t))
        canvas = _scene_background(h, w, np.random.default_rng([opts.seed, index, 13]), night)
        boxes: list = []
        texts: list = []
        sample = make_sample(index, plate_opts, pools, spec=spec, variation=f)
        _place_plate(canvas, boxes, texts, sample, np.random.default_rng([opts.seed, index, 17]), opts, night,
                     placement=(x, y, pw))
        scenes.append(Scene(_finish(canvas, np.random.default_rng([opts.seed, index, 19, f])),
                            np.asarray(boxes, np.float32).reshape(-1, 4), tuple(texts)))
    return scenes


def write_sequences(out_dir, count: int, frames: int, opts: SceneOptions, far: bool = False) -> None:
    """Writes ``count`` sequences as PNG frames plus ``labels.csv`` (image_path, plate_text, sequence, frame, x1, y1, x2, y2)
    for ``emplaca bench --tracks``."""
    import csv
    from pathlib import Path

    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    pools = discover_fonts(opts.font_dir)
    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "plate_text", "sequence", "frame", "x1", "y1", "x2", "y2"])
        for s in range(count):
            for k, scene in enumerate(make_sequence(s, frames, opts, pools, far)):
                rel = f"images/seq{s:04d}_{k:02d}.png"
                cv2.imwrite(str(out / rel), scene.image)
                writer.writerow([rel, scene.texts[0], s, k, *[f"{v:.1f}" for v in scene.boxes[0]]])
