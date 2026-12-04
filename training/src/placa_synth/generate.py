"""Dataset generation: renders + augments plates in parallel and writes images and a labels CSV."""

from __future__ import annotations

import csv
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .augment import CLEAN, AugmentConfig, augment, resize_to_height
from .fonts import discover_fonts
from .plates import PlateSpec, SpecWeights, random_spec
from .render import NEUTRAL_STYLE, render_plate

RENDER_OVERSAMPLE = 2.5
REFERENCE_PLATE_HEIGHT_MM = 130  # car plate height

LABEL_COLUMNS = ["image_path", "plate_text", "format", "layout", "category", "ir", "font"]


@dataclass(frozen=True)
class GenerateOptions:
    count: int
    seed: int = 0
    height: int = 64
    width: int | None = None  # None keeps the aspect ratio
    weights: SpecWeights = SpecWeights()
    augment: AugmentConfig = AugmentConfig()
    font_dir: Path | None = None
    neutral_style: bool = False  # plain font rendering, no per-plate typographic variation (for ablations)


@dataclass(frozen=True)
class Sample:
    image: np.ndarray  # RGB uint8
    spec: PlateSpec
    ir: bool
    font: str


def make_sample(index: int, opts: GenerateOptions, pools: dict | None = None, *, spec: PlateSpec | None = None,
                variation: int | None = None) -> Sample:
    """Deterministic: the same (seed, index) always yields the same sample.

    ``spec`` fixes the plate text/format; ``variation`` re-draws only the augmentation (dirt, blur, noise, geometry...)
    while font and typographic style stay those of ``index``: the same physical plate seen in another frame."""
    pools = pools or discover_fonts(opts.font_dir)
    py_rng = random.Random(opts.seed * 1_000_003 + index)
    np_rng = np.random.default_rng([opts.seed, index] if variation is None else [opts.seed, index, variation])

    if spec is None:
        spec = random_spec(py_rng, opts.weights)
    font = py_rng.choice(pools[spec.fmt])
    # Render at ~2.5x the output height: enough detail to survive resampling without paying
    # for full-resolution augmentation (the per-pixel ops dominate generation time).
    px_per_mm = max(0.5, RENDER_OVERSAMPLE * opts.height / REFERENCE_PLATE_HEIGHT_MM)
    plate = render_plate(spec, font, py_rng, px_per_mm=px_per_mm, style=NEUTRAL_STYLE if opts.neutral_style else None)
    result = augment(plate, np_rng, opts.augment)
    image = resize_to_height(result.image, opts.height, opts.width)
    return Sample(image, spec, result.ir, Path(font).name)


def _worker(args: tuple[int, int, GenerateOptions, str]) -> list[list[str]]:
    start, stop, opts, out_dir = args
    pools = discover_fonts(opts.font_dir)
    images_dir = Path(out_dir) / "images"
    rows = []
    for i in range(start, stop):
        sample = make_sample(i, opts, pools)
        rel = f"images/{i:07d}.png"
        cv2.imwrite(str(images_dir / f"{i:07d}.png"), cv2.cvtColor(sample.image, cv2.COLOR_RGB2BGR))
        s = sample.spec
        rows.append([rel, s.text, s.fmt.value, s.layout.value, s.category.value, str(int(sample.ir)), sample.font])
    return rows


def generate(out_dir: Path, opts: GenerateOptions, workers: int = 1, chunk: int = 500) -> Path:
    """Writes ``out_dir/images/*.png`` and ``out_dir/labels.csv``. Returns the CSV path."""
    discover_fonts(opts.font_dir)  # fail fast before spawning workers
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    jobs = [(s, min(s + chunk, opts.count), opts, str(out_dir)) for s in range(0, opts.count, chunk)]

    if workers <= 1:
        results = map(_worker, jobs)
        rows = [row for batch in results for row in batch]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = [row for batch in pool.map(_worker, jobs) for row in batch]

    labels = out_dir / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(LABEL_COLUMNS)
        writer.writerows(rows)
    return labels


def contact_sheet(opts: GenerateOptions, cols: int = 6, rows: int = 8, clean_pairs: bool = False) -> np.ndarray:
    """Grid of samples for visual inspection. With ``clean_pairs`` each augmented sample is
    shown next to its clean rendering."""
    pools = discover_fonts(opts.font_dir)
    cell_h = opts.height
    tiles = []
    for i in range(cols * rows):
        sample = make_sample(i, opts, pools)
        tile = sample.image
        if clean_pairs:
            clean = make_sample(i, GenerateOptions(**{**opts.__dict__, "augment": CLEAN}), pools).image
            tile = np.hstack([resize_to_height(clean, cell_h), np.full((cell_h, 4, 3), 255, np.uint8), tile])
        tiles.append(tile)

    cell_w = max(t.shape[1] for t in tiles)
    pad = 6
    sheet = np.full((rows * (cell_h + pad) + pad, cols * (cell_w + pad) + pad, 3), 40, np.uint8)
    for k, tile in enumerate(tiles):
        r, c = divmod(k, cols)
        y, x = pad + r * (cell_h + pad), pad + c * (cell_w + pad)
        sheet[y:y + tile.shape[0], x:x + tile.shape[1]] = tile
    return sheet
