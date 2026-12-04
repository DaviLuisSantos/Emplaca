"""Pre-generate a compact training set: ``python -m placa_train.pack --out data/packed --count 300000``.

Meant for machines with few CPU cores next to a GPU (Kaggle/Colab): generate once, then train many
epochs straight from memory. Each shard is ``shard_XXXX.npz`` with
  images: uint8 [N, 64, 192]   grayscale, already augmented and resized to the model input
  labels: uint8 [N, 7]         symbol indices in ALPHABET order
Sample ``i`` depends only on (seed, i), so output is identical for any worker count.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from placa_synth.fonts import discover_fonts
from placa_synth.generate import GenerateOptions, make_sample
from placa_synth.plates import SpecWeights

from .data import encode
from .model import IMAGE_HEIGHT, IMAGE_WIDTH

SHARD_SIZE = 2_500  # small enough that every worker reports progress every ~1-2 minutes
MARKER = "complete.json"


def _write_shard(args: tuple[int, int, int, GenerateOptions, str]) -> int:
    shard, start, stop, opts, out_dir = args
    pools = discover_fonts(opts.font_dir)
    images = np.empty((stop - start, IMAGE_HEIGHT, IMAGE_WIDTH), np.uint8)
    labels = np.empty((stop - start, 7), np.uint8)
    for k, i in enumerate(range(start, stop)):
        sample = make_sample(i, opts, pools)
        images[k] = cv2.cvtColor(sample.image, cv2.COLOR_RGB2GRAY)
        labels[k] = encode(sample.spec.text)
    np.savez(Path(out_dir) / f"shard_{shard:04d}.npz", images=images, labels=labels)
    return stop - start


def count_samples(out_dir: Path) -> int:
    """Number of samples stored in the shards of ``out_dir`` (reads only the label arrays)."""
    total = 0
    for shard in sorted(Path(out_dir).glob("shard_*.npz")):
        with np.load(shard) as z:
            total += z["labels"].shape[0]
    return total


def is_complete(out_dir: Path, count: int) -> bool:
    """True if ``out_dir`` holds a finished pack with at least ``count`` samples.

    Packs written by this module carry a marker; packs from older versions have none, so their shards are counted.
    (``pack`` removes the marker first, so an interrupted run never looks complete through the marker.)
    """
    marker = Path(out_dir) / MARKER
    if marker.is_file():
        return json.loads(marker.read_text(encoding="utf-8")).get("count", 0) >= count
    return count_samples(out_dir) >= count


def pack(out_dir: Path, count: int, seed: int = 0, workers: int = 1, font_dir: Path | None = None,
         neutral_style: bool = False, confusable: float = 0.0) -> None:
    discover_fonts(font_dir)  # fail fast
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in [*out_dir.glob("shard_*.npz"), out_dir / MARKER]:  # a re-run never mixes old and new data
        stale.unlink(missing_ok=True)

    opts = GenerateOptions(count=count, seed=seed, height=IMAGE_HEIGHT, width=IMAGE_WIDTH,
                           font_dir=font_dir, neutral_style=neutral_style,
                           weights=SpecWeights(confusable=confusable))
    # Sample i depends only on (seed, i), so the shard size never changes the data; use small shards so that
    # all workers are busy even for small counts and progress is reported often.
    size = max(1, min(SHARD_SIZE, -(-count // workers)))
    jobs = [(n, s, min(s + size, count), opts, str(out_dir)) for n, s in enumerate(range(0, count, size))]
    print(f"generating {count} samples with {workers} workers -> {out_dir}", flush=True)

    done, started = 0, time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n in pool.map(_write_shard, jobs):
            done += n
            rate = done / (time.perf_counter() - started)
            print(f"{done}/{count} ({rate:.0f}/s)", flush=True)
    (out_dir / MARKER).write_text(json.dumps({"count": count, "seed": seed, "neutral_style": neutral_style, "confusable": confusable}), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-generate a packed training set.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--font-dir", type=Path, default=None)
    p.add_argument("--neutral-style", action="store_true", help="no per-plate typographic variation")
    p.add_argument("--confusable", type=float, default=0.0,
                   help="per-position probability of an easily confused symbol (T/I/1/7, Q/O/K/D/0, ...)")
    args = p.parse_args()
    pack(args.out, args.count, args.seed, args.workers, args.font_dir, args.neutral_style, args.confusable)


if __name__ == "__main__":
    main()
