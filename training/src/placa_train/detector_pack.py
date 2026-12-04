"""Pre-generate detector scenes: ``python -m placa_train.detector_pack --out data/scenes --count 20000``.

Shards ``shard_XXXX.npz``: images uint8 [N, 320, 512]; boxes float32 [N, 4, 4] (x1,y1,x2,y2, zero padded); counts uint8 [N]
(also stored as ``labels`` so the generic ``pack.count_samples`` / ``pack.is_complete`` work on these directories).
Scene ``i`` depends only on (seed, i), so output is identical for any worker count.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from placa_synth.fonts import discover_fonts
from placa_synth.scene import MAX_PLATES, SCENE_HEIGHT, SCENE_WIDTH, SceneOptions, make_scene

from .pack import MARKER

SHARD_SIZE = 1_000


def _write_shard(args: tuple[int, int, int, SceneOptions, str]) -> int:
    shard, start, stop, opts, out_dir = args
    pools = discover_fonts(opts.font_dir)
    n = stop - start
    images = np.empty((n, SCENE_HEIGHT, SCENE_WIDTH), np.uint8)
    boxes = np.zeros((n, MAX_PLATES, 4), np.float32)
    counts = np.zeros(n, np.uint8)
    for k, i in enumerate(range(start, stop)):
        scene = make_scene(i, opts, pools)
        images[k] = scene.image
        boxes[k, : len(scene.boxes)] = scene.boxes
        counts[k] = len(scene.boxes)
    np.savez(Path(out_dir) / f"shard_{shard:04d}.npz", images=images, boxes=boxes, counts=counts, labels=counts)
    return n


def pack_scenes(out_dir: Path, count: int, seed: int = 0, workers: int = 1) -> None:
    opts = SceneOptions(seed=seed)
    discover_fonts(opts.font_dir)  # fail fast
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in [*out_dir.glob("shard_*.npz"), out_dir / MARKER]:
        stale.unlink(missing_ok=True)
    size = max(1, min(SHARD_SIZE, -(-count // workers)))
    jobs = [(n, s, min(s + size, count), opts, str(out_dir)) for n, s in enumerate(range(0, count, size))]
    print(f"generating {count} scenes with {workers} workers -> {out_dir}", flush=True)
    done, started = 0, time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for n in pool.map(_write_shard, jobs):
            done += n
            print(f"{done}/{count} ({done / (time.perf_counter() - started):.1f}/s)", flush=True)
    (out_dir / MARKER).write_text(json.dumps({"count": count, "seed": seed}), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-generate detector training scenes.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()
    pack_scenes(args.out, args.count, args.seed, args.workers)


if __name__ == "__main__":
    main()
