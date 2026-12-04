"""Merge several real-capture datasets (one per installation or batch) into one, for training on all of them.

    python -m placa_train.combine data/combined a=data/real a2=data/sites/a2 b=data/sites/b

Each source is a folder written by ingest/realmeta/crops/split. Image and crop files are hard-linked (copied if links are not
possible) under a name prefixed with the source key, ``images/b_img_000001.jpg``, because every source numbers its files from 1 and
several tools identify a frame by its file name. The tables (``meta.csv``, ``split_frames.csv``, ``crops.csv``, ``split_crops.csv``,
and ``verified_test.csv`` and ``label_fixes.csv`` when present) are concatenated with their paths rewritten, and every camera
becomes ``key:address`` (two installations can use the same private addresses). Splits are taken as they are: each source was split by plate with the
same seed, so a vehicle seen at two places is on the same side in both.

The output is a training input, not a source of truth: rebuild it whenever a source changes.
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
from pathlib import Path

TABLES = ("meta.csv", "split_frames.csv", "crops.csv", "split_crops.csv", "verified_test.csv", "label_fixes.csv")
PATH_COLUMNS = ("image_path", "crop_path")


def renamed(path: str, key: str) -> str:
    """``images/img_000001.jpg`` -> ``images/b_img_000001.jpg``."""
    p = Path(path)
    return (p.parent / f"{key}_{p.name}").as_posix()


def _link(source: Path, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def combine(out: Path, sources: dict[str, Path]) -> dict[str, dict[str, int]]:
    """Writes the merged dataset to ``out``; returns rows per table and source."""
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, dict[str, int]] = {}
    for table in TABLES:
        columns, rows = None, []
        for key, root in sources.items():
            path = root / table
            if not path.exists():
                continue
            with path.open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                if columns is None:
                    columns = reader.fieldnames
                elif reader.fieldnames != columns:
                    raise ValueError(f"{path}: columns differ from the other sources")
                n = 0
                for r in reader:
                    for col in PATH_COLUMNS:
                        if r.get(col):
                            new = renamed(r[col], key)
                            _link(root / r[col], out / new)
                            r[col] = new
                    if "camera" in r:
                        r["camera"] = f"{key}:{r['camera']}"
                    rows.append(r)
                    n += 1
                counts.setdefault(table, {})[key] = n
        if columns is None:
            continue
        with (out / table).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return counts


def main() -> None:
    p = argparse.ArgumentParser(description="Merge real-capture datasets (hard links, prefixed names) for training on all of them.")
    p.add_argument("out", type=Path)
    p.add_argument("sources", nargs="+", metavar="KEY=FOLDER", help="e.g. a=data/real b=data/sites/b (keys become file-name prefixes)")
    args = p.parse_args()
    sources = {}
    for item in args.sources:
        key, sep, folder = item.partition("=")
        if not sep or not key.isidentifier() or key in sources:
            p.error(f"expected a unique KEY=FOLDER, got '{item}'")
        sources[key] = Path(folder)
    for table, per in combine(args.out, sources).items():
        print(f"{table:<20}" + "  ".join(f"{k}: {n}" for k, n in per.items()))


if __name__ == "__main__":
    main()
