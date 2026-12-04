"""Metadata of the real captures, taken from the partner system's file names (``PLATE_HHMMSS_CAMERAIP.jpg`` inside ``DAY.zip``).

    python -m placa_train.realmeta data/real            # writes data/real/meta.csv

The plate in the name is what the partner's system read for the *event* (a vehicle passing), saved with one snapshot per camera.
It is a hint, not ground truth: the system can misread, and a snapshot from another camera may not even show the plate. Use
``plate_hint`` to find candidates and to measure agreement with our models, and verify by eye before treating it as a label.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

NAME = re.compile(r"^(?P<hint>.*)_(?P<time>\d{6})_(?P<camera>\d+\.\d+\.\d+\.\d+)\.(?:jpe?g|png)$", re.IGNORECASE)
LEGACY = re.compile(r"^[A-Z]{3}[0-9]{4}$")
MERCOSUL = re.compile(r"^[A-Z]{3}[0-9][A-Z][0-9]{2}$")

META_COLUMNS = ["image_path", "day", "time", "camera", "plate_hint", "hint_format", "width", "height"]


def hint_format(hint: str) -> str:
    """'mercosul', 'legacy' or 'invalid' (partial reads, "Sem Placa", ...)."""
    if MERCOSUL.match(hint):
        return "mercosul"
    return "legacy" if LEGACY.match(hint) else "invalid"


def parse_name(inner_path: str) -> tuple[str, str, str] | None:
    """``"ABC1D23_181247_192.168.0.14.jpg"`` -> ``("ABC1D23", "18:12:47", "192.168.0.14")``; None if it does not fit."""
    m = NAME.match(Path(inner_path.replace("\\", "/")).name)
    if m is None:
        return None
    t = m["time"]
    return m["hint"], f"{t[:2]}:{t[2:4]}:{t[4:]}", m["camera"]


def day_of(source: str) -> str:
    """``"2026-09-22.zip"`` or ``"2026-09-22.zip!inner.zip"`` -> ``"2026-09-22"``."""
    return Path(source.split("!")[0]).stem


def build(manifest: Path, out: Path) -> dict[str, int]:
    rows, skipped = [], 0
    with manifest.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            parsed = parse_name(r["inner_path"]) if r["inner_path"] else None
            if parsed is None:
                skipped += 1
                continue
            hint, time, camera = parsed
            rows.append([r["image_path"], day_of(r["source"]), time, camera, hint, hint_format(hint), r["width"], r["height"]])
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(META_COLUMNS)
        writer.writerows(rows)
    return {"rows": len(rows), "skipped": skipped}


def main() -> None:
    p = argparse.ArgumentParser(description="Extract day, time, camera and plate hint from the real captures' file names.")
    p.add_argument("dataset", type=Path, help="folder written by placa_train.ingest (needs manifest.csv with the origin kept)")
    args = p.parse_args()
    counts = build(args.dataset / "manifest.csv", args.dataset / "meta.csv")
    print(f"{counts['rows']} rows -> {args.dataset / 'meta.csv'} ({counts['skipped']} names did not fit)")


if __name__ == "__main__":
    main()
