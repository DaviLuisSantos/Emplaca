"""Train / validation / test split of the real captures, by vehicle (plate), never by image.

    python -m placa_train.split data/real

Why by plate: the same vehicle appears in many frames and cameras (one plate has 600+ images). A random split by image would put
near-identical pictures of one plate on both sides, and every accuracy measured on the test side would be inflated. A legacy plate
and its Mercosul conversion (ABC1234 / ABC1C34) are the same registration, so they share a split.

Assignment is a hash of (seed, plate), so it is stable: new images of a known plate always land where the old ones are, and a
``split_lock.json`` pins the assignment of every plate already seen, so changing the fractions later can never move a plate that
was already in the test set. The test set is frozen: it is only for measuring, never for training or for tuning anything.

Frames and crops are split on the same plate assignment. Only images whose file name holds a valid-looking plate are labeled;
the rest (partial reads, "Sem Placa") are left out. Per plate, at most ``cap_train`` images stay in training and ``cap_eval`` in
validation/test (chosen by hash, so deterministically), so no single vehicle dominates a mean.

Outputs (in the dataset folder): ``split_frames.csv``, ``split_crops.csv``, ``split_lock.json``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from placa_synth.plates import to_mercosul

SPLITS = ("train", "val", "test")

# Some cameras burn "DATE TIME PLATE Pixels:N" into the top of the frame. Which ones depends on the INSTALLATION, not only on the
# resolution: at the first site only the 1280x720 cameras do it, and one of its 1920x1080 cameras sees plates in its top rows;
# the second site writes it at every width. So each dataset declares its header in ``header.json`` ({"1280": 48, "1920": 64}:
# frame width -> rows of text); without the file the first site's rule applies. ``split`` copies the rows into every frame
# (column ``header_rows``) and everything downstream reads them from there. A crop that starts inside the header shows the
# answer, so it is never used. CLI equivalent, per dataset: --mask-header 1280:48 (site A), 1280:48,1920:64,2880:100 (site B).
DEFAULT_HEADER_ROWS = {1280: 48}
HEADER_FILE = "header.json"
DEFAULT_FRACTIONS = (0.70, 0.10, 0.20)
LOCK_NAME = "split_lock.json"


def canonical(hint: str) -> str | None:
    """The Mercosul spelling of the registration, or None when the file name does not hold a valid plate."""
    try:
        return to_mercosul(hint)
    except ValueError:
        return None


def _unit(*parts: object) -> float:
    """A stable number in [0, 1) from the parts."""
    digest = hashlib.sha256(":".join(str(p) for p in parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def header_rows_by_width(dataset: Path) -> dict[int, int]:
    """The dataset's burned-in header, frame width -> rows (``header.json``; the first site's rule when absent)."""
    path = dataset / HEADER_FILE
    if not path.exists():
        return dict(DEFAULT_HEADER_ROWS)
    return {int(width): int(rows) for width, rows in json.loads(path.read_text(encoding="utf-8")).items()}


def frame_header_rows(frame: dict) -> int:
    """Rows of header text at the top of this frame (a ``split_frames.csv`` row; older tables fall back to the default rule)."""
    if frame.get("header_rows") not in (None, ""):
        return int(frame["header_rows"])
    return DEFAULT_HEADER_ROWS.get(int(frame["width"]), 0)


def header_overlap(header_rows: int, crop_top: float) -> bool:
    """True when a box starting at ``crop_top`` (pixels from the frame's top) reaches into ``header_rows`` rows of header text."""
    return crop_top < header_rows


def assign(plate: str, seed: int, fractions: tuple[float, float, float]) -> str:
    u = _unit(seed, plate)
    if u < fractions[0]:
        return "train"
    return "val" if u < fractions[0] + fractions[1] else "test"


def _cap(rows: list[dict], key: str, limit: int, seed: int) -> set[str]:
    """Paths that stay after keeping at most ``limit`` per plate, preferring a stable pseudo-random subset."""
    by_plate: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_plate[r["plate"]].append(r)
    kept: set[str] = set()
    for items in by_plate.values():
        items.sort(key=lambda r: _unit(seed, "cap", r[key]))
        kept.update(r[key] for r in items[:limit])
    return kept


def build_split(dataset: Path, seed: int = 2026, fractions: tuple[float, float, float] = DEFAULT_FRACTIONS,
                cap_train: int = 40, cap_eval: int = 10) -> dict:
    if abs(sum(fractions) - 1.0) > 1e-9 or min(fractions) <= 0:
        raise ValueError("fractions must be positive and sum to 1")

    with (dataset / "meta.csv").open(encoding="utf-8", newline="") as f:
        meta = list(csv.DictReader(f))
    frames = []
    for r in meta:
        plate = canonical(r["plate_hint"]) if r["hint_format"] != "invalid" else None
        if plate:
            frames.append({**r, "plate": plate})
    plate_of_frame = {r["image_path"]: r["plate"] for r in frames}
    by_width = header_rows_by_width(dataset)
    header_of_frame = {r["image_path"]: by_width.get(int(r["width"]), 0) for r in frames}

    lock_path = dataset / LOCK_NAME
    locked: dict[str, str] = json.loads(lock_path.read_text(encoding="utf-8"))["assignments"] if lock_path.exists() else {}
    plates = sorted({r["plate"] for r in frames} | set(locked))
    assignment = {p: locked.get(p) or assign(p, seed, fractions) for p in plates}

    crops_path = dataset / "crops.csv"
    crops = []
    if crops_path.exists():
        with crops_path.open(encoding="utf-8", newline="") as f:
            crops = [{**r, "plate": plate_of_frame[r["image_path"]],
                      "header": int(header_overlap(header_of_frame[r["image_path"]], float(r["y"])))}
                     for r in csv.DictReader(f) if r["image_path"] in plate_of_frame]

    def limited(rows: list[dict], key: str) -> set[str]:
        keep: set[str] = set()
        for name, limit in (("train", cap_train), ("val", cap_eval), ("test", cap_eval)):
            keep |= _cap([r for r in rows if assignment[r["plate"]] == name], key, limit, seed)
        return keep

    # vehicles a person found to be a validation/test vehicle under a wrong name (plate_review): out of every split
    leaked = set()
    if (dataset / "label_fixes.csv").exists():
        with (dataset / "label_fixes.csv").open(encoding="utf-8", newline="") as f:
            leaked = {r["plate"] for r in csv.DictReader(f) if r["verdict"] == "other_split"}
    keep_frames = limited([r for r in frames if r["plate"] not in leaked], "image_path")
    keep_crops = limited([r for r in crops if not r["header"] and r["plate"] not in leaked], "crop_path")

    frame_columns = ["image_path", "plate", "split", "kept", "camera", "day", "time", "plate_hint", "hint_format", "width", "height",
                     "header_rows"]
    with (dataset / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(frame_columns)
        for r in frames:
            w.writerow([r["image_path"], r["plate"], assignment[r["plate"]], int(r["image_path"] in keep_frames), r["camera"],
                        r["day"], r["time"], r["plate_hint"], r["hint_format"], r["width"], r["height"], header_of_frame[r["image_path"]]])
    crop_columns = ["crop_path", "image_path", "plate", "split", "kept", "header_overlap", "camera", "day", "plate_hint", "det_conf",
                    "w", "h", "pred_plate", "pred_prob", "matches_hint"]
    with (dataset / "split_crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(crop_columns)
        for r in crops:
            w.writerow([r["crop_path"], r["image_path"], r["plate"], assignment[r["plate"]], int(r["crop_path"] in keep_crops),
                        r["header"], r["camera"], r["day"], r["plate_hint"], r["det_conf"], r["w"], r["h"], r["pred_plate"], r["pred_prob"],
                        r["matches_hint"]])

    lock_path.write_text(json.dumps({
        "seed": seed, "fractions": fractions, "cap_train": cap_train, "cap_eval": cap_eval,
        "assignments": assignment,
        "test_plates_sha256": hashlib.sha256("\n".join(p for p in plates if assignment[p] == "test").encode()).hexdigest(),
    }, indent=1, sort_keys=True), encoding="utf-8")

    return {"assignment": assignment, "frames": frames, "crops": crops, "keep_frames": keep_frames, "keep_crops": keep_crops,
            "dropped_frames": len(meta) - len(frames)}


def report(result: dict) -> str:
    assignment, frames, crops = result["assignment"], result["frames"], result["crops"]
    lines = [f"labeled frames {len(frames)} (left out: {result['dropped_frames']} with no valid plate in the name) | "
             f"crops {len(crops)} | plates {len(assignment)}"]
    lines.append(f"{'split':<6}{'plates':>8}{'frames':>9}{'kept':>7}{'crops':>8}{'kept':>7}   frames per camera (kept)")
    for name in SPLITS:
        pf = [r for r in frames if assignment[r["plate"]] == name]
        pc = [r for r in crops if assignment[r["plate"]] == name]
        kf = [r for r in pf if r["image_path"] in result["keep_frames"]]
        kc = [r for r in pc if r["crop_path"] in result["keep_crops"]]
        cams = Counter(r["camera"].split(".")[-1] for r in kf)
        lines.append(f"{name:<6}{sum(1 for p in assignment.values() if p == name):>8}{len(pf):>9}{len(kf):>7}{len(pc):>8}{len(kc):>7}   "
                     + " ".join(f"{c}:{n}" for c, n in sorted(cams.items())))
    lines.append(f"crops that start inside the burned-in header text (never used): {sum(r['header'] for r in crops)}")
    per_plate = Counter(r["plate"] for r in frames)
    top = per_plate.most_common(3)
    lines.append("most frequent plates (before the cap): " + ", ".join(f"{p} {n}" for p, n in top))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Split the real captures by plate into train/val/test.")
    p.add_argument("dataset", type=Path, help="folder with meta.csv (placa_train.realmeta) and, for crops, crops.csv")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--fractions", type=float, nargs=3, default=DEFAULT_FRACTIONS, metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--cap-train", type=int, default=40, help="max kept images per plate in train")
    p.add_argument("--cap-eval", type=int, default=10, help="max kept images per plate in val and test")
    args = p.parse_args()
    print(report(build_split(args.dataset, args.seed, tuple(args.fractions), args.cap_train, args.cap_eval)))


if __name__ == "__main__":
    main()
