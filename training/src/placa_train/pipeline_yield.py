"""How much a detector delivers inside the whole pipeline, on whole real frames, without hand-drawn boxes.

    python -m placa_train.pipeline_yield prepare data/real                       # hard-links the test frames into data/real/eval_frames_test
    emplaca read data/real/eval_frames_test --json --mask-header 1280:48 --models A > a.jsonl     # one run per detector
    emplaca read data/real/eval_frames_test --json --mask-header 1280:48 --models B > b.jsonl
    python -m placa_train.pipeline_yield compare data/real a.jsonl b.jsonl --names old new

The frames are the kept test frames. Each belongs to an event whose plate we know (the file name). Per frame the pipeline yields
a plate; the numbers:

  yield            frames where some box was read EXACTLY as the event's plate with probability >= 0.5. This is a floor: plates
                   not visible in that camera's frame count against it equally for every detector, so it is only meaningful to
                   COMPARE detectors run with the same recognizer on the same frames.
  boxes per frame  the burden of useless boxes (each one costs a crop and a recognizer call)
  confident reads  reads with p >= 0.9, and how many of them are the event's plate

Same recognizer + same frames + same header mask means a difference comes from the detector alone.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

CONFIDENT = 0.9
READ = 0.5


def prepare(dataset: Path, split: str = "test") -> Path:
    """Hard-link (or copy) the kept frames of ``split`` into one folder so the CLI can read them with a single argument."""
    out = dataset / f"eval_frames_{split}"
    out.mkdir(exist_ok=True)
    with (dataset / "split_frames.csv").open(encoding="utf-8", newline="") as f:
        names = [r["image_path"] for r in csv.DictReader(f) if r["split"] == split and r["kept"] == "1"]
    for name in names:
        target = out / Path(name).name
        if target.exists():
            continue
        try:
            os.link(dataset / name, target)
        except OSError:
            shutil.copy2(dataset / name, target)
    return out


EVAL_FIXES = "eval_label_fixes.csv"


def load_frames(dataset: Path, split: str = "test", fixed: bool = True) -> dict[str, dict]:
    """The kept frames of ``split`` by file name. For validation and test, the names a person reviewed (``eval_label_fixes.csv``,
    from ``placa_train.eval_review``) replace the file-name plate, and frames that turned out to show a vehicle of another split are
    left out; ``fixed=False`` returns the file names as they are."""
    with (dataset / "split_frames.csv").open(encoding="utf-8", newline="") as f:
        frames = {Path(r["image_path"]).name: r for r in csv.DictReader(f) if r["split"] == split and r["kept"] == "1"}
    path = dataset / EVAL_FIXES
    if not fixed or split not in ("val", "test") or not path.exists():
        return frames
    with path.open(encoding="utf-8", newline="") as f:
        fixes = {r["plate"]: r for r in csv.DictReader(f) if r["split"] == split}
    out = {}
    for name, r in frames.items():
        fix = fixes.get(r["plate"])
        if fix is None or fix["verdict"] in ("same", "unsure"):
            out[name] = r
        elif fix["verdict"] == "fixed":
            out[name] = {**r, "plate_hint": fix["plate_correct"], "plate_hint_original": r["plate_hint"]}
        # "other_split": the frame shows a vehicle of another split; it cannot measure anything here
    return out


def read_run(path: Path) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                out[Path(d["file"].replace("\\", "/")).name] = d["plates"]
    return out


def measure(frames: dict[str, dict], run: dict[str, list[dict]]) -> dict:
    scanned = [name for name in frames if name in run]
    yielded, per_camera = set(), defaultdict(lambda: [0, 0])
    boxes = confident = confident_right = with_box = 0
    for name in scanned:
        plates, hint = run[name], frames[name]["plate_hint"]
        boxes += len(plates)
        with_box += bool(plates)
        for p in plates:
            prob = p.get("probability") or 0.0
            if prob >= CONFIDENT:
                confident += 1
                confident_right += p.get("plate") == hint
        hit = any(p.get("plate") == hint and (p.get("probability") or 0.0) >= READ for p in plates)
        if hit:
            yielded.add(name)
        cam = frames[name]["camera"].split(".")[-1]
        per_camera[cam][0] += hit
        per_camera[cam][1] += 1
    n = max(len(scanned), 1)
    return {"frames": len(scanned), "yield": len(yielded) / n, "yielded": yielded, "boxes_per_frame": boxes / n,
            "frames_with_box": with_box / n, "confident_reads": confident, "confident_right": confident_right,
            "per_camera": {c: (a, b) for c, (a, b) in sorted(per_camera.items())}}


def compare(frames: dict[str, dict], runs: list[dict[str, list[dict]]], names: list[str]) -> str:
    results = [measure(frames, r) for r in runs]
    lines = [f"{'':<14}{'frames':>7}{'yield':>9}{'boxes/frame':>13}{'confident reads':>17}{'  of them = event plate':>25}"]
    for name, m in zip(names, results):
        right = f"{m['confident_right']}/{m['confident_reads']}" + (f" = {m['confident_right'] / m['confident_reads']:.1%}" if m["confident_reads"] else "")
        lines.append(f"{name:<14}{m['frames']:>7}{m['yield']:>9.1%}{m['boxes_per_frame']:>13.2f}{m['confident_reads']:>17}{right:>25}")
    lines.append("\nyield per camera:")
    for cam in results[0]["per_camera"]:
        lines.append(f"  .{cam:<4}" + "".join(f"  {n}: {m['per_camera'][cam][0]}/{m['per_camera'][cam][1]}" for n, m in zip(names, results)))
    if len(results) == 2:
        a, b = results[0]["yielded"], results[1]["yielded"]
        lines.append(f"\nframes only {names[0]} yields: {len(a - b)} | only {names[1]} yields: {len(b - a)} | both: {len(a & b)}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Compare detectors by what the whole pipeline yields on real frames.")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("prepare", help="link the test frames into one folder")
    a.add_argument("dataset", type=Path)
    a.add_argument("--split", default="test")
    c = sub.add_parser("compare", help="compare runs of `emplaca read --json`")
    c.add_argument("dataset", type=Path)
    c.add_argument("runs", type=Path, nargs="+")
    c.add_argument("--names", nargs="+", default=None)
    c.add_argument("--split", default="test")
    args = p.parse_args()
    if args.command == "prepare":
        print(f"{len(list(prepare(args.dataset, args.split).iterdir()))} frames -> {args.dataset / f'eval_frames_{args.split}'}")
    else:
        names = args.names or [r.stem for r in args.runs]
        print(compare(load_frames(args.dataset, args.split), [read_run(r) for r in args.runs], names))


if __name__ == "__main__":
    main()
