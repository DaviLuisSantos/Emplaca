"""Cut plate crops out of the real captures using the detections of the shipped pipeline, and summarize how it did.

    emplaca read data/real/images --json --models models > data/real/detections.jsonl
    python -m placa_train.realmeta data/real
    python -m placa_train.crops data/real

Writes ``data/real/crops/crop_000001.png...`` and ``data/real/crops.csv`` with, per crop: where it came from (image, day, camera),
the plate hint from the file name, the detector box and score, and what the recognizer + syntactic decoder read.

The crops use the same margin as ``PlatePipeline`` (8% of the box on each side), so they are what the recognizer saw. They only
exist where our detector found a plate: the set is biased toward plates that are easy to find. Use the full frames to evaluate
the whole pipeline; use the crops for the recognizer.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

CROP_MARGIN = 0.08  # PlatePipelineOptions.CropMargin

CROP_COLUMNS = ["crop_path", "image_path", "day", "camera", "plate_hint", "hint_format", "det_conf", "x", "y", "w", "h",
                "crop_w", "crop_h", "pred_plate", "pred_prob", "status", "matches_hint"]


def crop_box(x: float, y: float, w: float, h: float, width: int, height: int, margin: float = CROP_MARGIN) -> tuple[int, int, int, int] | None:
    """Same rounding as ``GrayImageCrop.TryCrop``: grow by the margin, round outwards, clamp to the frame."""
    left = max(math.floor(x - w * margin), 0)
    top = max(math.floor(y - h * margin), 0)
    right = min(math.ceil(x + w + w * margin), width)
    bottom = min(math.ceil(y + h + h * margin), height)
    return (left, top, right, bottom) if right > left and bottom > top else None


def read_detections(path: Path) -> dict[str, list[dict]]:
    """``emplaca read --json`` output -> {image file name: plates}."""
    result: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                result[Path(d["file"].replace("\\", "/")).name] = d["plates"]
    return result


def extract(dataset: Path, detections: Path | None = None, margin: float = CROP_MARGIN) -> dict:
    detections = detections or dataset / "detections.jsonl"
    found = read_detections(detections)
    with (dataset / "meta.csv").open(encoding="utf-8", newline="") as f:
        meta = {Path(r["image_path"]).name: r for r in csv.DictReader(f)}

    out_dir = dataset / "crops"
    out_dir.mkdir(exist_ok=True)
    rows, frames_with = [], Counter()
    frames_per_camera = Counter(r["camera"] for r in meta.values())
    for name, plates in sorted(found.items()):
        row = meta.get(name)
        if row is None:
            continue
        if not plates:
            continue
        frames_with[row["camera"]] += 1
        with Image.open(dataset / row["image_path"]) as image:
            image = image.convert("RGB")
            for p in plates:
                b = p["box"]
                box = crop_box(b["x"], b["y"], b["width"], b["height"], image.width, image.height, margin)
                if box is None:
                    continue
                crop_name = f"crop_{len(rows) + 1:06d}.png"
                crop = image.crop(box)
                crop.save(out_dir / crop_name, format="PNG", compress_level=3)
                plate = p.get("plate") or ""
                rows.append([f"crops/{crop_name}", row["image_path"], row["day"], row["camera"], row["plate_hint"],
                             row["hint_format"], f"{p['detection']:.3f}", f"{b['x']:.1f}", f"{b['y']:.1f}", f"{b['width']:.1f}",
                             f"{b['height']:.1f}", crop.width, crop.height, plate, f"{p.get('probability') or 0:.4f}",
                             p["status"], int(plate == row["plate_hint"] and plate != "")])

    with (dataset / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(CROP_COLUMNS)
        writer.writerows(rows)
    return {"frames": len(meta), "frames_scanned": len(found), "rows": rows,
            "frames_with_plate": dict(frames_with), "frames_per_camera": dict(frames_per_camera)}


def summarize(result: dict) -> str:
    rows = [dict(zip(CROP_COLUMNS, r)) for r in result["rows"]]
    lines = [f"frames scanned: {result['frames_scanned']} | crops: {len(rows)}"]
    lines.append("frames with at least one detection, by camera:")
    for cam in sorted(result["frames_per_camera"]):
        n, d = result["frames_per_camera"][cam], result["frames_with_plate"].get(cam, 0)
        lines.append(f"  {cam:>14}  {d:>5}/{n:<5} {d / n:6.1%}")
    total_with = sum(result["frames_with_plate"].values())
    lines.append(f"  {'all':>14}  {total_with:>5}/{result['frames_scanned']:<5} {total_with / max(result['frames_scanned'], 1):6.1%}")

    valid = [r for r in rows if r["hint_format"] != "invalid" and r["status"] == "Success"]
    if valid:
        agree = sum(int(r["matches_hint"]) for r in valid)
        lines.append(f"reading == file-name plate, among read crops with a valid-looking hint: {agree}/{len(valid)} = {agree / len(valid):.1%}")
        buckets = defaultdict(lambda: [0, 0])
        for r in valid:
            p = float(r["pred_prob"])
            key = "p>=0.9" if p >= 0.9 else "0.5<=p<0.9" if p >= 0.5 else "p<0.5"
            buckets[key][0] += int(r["matches_hint"])
            buckets[key][1] += 1
        for key in ("p>=0.9", "0.5<=p<0.9", "p<0.5"):
            if key in buckets:
                a, n = buckets[key]
                lines.append(f"  {key:>10}: {a}/{n} = {a / n:.1%}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Cut plate crops from the real captures and summarize detection/reading.")
    p.add_argument("dataset", type=Path, help="folder written by placa_train.ingest (with meta.csv and detections.jsonl)")
    p.add_argument("--detections", type=Path, default=None)
    args = p.parse_args()
    print(summarize(extract(args.dataset, args.detections)))


if __name__ == "__main__":
    main()
