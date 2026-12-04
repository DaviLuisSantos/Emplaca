"""Group the real captures into events (one vehicle passing) for ``emplaca bench --tracks --group``.

    python -m placa_train.events data/real --split test            # writes data/real/events_test.csv

The partner's system saves one snapshot per camera when a vehicle triggers it, and sometimes several per camera a few seconds
apart. All of them carry the plate it read, so frames with the same name on the same day, with no gap longer than ``--gap`` seconds
between consecutive ones, are one event. Within an event frames are ordered by time, then by camera.

Association here uses the plate NAME, i.e. it is given, not measured. In a deployment the association across cameras has to come from
a trigger (a loop sensor, the same barrier cycle) or from time proximity; the numbers from this file say how much fusing the readings
of an event helps IF the frames are known to show one vehicle. Names are the partner system's reading (about 6% are wrong), which
counts against every method equally.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

DEFAULT_GAP_SECONDS = 120


def seconds(clock: str) -> int:
    h, m, s = (int(x) for x in clock.split(":"))
    return h * 3600 + m * 60 + s


def group(frames: list[dict], gap: int = DEFAULT_GAP_SECONDS) -> list[list[dict]]:
    by_name: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in frames:
        by_name[(r["day"], r["plate_hint"])].append(r)
    events = []
    for items in by_name.values():
        items.sort(key=lambda r: (seconds(r["time"]), r["camera"]))
        current = [items[0]]
        for r in items[1:]:
            if seconds(r["time"]) - seconds(current[-1]["time"]) > gap:
                events.append(current)
                current = [r]
            else:
                current.append(r)
        events.append(current)
    events.sort(key=lambda e: (e[0]["day"], seconds(e[0]["time"]), e[0]["plate_hint"]))
    return events


def build(dataset: Path, split: str = "test", gap: int = DEFAULT_GAP_SECONDS, min_frames: int = 2) -> dict:
    with (dataset / "split_frames.csv").open(encoding="utf-8", newline="") as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == split]
    events = [e for e in group(frames, gap) if len(e) >= min_frames]
    out = dataset / f"events_{split}.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "plate_text", "sequence", "frame", "camera", "time"])
        for i, event in enumerate(events):
            for k, r in enumerate(event):
                w.writerow([r["image_path"], r["plate_hint"], i, k, r["camera"], r["time"]])
    return {"events": len(events), "frames": sum(len(e) for e in events), "plates": len({e[0]["plate"] for e in events}), "path": out}


def main() -> None:
    p = argparse.ArgumentParser(description="Group captures into events for the multi-frame benchmark.")
    p.add_argument("dataset", type=Path)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--gap", type=int, default=DEFAULT_GAP_SECONDS, help="seconds between consecutive frames of one event")
    p.add_argument("--min-frames", type=int, default=2, help="events with fewer frames carry no voting information")
    args = p.parse_args()
    r = build(args.dataset, args.split, args.gap, args.min_frames)
    print(f"{r['events']} events ({r['frames']} frames, {r['plates']} plates) -> {r['path']}")


if __name__ == "__main__":
    main()
