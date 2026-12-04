"""Compare recognizers on real frames without running the detector again.

    python scripts/reread_compare.py --rec rec4=../data/combined/rec4/recognizer_candidate.onnx --rec rec6a=... \\
        ../data/real val ../data/combined/runs/a_val_tiled.jsonl  ../data/sites/b test ../data/combined/eval/b_cur_tiles.jsonl ...

The boxes of a pipeline run (`emplaca read --json`, any recognizer) depend only on the detector, so every recognizer can be tried
on the very same boxes: each box is cut from the frame (header blanked, 8% margin, as PlatePipeline does), read by every
recognizer and decoded with the syntactic decoder. Reports, per (dataset, split) and in total, the yield of each recognizer (a box
read EXACTLY as the file-name plate with p >= 0.5), how many frames only the first recognizer or only the other gets right, and a
sanity check: how often the first recognizer's reading here equals the reading stored in the run (should be close to 100% when the
run was made with it). A few minutes instead of one pipeline run per recognizer.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from placa_train.pipeline_yield import READ, load_frames, read_run
from placa_train.reread import cut_boxes, read_all


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--rec", action="append", required=True, metavar="NAME=ONNX", help="recognizers; the first is the reference")
    p.add_argument("triples", nargs="+", help="dataset split run.jsonl, repeated")
    args = p.parse_args()
    recs = [tuple(r.split("=", 1)) for r in args.rec]
    if len(args.triples) % 3:
        p.error("triples must be dataset split run")
    groups = [(Path(args.triples[i]), args.triples[i + 1], Path(args.triples[i + 2])) for i in range(0, len(args.triples), 3)]

    total = {name: 0 for name, _ in recs}
    total_frames, total_only = 0, {name: [0, 0] for name, _ in recs[1:]}
    print(f"{'set':<18}{'frames':>7}" + "".join(f"{name:>9}" for name, _ in recs) + "   only ref / only other" + "   ref = run")
    for dataset, split, run_path in groups:
        frames, run = load_frames(dataset, split), read_run(run_path)
        boxes = read_all(cut_boxes(dataset, frames, run), {name: Path(path) for name, path in recs})
        right = {rname: {b.frame for b in boxes if b.readings[rname][0] == frames[b.frame]["plate_hint"] and b.readings[rname][1] >= READ}
                 for rname, _ in recs}
        for rname, _ in recs:
            total[rname] += len(right[rname])
        stored = [b.stored for b in boxes]
        same = sum(b.readings[recs[0][0]][0] == b.stored for b in boxes)
        ref = recs[0][0]
        only = []
        for rname, _ in recs[1:]:
            a, b = len(right[ref] - right[rname]), len(right[rname] - right[ref])
            only.append(f"{rname}: {a}/{b}")
            total_only[rname][0] += a
            total_only[rname][1] += b
        n = len(frames)
        total_frames += n
        print(f"{dataset.name + ' ' + split:<18}{n:>7}" + "".join(f"{len(right[r]) / n:9.1%}" for r, _ in recs)
              + "   " + "  ".join(only) + f"   {same / max(len(stored), 1):.1%}")
    print(f"{'total':<18}{total_frames:>7}" + "".join(f"{total[r] / total_frames:9.1%}" for r, _ in recs)
          + "   " + "  ".join(f"{r}: {a}/{b}" for r, (a, b) in total_only.items()))


if __name__ == "__main__":
    main()
