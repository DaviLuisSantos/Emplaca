"""python scripts/yield_by_camera.py <dataset> <split> run.jsonl [run2.jsonl ...]: yield per camera/resolution and pairwise discordance."""
import sys, collections
from pathlib import Path
from placa_train.pipeline_yield import load_frames, read_run, READ
ds, split, paths = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
frames = load_frames(ds, split)
ok = lambda run, n, f: any(p["plate"] == f["plate_hint"] and p["probability"] >= READ for p in run.get(n, []))
runs = {Path(p).stem: read_run(Path(p)) for p in paths}
for name, run in runs.items():
    covered = [n for n in frames if n in run]
    by = collections.defaultdict(lambda: [0, 0])
    for n in covered:
        f = frames[n]
        for key in ("all", f["camera"], f"{f['width']}x{f['height']}"):
            by[key][0] += ok(run, n, f); by[key][1] += 1
    print(f"{name} ({len(covered)}/{len(frames)} frames)")
    for k, (a, t) in sorted(by.items(), key=lambda kv: (kv[0] != "all", kv[0])):
        print(f"   {k:<16}{a:>5}/{t:<5}{a / t:7.1%}")
names = list(runs)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        A, B = runs[names[i]], runs[names[j]]
        common = [n for n in frames if n in A and n in B]
        x = sum(ok(A, n, frames[n]) and not ok(B, n, frames[n]) for n in common)
        y = sum(ok(B, n, frames[n]) and not ok(A, n, frames[n]) for n in common)
        print(f"{names[i]} vs {names[j]}: only first {x}, only second {y}")
