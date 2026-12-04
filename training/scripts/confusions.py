"""Where the recognizer still goes wrong on real frames: which characters it swaps, in which positions, how often per plate.

    python scripts/confusions.py ../data/real val ../data/combined/runs/a_val_tiled.jsonl [dataset split run ...]

Takes one or more (dataset, split, `emplaca read --json` run) triples and, for every kept frame, looks at the box whose reading is
closest to the file-name plate:
  * exact     : read exactly, p >= 0.5 (what the pipeline yield counts)
  * low p     : read exactly but p < 0.5
  * 1 off     : one character different (the swaps are counted by position and pair)
  * 2 off     : two characters different
  * not found : no box within two characters (detector miss, plate not visible, or a wrong name)
A one-character difference read with p >= 0.9 is often the file name that is wrong, not the model: those are counted apart
("confident 1-off") and left out of the swap table. Use a validation split, never the frozen test set, to decide what to train.
Only character pairs and counts are printed, never plates.
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

from placa_train.pipeline_yield import READ, load_frames, read_run

CONFIDENT = 0.9


def diff(a: str, b: str) -> list[tuple[int, str, str]]:
    return [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y] if len(a) == len(b) else [(-1, a, b)] * 9


def analyse(triples: list[tuple[Path, str, Path]]) -> None:
    outcome, by_site = Counter(), defaultdict(Counter)
    swaps, swap_pos, slot_kind = Counter(), Counter(), Counter()
    plates_with_swap: dict[tuple[str, str], set[str]] = defaultdict(set)
    confident_off = 0
    for dataset, split, run_path in triples:
        frames, run = load_frames(dataset, split), read_run(run_path)
        site = dataset.name
        for name, f in frames.items():
            hint = f["plate_hint"]
            best = None
            for p in run.get(name, []):
                d = diff(p["plate"], hint)
                if best is None or (len(d), -p["probability"]) < (len(best[0]), -best[1]["probability"]):
                    best = (d, p)
            if best is None or len(best[0]) > 2:
                kind = "not found"
            elif not best[0]:
                kind = "exact" if best[1]["probability"] >= READ else "low p"
            elif len(best[0]) == 1 and best[1]["probability"] >= CONFIDENT:
                kind, confident_off = "confident 1-off (name?)", confident_off + 1
            else:
                kind = "1 off" if len(best[0]) == 1 else "2 off"
                for pos, truth, read in best[0]:
                    swaps[(truth, read)] += 1
                    swap_pos[pos] += 1
                    slot_kind["letter slot" if pos in (0, 1, 2) else "digit slot" if pos in (3, 5, 6) else "slot 5 (letter or digit)"] += 1
                    plates_with_swap[(truth, read)].add(f["plate"])
            outcome[kind] += 1
            by_site[site][kind] += 1

    total = sum(outcome.values())
    kinds = ["exact", "low p", "1 off", "2 off", "confident 1-off (name?)", "not found"]
    print(f"{'frames':<26}{total:>6}   " + "  ".join(f"{s}: {sum(c.values())}" for s, c in by_site.items()))
    for k in kinds:
        print(f"  {k:<24}{outcome[k]:>6} {outcome[k] / total:6.1%}   " +
              "  ".join(f"{s}: {c[k] / max(sum(c.values()), 1):.1%}" for s, c in by_site.items()))
    n = sum(swaps.values())
    print(f"\ncharacter swaps in 1-off and 2-off frames: {n}")
    print("  by position (0-2 letters, 3 digit, 4 letter/digit, 5-6 digits): " +
          "  ".join(f"{p}: {swap_pos[p]}" for p in sorted(swap_pos)))
    print(f"  {'truth -> read':<16}{'count':>6}{'share':>8}{'plates':>8}")
    for (truth, read), c in swaps.most_common(20):
        print(f"  {truth} -> {read:<11}{c:>6}{c / n:8.1%}{len(plates_with_swap[(truth, read)]):>8}")


def main() -> None:
    args = sys.argv[1:]
    if not args or len(args) % 3:
        sys.exit(__doc__)
    analyse([(Path(args[i]), args[i + 1], Path(args[i + 2])) for i in range(0, len(args), 3)])


if __name__ == "__main__":
    main()
