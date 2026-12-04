"""CLI: ``python -m placa_synth {generate,preview,scenes,frames,sequences} ...``"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import cv2

from .augment import CLEAN, AugmentConfig
from .generate import GenerateOptions, contact_sheet, generate
from .plates import SpecWeights


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--height", type=int, default=64, help="output image height in pixels")
    p.add_argument("--width", type=int, default=None, help="force output width (default: keep aspect ratio)")
    p.add_argument("--mercosul", type=float, default=0.6, help="fraction of Mercosul plates")
    p.add_argument("--moto", type=float, default=0.2, help="fraction of two-line (moto) plates")
    p.add_argument("--confusable", type=float, default=0.0,
                   help="per-position probability of an easily confused symbol (T/I/1/7, Q/O/K/D/0, ...)")
    p.add_argument("--ir", type=float, default=None, help="override probability of IR simulation")
    p.add_argument("--clean", action="store_true", help="disable augmentations")
    p.add_argument("--font-dir", type=Path, default=None)


def _options(args: argparse.Namespace, count: int) -> GenerateOptions:
    aug = CLEAN if args.clean else AugmentConfig()
    if args.ir is not None and not args.clean:
        aug = AugmentConfig(**{**aug.__dict__, "p_ir": args.ir})
    return GenerateOptions(
        count=count, seed=args.seed, height=args.height, width=args.width,
        weights=SpecWeights(mercosul=args.mercosul, moto=args.moto, confusable=args.confusable), augment=aug, font_dir=args.font_dir,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="placa_synth", description="Synthetic Brazilian license plate generator.")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="write a labeled dataset")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--count", type=int, required=True)
    gen.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    _common(gen)

    prev = sub.add_parser("preview", help="write a contact sheet for visual inspection")
    prev.add_argument("--out", type=Path, default=Path("preview.png"))
    prev.add_argument("--cols", type=int, default=6)
    prev.add_argument("--rows", type=int, default=8)
    prev.add_argument("--pairs", action="store_true", help="show clean rendering next to each sample")
    _common(prev)

    scn = sub.add_parser("scenes", help="contact sheet of full frames with plate boxes, for the detector")
    scn.add_argument("--out", type=Path, default=Path("scenes.png"))
    scn.add_argument("--cols", type=int, default=3)
    scn.add_argument("--rows", type=int, default=4)
    scn.add_argument("--seed", type=int, default=0)

    frm = sub.add_parser("frames", help="full frames + labels.csv for `emplaca bench` (single plate per frame)")
    frm.add_argument("--out", type=Path, required=True)
    frm.add_argument("--count", type=int, required=True)
    frm.add_argument("--seed", type=int, default=777)

    seq = sub.add_parser("sequences", help="vehicles approaching the camera, for `emplaca bench --tracks`")
    seq.add_argument("--out", type=Path, required=True)
    seq.add_argument("--count", type=int, required=True)
    seq.add_argument("--frames", type=int, default=8)
    seq.add_argument("--seed", type=int, default=4242)
    seq.add_argument("--far", action="store_true", help="plates stay small (60-100 px at the end): no single frame is good")

    args = parser.parse_args(argv)
    if args.command == "sequences":
        from .scene import SceneOptions, write_sequences
        write_sequences(args.out, args.count, args.frames, SceneOptions(seed=args.seed), far=args.far)
        print(f"{args.count} sequences x {args.frames} frames -> {args.out / 'labels.csv'}")
        return
    if args.command == "frames":
        from .scene import SceneOptions, write_frames
        write_frames(args.out, args.count, SceneOptions(seed=args.seed, p_none=0.0, p_two=0.0))
        print(f"{args.count} frames -> {args.out / 'labels.csv'}")
        return
    if args.command == "scenes":
        from .scene import SceneOptions, contact_sheet as scene_sheet
        sheet = scene_sheet(SceneOptions(seed=args.seed), args.cols, args.rows)
        cv2.imwrite(str(args.out), sheet)
        print(f"scenes -> {args.out}")
        return
    if args.command == "generate":
        start = time.perf_counter()
        labels = generate(args.out, _options(args, args.count), workers=args.workers)
        elapsed = time.perf_counter() - start
        print(f"{args.count} samples -> {labels} ({elapsed:.1f}s, {args.count / elapsed:.0f}/s)")
    else:
        sheet = contact_sheet(_options(args, args.cols * args.rows), args.cols, args.rows, clean_pairs=args.pairs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        print(f"preview -> {args.out}")


if __name__ == "__main__":
    main()
