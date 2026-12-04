"""Fine-tune the plate detector on real frames (pseudo-labelled) mixed with synthetic scenes, on the CPU, with a progress page.

    python -m placa_train.detector_finetune --base data/detector/base.pt --real data/detector/real \\
        --synth data/detector/synth_train --val-synth data/detector/synth_val --out data/detector/run1

    start data\\detector\\run1\\dashboard.html

The real scenes come from ``placa_train.detector_real`` (boxes the detector itself found AND a recognizer confirmed; everything else
in the frame is background). Synthetic scenes are mixed in so the detector keeps what it knew (night/IR, motorcycles, scale range).
The validation numbers on real frames use the same pseudo-labels: a rising precision means fewer false boxes on real clutter; recall
there only counts plates that were already found, so it says little. Judge the result with ``placa_train.pipeline_yield``.
Resumable with ``--resume``.
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from .detector_export import export
from .detector_metrics import detector_loss, make_targets
from .detector_model import PlateDetector, count_parameters
from .detector_train import _prepare, evaluate, load_scenes
from .progress import ProgressReporter

COLUMNS = [("f1_real", "F1 real (val)"), ("precision_real", "Precisão real (val)"), ("recall_real", "Recall real (val)"),
           ("f1_synth", "F1 sintético (val)")]


def _pool(parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate several (images, boxes, counts) sets."""
    return tuple(torch.cat([p[k] for p in parts]) for k in range(3))  # type: ignore[return-value]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune the plate detector on pseudo-labelled real frames + synthetic scenes (CPU).")
    p.add_argument("--base", type=Path, required=True, help="starting checkpoint (see placa_train.detector_import)")
    p.add_argument("--real", type=Path, nargs="+", required=True,
                   help="one or more folders with train/ and val/ (from detector_real and tiled_mining); their scenes are pooled")
    p.add_argument("--synth", type=Path, required=True)
    p.add_argument("--val-synth", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--epoch-size", type=int, default=1600)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--real-fraction", type=float, default=0.5)
    p.add_argument("--threads", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    real = _pool([load_scenes(folder / "train", "cpu") for folder in args.real])
    real_val = _pool([load_scenes(folder / "val", "cpu") for folder in args.real])
    synth = load_scenes(args.synth, "cpu")
    synth_val = load_scenes(args.val_synth, "cpu")

    steps_per_epoch = max(1, args.epoch_size // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    n_real_batch = int(round(args.batch_size * args.real_fraction))
    config = {"base": str(args.base), "real_sources": [str(r) for r in args.real], "real_train_frames": len(real[0]), "real_val_frames": len(real_val[0]), "synthetic_pool": len(synth[0]),
              "epochs": args.epochs, "epoch_size": args.epoch_size, "batch_size": args.batch_size, "lr": args.lr,
              "real_fraction": args.real_fraction, "threads": args.threads}
    reporter = ProgressReporter(args.out, args.out.name, total_steps, args.epochs, config, COLUMNS)

    try:
        ckpt = torch.load(args.base, map_location="cpu")
        model = PlateDetector(width=ckpt["width"])
        model.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.15)
        step, start_epoch, best = 0, 1, -1.0
        generator = torch.Generator().manual_seed(args.seed)

        last_path = args.out / "last.pt"
        if args.resume and last_path.exists():
            state = torch.load(last_path, map_location="cpu")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            step, start_epoch, best = state["step"], state["epoch"] + 1, state["best"]
            generator.manual_seed(args.seed + start_epoch)
            reporter.resume(step, state["history"], state["loss_curve"])
            reporter.state["config"] = config
        else:
            reporter.note(f"{count_parameters(model):,} parameters | {len(real[0])} real frames + {len(synth[0])} synthetic | {total_steps} steps")
            start = evaluate(model, *real_val, "cpu")
            config["starting_point"] = {"f1_real": round(start["f1"], 4), "precision_real": round(start["precision"], 4)}
            reporter.note(f"starting detector on real val: precision {start['precision']:.1%}, recall {start['recall']:.1%}")

        for epoch in range(start_epoch, args.epochs + 1):
            started, running, seen = time.perf_counter(), 0.0, 0
            for _ in range(steps_per_epoch):
                model.train()
                ri = torch.randint(0, len(real[0]), (n_real_batch,), generator=generator)
                si = torch.randint(0, len(synth[0]), (args.batch_size - n_real_batch,), generator=generator)
                images = torch.cat([real[0][ri], synth[0][si]])
                boxes = torch.cat([real[1][ri], synth[1][si]])
                counts = torch.cat([real[2][ri], synth[2][si]])
                loss, _ = detector_loss(model(_prepare(images, True)), make_targets(boxes, counts))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                step += 1
                running = running * 0.9 + loss.item() * 0.1 if seen else loss.item()
                seen += 1
                if step % 5 == 0 or step == total_steps:
                    reporter.step(step, running, epoch, args.batch_size, f"epoch {epoch}/{args.epochs}")

            r, s = evaluate(model, *real_val, "cpu"), evaluate(model, *synth_val, "cpu")
            is_best = r["f1"] >= best
            if is_best:
                best = r["f1"]
                torch.save({"model": model.state_dict(), "width": ckpt["width"]}, args.out / "best.pt")
            reporter.epoch_done({"epoch": epoch, "step": step, "loss": round(running, 5), "f1_real": round(r["f1"], 4),
                                 "precision_real": round(r["precision"], 4), "recall_real": round(r["recall"], 4),
                                 "f1_synth": round(s["f1"], 4), "best": is_best, "seconds": round(time.perf_counter() - started)})
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "epoch": epoch, "step": step, "best": best, "history": reporter.state["history"],
                        "loss_curve": reporter.state["loss_curve"]}, last_path)

        reporter.note("exporting the best checkpoint to ONNX")
        candidate = export(args.out / "best.pt", args.out / "detector_candidate.onnx")
        reporter.finish("finished", f"done: best real-val F1 {best:.1%}; candidate in {candidate.name}",
                        {"report": "Detector candidate exported. Compare it with the current detector on whole frames using\n"
                                   "placa_train.pipeline_yield (same recognizer, same frames, the header masked)."})
    except KeyboardInterrupt:
        reporter.finish("interrupted", "interrupted by the user; run again with --resume to continue")
        raise SystemExit(130) from None
    except Exception:
        reporter.finish("failed", traceback.format_exc().strip().splitlines()[-1])
        reporter.log(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
