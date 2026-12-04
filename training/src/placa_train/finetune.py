"""Fine-tune the recognizer on real plate crops mixed with synthetic ones, on the CPU, with a progress page you can watch.

    python -m placa_train.finetune --dataset data/real --base data/base/best.pt --synth data/synth/styled \\
        --val-synth data/synth/val_holdout --out data/finetune/run1

    start data\\finetune\\run1\\dashboard.html      # open it in a browser: it refreshes itself, nothing else needs to be running

Why this mix: real crops teach the real font (the model confuses Q/O, W/H, 1/2...), synthetic ones keep what it already knows
(rare conditions: night/IR, motorcycles, dirt). Real crops are augmented a little on the fly.

Which real crops: the train split only, header-free, whose reading by the starting model is within ``--max-hamming`` characters of
the file name (see ``realdata.select_real``). The validation split is never trained on. The frozen test set is not touched here;
at the end the candidate and the starting model are both evaluated on the human-verified sample, once.

Interrupted? Run the same command with ``--resume`` and it continues from the last finished epoch.
"""

from __future__ import annotations

import argparse
import math
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import PackedBatches
from .export import export
from .metrics import evaluate
from .model import IMAGE_HEIGHT, IMAGE_WIDTH, PlateRecognizer, count_parameters
from .progress import ProgressReporter
from .realdata import hamming, load_crops, name_counts, relabel, reread, select_real


def degrade_batch(x: torch.Tensor, generator: torch.Generator, p: float) -> torch.Tensor:
    """With probability ``p`` per crop, make it look like a small plate seen by a far camera: shrink to 45-85 px wide (the plates
    of the worst real camera are ~60 px), smear it horizontally (motion blur of 1-4 px at that size) and bring it back to the input
    size with bicubic upscaling, as the pipeline does with a small crop. The label stays right, so a sharp crop from a good camera
    becomes a hard example that is still correctly labelled. x: float [B, 1, 64, 192] in [0, 1]."""
    if p <= 0 or not len(x):
        return x
    out = x.clone()
    chosen = (torch.rand(len(x), generator=generator) < p).nonzero().flatten().tolist()
    for i in chosen:
        w = int(torch.randint(45, 86, (1,), generator=generator))
        h = max(8, round(w * IMAGE_HEIGHT / IMAGE_WIDTH))
        small = F.interpolate(x[i:i + 1], size=(h, w), mode="area")
        k = int(torch.randint(1, 5, (1,), generator=generator))
        if k > 1:
            kernel = torch.full((1, 1, 1, k), 1.0 / k)
            small = F.conv2d(F.pad(small, (k // 2, k - 1 - k // 2, 0, 0), mode="replicate"), kernel)
        out[i:i + 1] = F.interpolate(small, size=(IMAGE_HEIGHT, IMAGE_WIDTH), mode="bicubic", align_corners=False)
    return out.clamp_(0.0, 1.0)


def augment_batch(x: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Light photometric + geometric jitter for real crops, x: float [B, 1, 64, 192] in [0, 1]. Deterministic given the generator."""
    b = x.shape[0]
    r = lambda lo, hi, *shape: lo + (hi - lo) * torch.rand(*shape, generator=generator)  # noqa: E731
    angle = r(-3.0, 3.0, b) * math.pi / 180
    scale = r(0.92, 1.08, b)
    tx, ty = r(-0.05, 0.05, b), r(-0.08, 0.08, b)
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack([torch.stack([cos, -sin * IMAGE_HEIGHT / IMAGE_WIDTH, tx], 1),
                         torch.stack([sin * IMAGE_WIDTH / IMAGE_HEIGHT, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    out = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    contrast = r(0.7, 1.3, b, 1, 1, 1)
    out = (out - 0.5) * contrast + 0.5 + r(-0.12, 0.12, b, 1, 1, 1)
    out = out + torch.randn(out.shape, generator=generator) * r(0.0, 0.04, b, 1, 1, 1)
    return out.clamp_(0.0, 1.0)


class MixedEpochs:
    """Each epoch: ``epoch_size`` samples, ``real_fraction`` of them real (cycling through a shuffled copy of the real set,
    so every real crop is seen about equally often) and the rest random synthetic."""

    def __init__(self, real: tuple[np.ndarray, np.ndarray], synth: tuple[np.ndarray, np.ndarray], epoch_size: int,
                 real_fraction: float, batch_size: int, seed: int, degrade: float = 0.0) -> None:
        self.real_x, self.real_y = (torch.from_numpy(a) for a in real)
        self.synth_x, self.synth_y = (torch.from_numpy(a) for a in synth)
        self.n_real = int(round(epoch_size * real_fraction)) if len(self.real_x) else 0
        self.n_synth = epoch_size - self.n_real
        self.batch_size = batch_size
        self.seed = seed
        self.degrade = degrade
        self.steps = max(1, (self.n_real + self.n_synth) // batch_size)

    def epoch(self, number: int):
        g = torch.Generator().manual_seed(self.seed * 1000 + number)
        real_idx = torch.cat([torch.randperm(len(self.real_x), generator=g) for _ in range(max(1, -(-self.n_real // max(len(self.real_x), 1))))])[: self.n_real] \
            if self.n_real else torch.zeros(0, dtype=torch.long)
        synth_idx = torch.randint(0, len(self.synth_x), (self.n_synth,), generator=g)
        order = torch.randperm(len(real_idx) + len(synth_idx), generator=g)
        is_real = torch.cat([torch.ones(len(real_idx), dtype=torch.bool), torch.zeros(len(synth_idx), dtype=torch.bool)])
        for k in range(self.steps):
            sel = order[k * self.batch_size:(k + 1) * self.batch_size]
            flag = is_real[sel]
            x = torch.empty(len(sel), 1, IMAGE_HEIGHT, IMAGE_WIDTH)
            y = torch.empty(len(sel), 7, dtype=torch.long)
            for slot, (which, i) in enumerate(zip(flag.tolist(), sel.tolist())):
                if which:
                    j = real_idx[i].item()
                    x[slot, 0], y[slot] = self.real_x[j].float() / 255.0, self.real_y[j]
                else:
                    j = synth_idx[i - len(real_idx)].item()
                    x[slot, 0], y[slot] = self.synth_x[j].float() / 255.0, self.synth_y[j]
            if flag.any():
                x[flag] = augment_batch(degrade_batch(x[flag], g, self.degrade), g)
            yield x, y


def _val_loader(images: np.ndarray, labels: np.ndarray) -> PackedBatches:
    return PackedBatches(torch.from_numpy(images), torch.from_numpy(labels).long(), 256, False, "cpu")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Fine-tune the recognizer on real crops + synthetic, on CPU, with a progress page.")
    p.add_argument("--dataset", type=Path, default=Path("data/real"))
    p.add_argument("--base", type=Path, required=True, help="starting checkpoint (.pt with 'model' and 'width')")
    p.add_argument("--synth", type=Path, required=True, help="packed synthetic training shards (placa_train.pack)")
    p.add_argument("--val-synth", type=Path, required=True, help="packed synthetic validation with unseen fonts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--epoch-size", type=int, default=12_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--real-fraction", type=float, default=0.5)
    p.add_argument("--degrade", type=float, default=0.0,
                   help="probability of shrinking + motion-blurring a real crop to the size of a far camera's plate (degrade_batch)")
    p.add_argument("--max-hamming", type=int, default=2)
    p.add_argument("--threads", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--baseline-onnx", type=Path, nargs="*", default=[], help="recognizers to compare the result with at the end")
    p.add_argument("--select-model", type=Path, default=None,
                   help="recognizer ONNX used to choose the crops (default: the readings stored in split_crops.csv); "
                        "use the previous round's model to bring in the plates it now reads close to the name")
    p.add_argument("--relabel", action="store_true",
                   help="fix names the partner's system misread (reading within 2 characters of a much more frequent name)")
    p.add_argument("--extra-crops", nargs="*", default=[], metavar="TABLE",
                   help="more crop tables inside --dataset to train on, e.g. split_crops_tiled.csv (small plates found by tiles)")
    p.add_argument("--exclude-cameras", nargs="*", default=[], metavar="SUFFIX",
                   help="leave these cameras out of training AND validation (address suffixes, e.g. .14 .15): a generalization proxy")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    tables = ("split_crops.csv", *args.extra_crops)
    skip = tuple(args.exclude_cameras)
    train_rows = select_real(args.dataset, "train", tables=tables, exclude_cameras=skip)
    val_rows = select_real(args.dataset, "val", tables=tables, exclude_cameras=skip)
    if args.select_model:
        train_rows, val_near_source = reread(args.dataset, train_rows, args.select_model), reread(args.dataset, val_rows, args.select_model)
    else:
        val_near_source = val_rows
    real_rows = [r for r in train_rows if hamming(r["pred_plate"], r["plate_hint"]) <= args.max_hamming]
    near_rows = [r for r in val_near_source if hamming(r["pred_plate"], r["plate_hint"]) <= args.max_hamming]
    relabeled = 0
    if args.relabel:
        real_rows, relabeled = relabel(real_rows, name_counts(args.dataset, "train"))
    real = load_crops(args.dataset, real_rows)
    val_all, val_near = load_crops(args.dataset, val_rows), load_crops(args.dataset, near_rows)
    synth_images, synth_labels = PackedBatches.load(args.synth)
    synth = (synth_images.numpy(), synth_labels.numpy().astype(np.int64))
    val_synth = PackedBatches(*PackedBatches.load(args.val_synth), 256, False, "cpu")

    mixed = MixedEpochs(real, synth, args.epoch_size, args.real_fraction, args.batch_size, args.seed, args.degrade)
    total_steps = mixed.steps * args.epochs
    config = {"base": str(args.base), "real_train_crops": len(real_rows), "real_train_plates": len({r["plate"] for r in real_rows}),
              "real_val_crops": len(val_rows), "real_val_near_crops": len(near_rows), "synthetic_pool": len(synth[0]),
              "epochs": args.epochs, "epoch_size": args.epoch_size, "real_fraction": args.real_fraction, "degrade": args.degrade, "batch_size": args.batch_size,
              "lr": args.lr, "max_hamming": args.max_hamming, "threads": args.threads,
              "select_model": str(args.select_model) if args.select_model else "split_crops.csv readings",
              "crop_tables": list(tables), "excluded_cameras": list(skip),
              "names_corrected": relabeled}
    reporter = ProgressReporter(args.out, args.out.name, total_steps, args.epochs, config)

    try:
        ckpt = torch.load(args.base, map_location="cpu")
        model = PlateRecognizer(width=ckpt["width"])
        model.load_state_dict(ckpt["model"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.15)
        criterion = nn.CrossEntropyLoss()
        step, start_epoch, best = 0, 1, -1.0

        last_path = args.out / "last.pt"
        if args.resume and last_path.exists():
            state = torch.load(last_path, map_location="cpu")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            step, start_epoch, best = state["step"], state["epoch"] + 1, state["best"]
            reporter.resume(step, state["history"], state["loss_curve"])  # the reporter owns the history from here on
            reporter.state["config"] = config
        else:
            reporter.note(f"{count_parameters(model):,} parameters | {len(real_rows)} real crops from "
                          f"{config['real_train_plates']} plates + {len(synth[0])} synthetic | {total_steps} steps")
            base_eval = {"real_val": evaluate(model, _val_loader(*val_all))["plate_acc_decoded"],
                         "synth_val": evaluate(model, val_synth)["plate_acc_decoded"]}
            reporter.note(f"starting model: real val {base_eval['real_val']:.1%}, synthetic unseen fonts {base_eval['synth_val']:.1%}")
            config["starting_point"] = {k: round(v, 4) for k, v in base_eval.items()}

        for epoch in range(start_epoch, args.epochs + 1):
            started, running, seen = time.perf_counter(), 0.0, 0
            model.train()
            for x, y in mixed.epoch(epoch):
                out = model(x)
                loss = criterion(out.reshape(-1, out.shape[-1]), y.reshape(-1))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                scheduler.step()
                step += 1
                running = running * 0.9 + loss.item() * 0.1 if seen else loss.item()
                seen += 1
                if step % 5 == 0 or step == total_steps:
                    reporter.step(step, running, epoch, args.batch_size, f"epoch {epoch}/{args.epochs}")

            real_val = evaluate(model, _val_loader(*val_all))["plate_acc_decoded"]
            near_val = evaluate(model, _val_loader(*val_near))["plate_acc_decoded"] if len(val_near[0]) else None
            synth_val = evaluate(model, val_synth)["plate_acc_decoded"]
            is_best = real_val >= best
            if is_best:
                best = real_val
                torch.save({"model": model.state_dict(), "width": ckpt["width"]}, args.out / "best.pt")
            reporter.epoch_done({"epoch": epoch, "step": step, "loss": round(running, 5), "real_val": round(real_val, 4),
                                 "real_val_near": round(near_val, 4) if near_val is not None else None,
                                 "synth_val": round(synth_val, 4), "best": is_best, "seconds": round(time.perf_counter() - started)})
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                        "epoch": epoch, "step": step, "history": reporter.state["history"], "best": best,
                        "loss_curve": reporter.state["loss_curve"]}, last_path)

        reporter.note("exporting the best checkpoint to ONNX and evaluating on the verified test sample")
        candidate = export(args.out / "best.pt", args.out / "recognizer_candidate.onnx")
        final = {"report": "(no verified answers found: skipped the final evaluation)"}
        if (args.dataset / "review" / "test_answers.csv").exists():
            from .evalreal import report as eval_report
            models = list(args.baseline_onnx) + [candidate]
            final = {"report": eval_report(args.dataset, models)}
        (args.out / "final_report.txt").write_text(final["report"], encoding="utf-8")
        reporter.finish("finished", f"done: best real validation {best:.1%}; candidate in {candidate.name}", final)
    except KeyboardInterrupt:
        reporter.finish("interrupted", "interrupted by the user; run again with --resume to continue")
        raise SystemExit(130) from None
    except Exception:
        reporter.finish("failed", traceback.format_exc().strip().splitlines()[-1])
        reporter.log(traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
