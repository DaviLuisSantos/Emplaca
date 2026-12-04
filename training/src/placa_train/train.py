"""Training loop. ``python -m placa_train.train --help``"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from placa_synth.generate import GenerateOptions

from .data import PackedBatches, SyntheticPlates
from .metrics import evaluate
from .model import PlateRecognizer, count_parameters

VAL_SEED = 10_000_019  # train and validation sample streams never overlap


def build_loaders(args: argparse.Namespace, device: str):
    """Returns (train, val, total_steps). Either on-the-fly synthetic data or a packed directory."""
    if args.packed_dir:
        images, labels = PackedBatches.load(args.packed_dir)
        if args.val_packed_dir:
            # Separate validation set, e.g. rendered with fonts that are never used for training.
            val_images, val_labels = PackedBatches.load(args.val_packed_dir)
            train = PackedBatches(images, labels, args.batch_size, True, device, args.seed)
        else:
            n_val = min(args.val_size, len(images) // 10)
            val_images, val_labels = images[-n_val:], labels[-n_val:]
            train = PackedBatches(images[:-n_val], labels[:-n_val], args.batch_size, True, device, args.seed)
        val = PackedBatches(val_images, val_labels, 256, False, device)
        return train, val, len(train) * args.epochs

    train_opts = GenerateOptions(count=0, seed=args.seed, neutral_style=args.neutral_style)
    val_opts = GenerateOptions(count=0, seed=VAL_SEED, font_dir=args.val_font_dir)
    train_set = SyntheticPlates(args.steps * args.batch_size, train_opts)
    val_set = SyntheticPlates(args.val_size, val_opts)
    common = dict(num_workers=args.workers, persistent_workers=args.workers > 0)
    train = DataLoader(train_set, batch_size=args.batch_size, drop_last=True, **common)
    val = DataLoader(val_set, batch_size=256, **common)
    return train, val, len(train)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the plate recognizer on synthetic data.")
    p.add_argument("--out", type=Path, default=Path("runs/baseline"))
    p.add_argument("--steps", type=int, default=3000, help="optimizer steps with on-the-fly data")
    p.add_argument("--epochs", type=int, default=1, help="passes over the data, with --packed-dir")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=16, help="model width multiplier")
    p.add_argument("--workers", type=int, default=6, help="data loader processes")
    p.add_argument("--val-size", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--packed-dir", type=Path, default=None, help="shards from placa_train.pack instead of on-the-fly data")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-packed-dir", type=Path, default=None,
                   help="with --packed-dir: validate on this separate packed set instead of holding out the tail")
    p.add_argument("--neutral-style", action="store_true", help="train without per-plate typographic variation")
    p.add_argument("--val-font-dir", type=Path, default=None,
                   help="validate with the fonts in this directory (a directory without fonts selects the system fonts), "
                        "to measure generalization to fonts never seen in training")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    train, val, total_steps = build_loaders(args, args.device)

    model = PlateRecognizer(width=args.width).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    criterion = nn.CrossEntropyLoss()
    print(f"{count_parameters(model):,} parameters | {total_steps} steps | device={args.device}")

    best, step, started, running = -1.0, 0, time.perf_counter(), 0.0
    history = []
    for _ in range(args.epochs if args.packed_dir else 1):
        for images, targets in train:
            model.train()
            images, targets = images.to(args.device), targets.to(args.device)
            logits = model(images)
            loss = criterion(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()

            if step % args.eval_every == 0 or step == total_steps:
                metrics = evaluate(model, val, args.device)
                elapsed = time.perf_counter() - started
                print(f"step {step:>6}/{total_steps} loss {running:.4f} "
                      f"char {metrics['char_acc']:.4f} plate {metrics['plate_acc']:.4f} "
                      f"decoded {metrics['plate_acc_decoded']:.4f} ({elapsed:.0f}s)", flush=True)
                history.append({"step": step, "loss": running, **metrics})
                if metrics["plate_acc_decoded"] >= best:
                    best = metrics["plate_acc_decoded"]
                    torch.save({"model": model.state_dict(), "width": args.width}, args.out / "best.pt")
            if step >= total_steps:
                break
        if step >= total_steps:
            break

    torch.save({"model": model.state_dict(), "width": args.width}, args.out / "last.pt")
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"done. best decoded plate accuracy: {best:.4f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
