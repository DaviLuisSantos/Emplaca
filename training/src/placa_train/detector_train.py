"""Detector training loop. ``python -m placa_train.detector_train --packed-dir data/scenes --val-packed-dir data/scenes_val``"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .detector_metrics import decode, detector_loss, make_targets, match
from .detector_model import PlateDetector, PlateDetectorInference, count_parameters

VAL_SEED = 20_000_003  # scene streams of train and validation never overlap


def load_scenes(root: Path, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    shards = sorted(Path(root).glob("shard_*.npz"))
    if not shards:
        raise FileNotFoundError(f"no shard_*.npz in {root}")
    images, boxes, counts = [], [], []
    for shard in shards:
        with np.load(shard) as z:
            images.append(z["images"])
            boxes.append(z["boxes"])
            counts.append(z["counts"])
    return (torch.from_numpy(np.concatenate(images)).to(device),
            torch.from_numpy(np.concatenate(boxes)).to(device),
            torch.from_numpy(np.concatenate(counts)).long().to(device))


def _prepare(images: torch.Tensor, train: bool) -> torch.Tensor:
    x = images.float().div_(255.0).unsqueeze(1)
    if train:  # cheap photometric jitter on top of the augmentations baked into the scenes
        gain = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(0.75, 1.25)
        bias = torch.empty(len(x), 1, 1, 1, device=x.device).uniform_(-0.08, 0.08)
        x = (x * gain + bias).clamp_(0, 1)
    return x


@torch.no_grad()
def evaluate(model: PlateDetector, images: torch.Tensor, boxes: torch.Tensor, counts: torch.Tensor, device: str,
             threshold: float = 0.3) -> dict[str, float]:
    model.eval()
    wrapper = PlateDetectorInference(model).to(device).eval()
    detections: list[np.ndarray] = []
    for start in range(0, len(images), 128):
        peaks, box_maps = wrapper(_prepare(images[start:start + 128], False))
        detections += decode(peaks.cpu().numpy(), box_maps.cpu().numpy(), threshold)
    truths = [b[:c].cpu().numpy() for b, c in zip(boxes, counts.tolist())]
    return match(detections, truths)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the plate detector on synthetic scenes.")
    p.add_argument("--packed-dir", type=Path, required=True)
    p.add_argument("--val-packed-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("runs/detector"))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--width", type=int, default=16, help="model width multiplier")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    images, boxes, counts = load_scenes(args.packed_dir, args.device)
    val_images, val_boxes, val_counts = load_scenes(args.val_packed_dir, args.device)

    model = PlateDetector(width=args.width).to(args.device)
    steps_per_epoch = len(images) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    use_amp = args.device.startswith("cuda")
    scaler = torch.amp.GradScaler(enabled=use_amp)
    print(f"{count_parameters(model):,} parameters | {len(images)} scenes | {total_steps} steps | device={args.device}", flush=True)

    best, step, started, running = -1.0, 0, time.perf_counter(), 0.0
    history = []
    for _ in range(args.epochs):
        order = torch.randperm(len(images), device=args.device)
        for k in range(steps_per_epoch):
            idx = order[k * args.batch_size:(k + 1) * args.batch_size]
            model.train()
            targets = make_targets(boxes[idx], counts[idx])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                raw = model(_prepare(images[idx], True))
            loss, _ = detector_loss(raw, targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running = 0.98 * running + 0.02 * loss.item() if step > 1 else loss.item()

            if step % args.eval_every == 0 or step == total_steps:
                m = evaluate(model, val_images, val_boxes, val_counts, args.device)
                print(f"step {step:>6}/{total_steps} loss {running:.4f} precision {m['precision']:.4f} recall {m['recall']:.4f} "
                      f"f1 {m['f1']:.4f} iou {m['mean_iou']:.3f} ({time.perf_counter() - started:.0f}s)", flush=True)
                history.append({"step": step, "loss": running, **m})
                if m["f1"] >= best:
                    best = m["f1"]
                    torch.save({"model": model.state_dict(), "width": args.width}, args.out / "best.pt")

    torch.save({"model": model.state_dict(), "width": args.width}, args.out / "last.pt")
    (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"done. best F1 @ IoU 0.5: {best:.4f} -> {args.out / 'best.pt'}")


if __name__ == "__main__":
    main()
