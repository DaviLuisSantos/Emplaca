"""Targets, loss and detection metrics for the CenterNet-style plate detector."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .detector_model import OUT_HEIGHT, OUT_WIDTH, STRIDE


def make_targets(boxes: torch.Tensor, counts: torch.Tensor) -> dict[str, torch.Tensor]:
    """boxes (B, K, 4) x1,y1,x2,y2 in input pixels (rows beyond ``counts`` are padding) -> dense training targets."""
    device = boxes.device
    b, k, _ = boxes.shape
    valid = torch.arange(k, device=device)[None] < counts[:, None]  # (B, K)
    cx = (boxes[..., 0] + boxes[..., 2]) / 2 / STRIDE
    cy = (boxes[..., 1] + boxes[..., 3]) / 2 / STRIDE
    bw = (boxes[..., 2] - boxes[..., 0]) / STRIDE
    bh = (boxes[..., 3] - boxes[..., 1]) / STRIDE
    ix = cx.floor().clamp(0, OUT_WIDTH - 1)
    iy = cy.floor().clamp(0, OUT_HEIGHT - 1)

    xs = torch.arange(OUT_WIDTH, device=device, dtype=torch.float32)[None, None, None]
    ys = torch.arange(OUT_HEIGHT, device=device, dtype=torch.float32)[None, None, :, None]
    sx = (bw / 6).clamp(min=0.8)[..., None, None]
    sy = (bh / 6).clamp(min=0.8)[..., None, None]
    gauss = torch.exp(-((xs - ix[..., None, None]) ** 2 / (2 * sx**2) + (ys - iy[..., None, None]) ** 2 / (2 * sy**2)))
    heat = (gauss * valid[..., None, None]).amax(dim=1)  # (B, H, W), exactly 1 at each center cell

    size = torch.zeros(b, 4, OUT_HEIGHT, OUT_WIDTH, device=device)  # log w, log h, off x, off y
    mask = torch.zeros(b, OUT_HEIGHT, OUT_WIDTH, device=device)
    bi, ki = torch.nonzero(valid, as_tuple=True)
    yi, xi = iy[bi, ki].long(), ix[bi, ki].long()
    size[bi, 0, yi, xi] = torch.log(bw[bi, ki].clamp(min=0.5))
    size[bi, 1, yi, xi] = torch.log(bh[bi, ki].clamp(min=0.5))
    size[bi, 2, yi, xi] = (cx[bi, ki] - ix[bi, ki]).clamp(0, 0.999)
    size[bi, 3, yi, xi] = (cy[bi, ki] - iy[bi, ki]).clamp(0, 0.999)
    mask[bi, yi, xi] = 1.0
    return {"heat": heat, "size": size, "mask": mask}


def detector_loss(raw: torch.Tensor, targets: dict[str, torch.Tensor]) -> tuple[torch.Tensor, dict[str, float]]:
    """Focal loss on the center heatmap + L1 on log-size and center offset at the center cells."""
    heat_t, size_t, mask = targets["heat"], targets["size"], targets["mask"]
    p = torch.sigmoid(raw[:, 0].float()).clamp(1e-4, 1 - 1e-4)
    pos = (heat_t >= 0.999).float()
    pos_loss = -(torch.log(p) * (1 - p) ** 2 * pos).sum()
    neg_loss = -(torch.log(1 - p) * p**2 * (1 - heat_t) ** 4 * (1 - pos)).sum()
    n_pos = pos.sum().clamp(min=1.0)
    focal = (pos_loss + neg_loss) / n_pos

    pred = torch.cat([raw[:, 1:3], torch.sigmoid(raw[:, 3:5])], dim=1).float()
    l1 = (F.l1_loss(pred, size_t, reduction="none") * mask[:, None]).sum() / n_pos / 4
    return focal + l1, {"focal": focal.item(), "l1": l1.item()}


NMS_IOU = 0.5  # same value as OnnxPlateDetector.NmsIoU


def decode(peaks: np.ndarray, boxes: np.ndarray, threshold: float = 0.3, top_k: int = 8) -> list[np.ndarray]:
    """Export-wrapper outputs (N,1,H,W)/(N,4,H,W) -> per image an array (M, 5) of x1,y1,x2,y2,score, best first.

    Peaks above ``threshold`` are sorted by score and filtered by IoU NMS (a large plate can own two adjacent peaks)."""
    out = []
    for score_map, box_map in zip(peaks[:, 0], boxes):
        ys, xs = np.nonzero(score_map >= threshold)
        order = np.argsort(-score_map[ys, xs], kind="stable")
        ys, xs = ys[order], xs[order]
        candidates = np.concatenate([box_map[:, ys, xs].T, score_map[ys, xs][:, None]], axis=1) if len(ys) else np.zeros((0, 5), np.float32)
        kept: list[np.ndarray] = []
        for det in candidates:
            if all(iou(det, k) <= NMS_IOU for k in kept):
                kept.append(det)
            if len(kept) == top_k:
                break
        out.append(np.stack(kept) if kept else np.zeros((0, 5), np.float32))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return float(inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter))


def match(detections: list[np.ndarray], truths: list[np.ndarray], iou_threshold: float = 0.5) -> dict[str, float]:
    """Greedy matching, best score first. Returns precision, recall, f1 and mean IoU of the matched boxes."""
    tp = fp = fn = 0
    ious: list[float] = []
    for dets, gts in zip(detections, truths):
        taken: set[int] = set()
        for det in dets:  # already sorted by score
            best, best_iou = -1, 0.0
            for j, gt in enumerate(gts):
                if j in taken:
                    continue
                v = iou(det, gt)
                if v > best_iou:
                    best, best_iou = j, v
            if best_iou >= iou_threshold:
                taken.add(best)
                tp += 1
                ious.append(best_iou)
            else:
                fp += 1
        fn += len(gts) - len(taken)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"precision": precision, "recall": recall, "f1": f1, "mean_iou": float(np.mean(ious)) if ious else 0.0}
