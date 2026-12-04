"""Evaluation, including a Python port of the syntactic decoder from Emplaca.Core.

The C# PlateDecoder is the reference implementation; this port exists so training can report
the accuracy the end user will actually see. Positions are independent, so for each format the
per-position argmax over allowed symbols is exact.
"""

from __future__ import annotations

import numpy as np
import torch

from placa_synth.plates import ALPHABET, PLATE_LENGTH, SLOTS, PlateFormat

_LETTER_MASK = np.array([c.isalpha() for c in ALPHABET])
_MIN_CHAR_CONFIDENCE = 1e-3  # same default as PlateDecoderOptions.MinCharConfidence


def constrained_decode(probs: np.ndarray) -> list[str]:
    """probs: (N, 7, 36) -> best valid plate text per sample (falls back to plain argmax if no format survives)."""
    n = probs.shape[0]
    best_score = np.full(n, -np.inf)
    best_text = [""] * n
    plain = probs.argmax(-1)

    for fmt in PlateFormat:
        allowed = np.stack([_LETTER_MASK if s == "L" else ~_LETTER_MASK for s in SLOTS[fmt]])  # (7, 36)
        masked = np.where(allowed[None], probs, 0.0)
        idx = masked.argmax(-1)  # (N, 7)
        chosen = np.take_along_axis(probs, idx[..., None], -1)[..., 0]  # (N, 7)
        score = np.log(np.maximum(chosen, 1e-9)).sum(-1)
        valid = chosen.min(-1) >= _MIN_CHAR_CONFIDENCE
        better = valid & (score > best_score)
        for i in np.flatnonzero(better):
            best_score[i] = score[i]
            best_text[i] = "".join(ALPHABET[j] for j in idx[i])

    for i in range(n):
        if not best_text[i]:
            best_text[i] = "".join(ALPHABET[j] for j in plain[i])
    return best_text


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader, device: str = "cpu") -> dict[str, float]:
    model.eval()
    char_ok = plate_ok = decoded_ok = total = 0
    for images, targets in loader:
        targets = targets.cpu()  # loaders may yield tensors that already live on the GPU
        probs = torch.softmax(model(images.to(device)), dim=-1).cpu()
        pred = probs.argmax(-1)
        char_ok += (pred == targets).sum().item()
        plate_ok += (pred == targets).all(dim=1).sum().item()
        texts = constrained_decode(probs.numpy())
        for text, tgt in zip(texts, targets):
            decoded_ok += text == "".join(ALPHABET[int(j)] for j in tgt)
        total += targets.shape[0]
    return {
        "char_acc": char_ok / (total * PLATE_LENGTH),
        "plate_acc": plate_ok / total,
        "plate_acc_decoded": decoded_ok / total,
    }
