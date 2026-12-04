"""Datasets: on-the-fly synthetic generation, and in-memory batches from packed shards (see pack.py)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from placa_synth.fonts import discover_fonts
from placa_synth.generate import GenerateOptions, make_sample
from placa_synth.plates import ALPHABET, PLATE_LENGTH

from .model import IMAGE_HEIGHT, IMAGE_WIDTH

_INDEX = {c: i for i, c in enumerate(ALPHABET)}


def encode(text: str) -> np.ndarray:
    return np.fromiter((_INDEX[c] for c in text), dtype=np.int64, count=PLATE_LENGTH)


def decode(indices) -> str:
    return "".join(ALPHABET[int(i)] for i in indices)


def to_tensor(rgb: np.ndarray) -> torch.Tensor:
    """RGB uint8 (H, W, 3) -> float32 (1, H, W) in [0, 1], resized to the model input size."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    if gray.shape != (IMAGE_HEIGHT, IMAGE_WIDTH):
        interp = cv2.INTER_AREA if gray.shape[0] > IMAGE_HEIGHT else cv2.INTER_CUBIC
        gray = cv2.resize(gray, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=interp)
    return torch.from_numpy(gray.astype(np.float32) / 255.0).unsqueeze(0)


class SyntheticPlates(Dataset):
    """Samples generated deterministically from (seed, index); nothing is stored on disk."""

    def __init__(self, length: int, options: GenerateOptions) -> None:
        self.length = length
        self.options = replace(options, height=IMAGE_HEIGHT, width=IMAGE_WIDTH)
        self._pools = None  # resolved lazily so the dataset pickles cleanly into worker processes

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._pools is None:
            self._pools = discover_fonts(self.options.font_dir)
        sample = make_sample(index, self.options, self._pools)
        return to_tensor(sample.image), torch.from_numpy(encode(sample.spec.text))


class PackedBatches:
    """In-memory batches from shards written by ``placa_train.pack``. Iterating yields
    (images float32 [B, 1, H, W] in [0, 1], targets int64 [B, 7]) already on ``device``."""

    def __init__(self, images: torch.Tensor, labels: torch.Tensor, batch_size: int, shuffle: bool,
                 device: str = "cpu", seed: int = 0) -> None:
        self.images, self.labels = images.to(device), labels.to(device)
        self.batch_size, self.shuffle, self.device = batch_size, shuffle, device
        self._generator = torch.Generator().manual_seed(seed)

    @classmethod
    def load(cls, root: Path) -> tuple[torch.Tensor, torch.Tensor]:
        shards = sorted(Path(root).glob("shard_*.npz"))
        if not shards:
            raise FileNotFoundError(f"no shard_*.npz in {root}")
        images, labels = [], []
        for shard in shards:
            with np.load(shard) as z:
                images.append(z["images"])
                labels.append(z["labels"])
        return torch.from_numpy(np.concatenate(images)), torch.from_numpy(np.concatenate(labels)).long()

    def __len__(self) -> int:
        n = len(self.images)
        return n // self.batch_size if self.shuffle else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self.images)
        order = torch.randperm(n, generator=self._generator) if self.shuffle else torch.arange(n)
        for k in range(len(self)):
            idx = order[k * self.batch_size:(k + 1) * self.batch_size].to(self.device)
            yield self.images[idx].float().div_(255.0).unsqueeze(1), self.labels[idx]
