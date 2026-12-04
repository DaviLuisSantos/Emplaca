"""Compact plate recognizer: grayscale image -> 7 positions x 36 symbols.

Output order of the symbols is placa_synth.plates.ALPHABET ("0-9A-Z"), identical to
PlateAlphabet.Symbols in Emplaca.Core, so the softmax output feeds CharDistribution directly.
"""

from __future__ import annotations

import torch
from torch import nn

from placa_synth.plates import ALPHABET, PLATE_LENGTH

NUM_CLASSES = len(ALPHABET)
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 192


def _block(c_in: int, c_out: int, convs: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(convs):
        layers += [
            nn.Conv2d(c_in if i == 0 else c_out, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        ]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class PlateRecognizer(nn.Module):
    """Input: (N, 1, 64, 192) float in [0, 1]. Output: logits (N, 7, 36)."""

    def __init__(self, width: int = 16, dropout: float = 0.2) -> None:
        super().__init__()
        w = width
        self.features = nn.Sequential(
            _block(1, w, convs=1),  # 32 x 96 (single conv: full-resolution convs dominate CPU cost)
            _block(w, w * 2),  # 16 x 48
            _block(w * 2, w * 4),  # 8 x 24
            _block(w * 4, w * 8),  # 4 x 12
        )
        flat = w * 8 * (IMAGE_HEIGHT // 16) * (IMAGE_WIDTH // 16)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, PLATE_LENGTH * NUM_CLASSES),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x)).view(-1, PLATE_LENGTH, NUM_CLASSES)


class PlateRecognizerProbs(nn.Module):
    """Inference wrapper (used for ONNX export): softmax over the symbol axis."""

    def __init__(self, model: PlateRecognizer) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.model(x), dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
