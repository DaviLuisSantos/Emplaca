"""Compact single-class plate detector, CenterNet style (no anchors, no NMS).

Input  (N, 1, 320, 512) grayscale in [0, 1]. Raw output (N, 5, 80, 128) at stride 4:
  channel 0    objectness logit of "a plate is centered in this cell"
  channels 1-2 log of (width, height) in cells
  channels 3-4 sub-cell center offset logits (sigmoid -> [0, 1))
A plate is the local maximum of the objectness map, so decoding is a threshold plus a 3x3 max-pool.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from placa_synth.scene import SCENE_HEIGHT, SCENE_WIDTH

INPUT_HEIGHT = SCENE_HEIGHT
INPUT_WIDTH = SCENE_WIDTH
STRIDE = 4
OUT_HEIGHT = INPUT_HEIGHT // STRIDE
OUT_WIDTH = INPUT_WIDTH // STRIDE


def _conv(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


def _stage(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(_conv(c_in, c_out, stride=2), _conv(c_out, c_out))


class PlateDetector(nn.Module):
    def __init__(self, width: int = 16) -> None:
        super().__init__()
        w = width
        self.stem = _conv(1, w, stride=2)  # /2
        self.s4 = _stage(w, 2 * w)
        self.s8 = _stage(2 * w, 4 * w)
        self.s16 = _stage(4 * w, 6 * w)
        self.s32 = _stage(6 * w, 8 * w)
        self.lat16 = nn.Conv2d(6 * w, 4 * w, 1)
        self.lat8 = nn.Conv2d(4 * w, 4 * w, 1)
        self.lat4 = nn.Conv2d(2 * w, 4 * w, 1)
        self.up32 = nn.Conv2d(8 * w, 4 * w, 1)
        self.fuse16 = _conv(4 * w, 4 * w)
        self.fuse8 = _conv(4 * w, 4 * w)
        self.fuse4 = _conv(4 * w, 4 * w)
        self.head = nn.Sequential(_conv(4 * w, 4 * w), nn.Conv2d(4 * w, 5, 1))
        # Rare positives: start with a low objectness so the first steps do not drown in false positives.
        nn.init.constant_(self.head[1].bias[0], -4.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c4 = self.s4(self.stem(x))
        c8 = self.s8(c4)
        c16 = self.s16(c8)
        c32 = self.s32(c16)
        p16 = self.fuse16(self.lat16(c16) + F.interpolate(self.up32(c32), scale_factor=2, mode="nearest"))
        p8 = self.fuse8(self.lat8(c8) + F.interpolate(p16, scale_factor=2, mode="nearest"))
        p4 = self.fuse4(self.lat4(c4) + F.interpolate(p8, scale_factor=2, mode="nearest"))
        return self.head(p4)


class PlateDetectorInference(nn.Module):
    """Export wrapper: outputs ``scores`` (N,1,H,W; non-zero only at local maxima) and ``boxes`` (N,4,H,W; x1,y1,x2,y2
    in input pixels), so a host only has to scan ``scores`` for values above its threshold."""

    def __init__(self, model: PlateDetector) -> None:
        super().__init__()
        self.model = model
        ys, xs = torch.meshgrid(
            torch.arange(OUT_HEIGHT, dtype=torch.float32), torch.arange(OUT_WIDTH, dtype=torch.float32), indexing="ij")
        self.register_buffer("grid_x", xs[None, None])
        self.register_buffer("grid_y", ys[None, None])

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.model(x)
        heat = torch.sigmoid(raw[:, 0:1])
        peaks = heat * (heat == F.max_pool2d(heat, 3, 1, 1)).to(heat.dtype)
        w = torch.exp(raw[:, 1:2]) * STRIDE
        h = torch.exp(raw[:, 2:3]) * STRIDE
        cx = (self.grid_x + torch.sigmoid(raw[:, 3:4])) * STRIDE
        cy = (self.grid_y + torch.sigmoid(raw[:, 4:5])) * STRIDE
        return peaks, torch.cat([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
