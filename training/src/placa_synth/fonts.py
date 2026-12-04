"""Font discovery and cached glyph rendering.

Official plate fonts (FE-Schrift for Mercosul, Mandatory/DIN-like for legacy) are not
redistributable, so the repository ships none. Drop TTF/OTF files in ``training/fonts/``:

- ``mercosul*.ttf`` / ``mercosul*.otf``  -> used for Mercosul plates
- ``legacy*.ttf``   / ``legacy*.otf``    -> used for legacy plates
- any other font file                   -> added to the shared pool

When no project fonts exist, common system bold sans fonts are used as a fallback.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .plates import PlateFormat

PROJECT_FONT_DIR = Path(__file__).resolve().parents[2] / "fonts"
FONT_SUFFIXES = {".ttf", ".otf"}

_SYSTEM_FALLBACKS = [
    # Windows
    "bahnschrift.ttf",
    "arialbd.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    # macOS
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
]

_GLYPH_RENDER_SIZE = 200


def _system_fonts() -> list[str]:
    found = []
    windows_dir = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for candidate in _SYSTEM_FALLBACKS:
        path = Path(candidate)
        if not path.is_absolute():
            path = windows_dir / candidate
        if path.is_file():
            found.append(str(path))
    return found


def discover_fonts(font_dir: Path | None = None) -> dict[PlateFormat, list[str]]:
    """Font pool per plate format. Raises if nothing usable is found."""
    font_dir = font_dir or PROJECT_FONT_DIR
    project = sorted(
        str(p) for p in font_dir.glob("*") if p.suffix.lower() in FONT_SUFFIXES
    ) if font_dir.is_dir() else []

    shared = [p for p in project if not Path(p).stem.lower().startswith(("mercosul", "legacy"))]
    if not project:
        shared = _system_fonts()

    # Format-specific fonts plus the shared pool: unprefixed fonts serve both formats.
    pools = {
        PlateFormat.MERCOSUL: [p for p in project if Path(p).stem.lower().startswith("mercosul")] + shared,
        PlateFormat.LEGACY: [p for p in project if Path(p).stem.lower().startswith("legacy")] + shared,
    }
    if not pools[PlateFormat.MERCOSUL] or not pools[PlateFormat.LEGACY]:
        raise FileNotFoundError(
            f"No usable fonts found. Put TTF/OTF files in {font_dir} (see training/README.md)."
        )
    return pools


@lru_cache(maxsize=64)
def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(path, size)
    # Variable fonts (e.g. Bahnschrift) default to a light weight; prefer a bold instance.
    try:
        names = font.get_variation_names()
    except (OSError, AttributeError):
        return font
    decoded = [n.decode() if isinstance(n, bytes) else n for n in names]
    for preferred in ("Bold", "SemiBold"):
        if preferred in decoded:
            font.set_variation_by_name(preferred)
            break
    return font


def _axis_name(axis: dict) -> str:
    name = axis["name"]
    return name.decode() if isinstance(name, bytes) else name


@lru_cache(maxsize=64)
def weight_range(font_path: str) -> tuple[int, int] | None:
    """(min, max) of the font's weight axis, or None for static fonts."""
    try:
        axes = ImageFont.truetype(font_path, 20).get_variation_axes()
    except (OSError, AttributeError):
        return None
    for axis in axes:
        if _axis_name(axis).lower() == "weight":
            return int(axis["minimum"]), int(axis["maximum"])
    return None


@lru_cache(maxsize=64)
def _glyph_font(font_path: str, weight: int | None) -> ImageFont.FreeTypeFont:
    """A font instance of its own: ``load_font`` instances are shared, so their axes must not be changed."""
    if weight is None:
        return load_font(font_path, _GLYPH_RENDER_SIZE)
    font = ImageFont.truetype(font_path, _GLYPH_RENDER_SIZE)
    values = [float(weight) if _axis_name(a).lower() == "weight" else float(a["default"]) for a in font.get_variation_axes()]
    font.set_variation_by_axes(values)
    return font


@lru_cache(maxsize=8192)
def glyph_mask(font_path: str, char: str, weight: int | None = None, thickness: int = 0) -> np.ndarray:
    """Tight grayscale mask (uint8, 255 = ink) of ``char`` rendered with ``font_path``.

    ``weight`` selects a weight on variable fonts (ignored for static fonts); ``thickness`` grows (>0) or
    shrinks (<0) the strokes by that many pixels at the internal render size (200 px em).
    """
    allowed = weight_range(font_path)
    if allowed is None:
        weight = None
    elif weight is not None:
        weight = min(max(weight, allowed[0]), allowed[1])

    font = _glyph_font(font_path, weight)
    canvas = Image.new("L", (_GLYPH_RENDER_SIZE * 2, _GLYPH_RENDER_SIZE * 2), 0)
    ImageDraw.Draw(canvas).text((_GLYPH_RENDER_SIZE // 2, _GLYPH_RENDER_SIZE // 4), char, fill=255, font=font)
    if thickness:
        size = 2 * abs(thickness) + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        op = cv2.dilate if thickness > 0 else cv2.erode
        canvas = Image.fromarray(op(np.asarray(canvas), kernel))
    bbox = canvas.getbbox()
    if bbox is None:
        raise ValueError(f"font {font_path} has no glyph for {char!r}")
    mask = np.asarray(canvas.crop(bbox))
    mask.flags.writeable = False
    return mask
