"""Clean (non-augmented) plate rendering.

Geometry is defined in millimetres from the CONTRAN layouts and approximated where the
exact spec is not needed for recognition (band artwork, QR code, flag).
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .fonts import glyph_mask, load_font, weight_range
from .plates import Category, Layout, PlateFormat, PlateSpec

RGB = tuple[int, int, int]

MERCOSUL_BLUE: RGB = (0, 51, 153)
WHITE: RGB = (250, 250, 250)
BLACK: RGB = (20, 20, 20)

MERCOSUL_INK: dict[Category, RGB] = {
    Category.PRIVATE: BLACK,
    Category.COMMERCIAL: (192, 0, 0),
    Category.OFFICIAL: (0, 51, 160),
    Category.SPECIAL: (0, 132, 61),
    Category.COLLECTOR: (138, 141, 143),
    Category.DIPLOMATIC: (184, 134, 11),
}

# (background, ink)
LEGACY_COLORS: dict[Category, tuple[RGB, RGB]] = {
    Category.PRIVATE: ((178, 180, 182), BLACK),
    Category.COMMERCIAL: ((176, 30, 35), WHITE),
    Category.OFFICIAL: (WHITE, BLACK),
    Category.COLLECTOR: (BLACK, (178, 180, 182)),
}

CITIES = [
    "SP - SAO PAULO", "RJ - RIO DE JANEIRO", "MG - BELO HORIZONTE", "PR - CURITIBA",
    "RS - PORTO ALEGRE", "SC - FLORIANOPOLIS", "BA - SALVADOR", "PE - RECIFE",
    "CE - FORTALEZA", "GO - GOIANIA", "DF - BRASILIA", "SP - CAMPINAS",
    "MG - UBERLANDIA", "PR - LONDRINA", "ES - VITORIA", "AM - MANAUS",
]


@dataclass(frozen=True)
class Box:
    """Axis-aligned box in millimetres."""

    x: float
    y: float
    w: float
    h: float


@dataclass(frozen=True)
class LineLayout:
    box: Box  # area the characters of this line occupy
    n_chars: int
    char_width_ratio: float  # glyph width / slot width
    dash_after: int | None = None  # legacy car: dash between letters and digits


@dataclass(frozen=True)
class Geometry:
    width: float
    height: float
    lines: list[LineLayout]
    band_height: float = 0.0  # Mercosul blue band
    city_box: Box | None = None  # legacy city strip


GEOMETRIES: dict[tuple[PlateFormat, Layout], Geometry] = {
    (PlateFormat.MERCOSUL, Layout.CAR): Geometry(
        width=400, height=130, band_height=30,
        lines=[LineLayout(Box(14, 40, 372, 68), 7, 0.80)],
    ),
    (PlateFormat.MERCOSUL, Layout.MOTO): Geometry(
        width=200, height=170, band_height=30,
        lines=[
            LineLayout(Box(35, 38, 130, 58), 3, 0.80),
            LineLayout(Box(12, 104, 176, 58), 4, 0.80),
        ],
    ),
    (PlateFormat.LEGACY, Layout.CAR): Geometry(
        width=400, height=130, city_box=Box(60, 7, 280, 17),
        lines=[LineLayout(Box(12, 32, 376, 88), 7, 0.82, dash_after=3)],
    ),
    (PlateFormat.LEGACY, Layout.MOTO): Geometry(
        width=187, height=136, city_box=Box(25, 5, 137, 14),
        lines=[
            LineLayout(Box(30, 23, 127, 50), 3, 0.80),
            LineLayout(Box(10, 79, 167, 50), 4, 0.80),
        ],
    ),
}

@dataclass(frozen=True)
class GlyphStyle:
    """Per-plate typographic variation. Real plates differ by manufacturer, embossing and wear, and a model
    trained on one rendering style fails on another, so every plate draws its own style."""

    weight: int | None = None  # variable fonts only
    thickness: int = 0  # stroke growth/shrink in px at the internal 200 px glyph size
    width_scale: float = 1.0  # multiplies the character width
    shear: float = 0.0  # horizontal slant, fraction of glyph height
    jitter: float = 0.0  # random per-character offset, fraction of glyph height


NEUTRAL_STYLE = GlyphStyle()


def sample_style(font_path: str, rng: random.Random) -> GlyphStyle:
    allowed = weight_range(font_path)
    weight = None
    if allowed is not None:
        lo, hi = max(allowed[0], 600), min(allowed[1], 900)
        weight = rng.choice(range(lo, hi + 1, 100))
    return GlyphStyle(
        weight=weight,
        thickness=rng.choice([-3, -2, 0, 0, 0, 2, 3, 5]),
        width_scale=rng.uniform(0.86, 1.1),
        shear=rng.uniform(-0.1, 0.1) if rng.random() < 0.3 else 0.0,
        jitter=rng.uniform(0.0, 0.04) if rng.random() < 0.5 else 0.0,
    )


DASH_SLOT_RATIO = 0.6  # dash width relative to a character slot
REFERENCE_GLYPH = "0"  # a full-width glyph; defines the horizontal scale of each font


def colors_for(spec: PlateSpec) -> tuple[RGB, RGB]:
    """(background, ink) for the plate body."""
    if spec.fmt is PlateFormat.MERCOSUL:
        return WHITE, MERCOSUL_INK[spec.category]
    return LEGACY_COLORS[spec.category]


def render_plate(
    spec: PlateSpec,
    font_path: str,
    rng: random.Random,
    px_per_mm: float = 2.0,
    style: GlyphStyle | None = None,
) -> Image.Image:
    """Renders ``spec`` as an RGBA image (transparent outside the rounded corners).
    ``style=None`` draws a random typographic style; pass ``NEUTRAL_STYLE`` for the plain font."""
    geo = GEOMETRIES[(spec.fmt, spec.layout)]
    s = px_per_mm
    size = (round(geo.width * s), round(geo.height * s))
    background, ink = colors_for(spec)

    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    radius = round(8 * s)
    draw.rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=(*background, 255))

    if spec.fmt is PlateFormat.MERCOSUL:
        _draw_mercosul_band(img, geo, s, font_path, rng)
    elif geo.city_box is not None:
        _draw_text_in_box(img, rng.choice(CITIES), geo.city_box, s, font_path, ink)

    style = sample_style(font_path, rng) if style is None else style
    for line, text in zip(geo.lines, spec.lines, strict=True):
        _draw_line(img, line, text, s, font_path, ink, style, rng)

    border = ink if spec.fmt is PlateFormat.LEGACY else (60, 60, 60)
    draw.rounded_rectangle(
        (0, 0, size[0] - 1, size[1] - 1), radius=radius, outline=(*border, 255), width=max(1, round(1.5 * s))
    )
    return img


def _draw_line(
    img: Image.Image, line: LineLayout, text: str, s: float, font_path: str, ink: RGB,
    style: GlyphStyle, rng: random.Random,
) -> None:
    n_slots = line.n_chars + (DASH_SLOT_RATIO if line.dash_after is not None else 0)
    slot_w = line.box.w / n_slots
    x = line.box.x
    for i, ch in enumerate(text):
        if line.dash_after is not None and i == line.dash_after:
            dash_w = slot_w * DASH_SLOT_RATIO
            dash = Box(x + dash_w * 0.15, line.box.y + line.box.h * 0.45, dash_w * 0.7, line.box.h * 0.09)
            ImageDraw.Draw(img).rectangle(_px(dash, s), fill=(*ink, 255))
            x += dash_w
        glyph_w = slot_w * min(0.95, line.char_width_ratio * style.width_scale)
        dx = rng.uniform(-1, 1) * style.jitter * line.box.h
        dy = rng.uniform(-1, 1) * style.jitter * line.box.h
        box = Box(x + (slot_w - glyph_w) / 2 + dx, line.box.y + dy, glyph_w, line.box.h)
        _paste_glyph(img, ch, box, s, font_path, ink, style)
        x += slot_w


def _paste_glyph(img: Image.Image, ch: str, box: Box, s: float, font_path: str, ink: RGB, style: GlyphStyle) -> None:
    """Fits ``ch`` into ``box``: full height, and a horizontal scale shared by the whole font so that
    narrow glyphs (1, I) keep their proportions instead of being stretched to the slot width."""
    x0, y0, x1, y1 = _px(box, s)
    box_w, box_h = x1 - x0, y1 - y0
    glyph = glyph_mask(font_path, ch, style.weight, style.thickness)
    reference = glyph_mask(font_path, REFERENCE_GLYPH, style.weight, style.thickness)
    x_scale = box_w / (reference.shape[1] / reference.shape[0] * box_h)
    width = min(box_w, max(1, round(glyph.shape[1] / glyph.shape[0] * box_h * x_scale)))
    mask = np.asarray(Image.fromarray(glyph).resize((width, box_h), Image.Resampling.LANCZOS))

    offset_x = x0 + (box_w - width) // 2
    if style.shear:
        pad = int(np.ceil(abs(style.shear) * box_h / 2)) + 1
        padded = np.pad(mask, ((0, 0), (pad, pad)))
        matrix = np.float32([[1, style.shear, -style.shear * box_h / 2], [0, 1, 0]])
        mask = cv2.warpAffine(padded, matrix, (padded.shape[1], box_h), flags=cv2.INTER_LINEAR)
        offset_x -= pad

    mask_img = Image.fromarray(mask)
    img.paste(Image.new("RGBA", mask_img.size, (*ink, 255)), (offset_x, y0), mask_img)


def _draw_text_in_box(img: Image.Image, text: str, box: Box, s: float, font_path: str, ink: RGB) -> None:
    """Draws ``text`` with natural proportions, scaled to fit ``box`` and centered."""
    x0, y0, x1, y1 = _px(box, s)
    font = load_font(font_path, 64)
    layer = Image.new("L", (int(font.getlength(text)) + 20, 100), 0)
    ImageDraw.Draw(layer).text((10, 10), text, fill=255, font=font)
    bbox = layer.getbbox()
    if bbox is None:
        return
    layer = layer.crop(bbox)
    scale = min((x1 - x0) / layer.width, (y1 - y0) / layer.height)
    layer = layer.resize((max(1, int(layer.width * scale)), max(1, int(layer.height * scale))), Image.Resampling.LANCZOS)
    ox = x0 + ((x1 - x0) - layer.width) // 2
    oy = y0 + ((y1 - y0) - layer.height) // 2
    img.paste(Image.new("RGBA", layer.size, (*ink, 255)), (ox, oy), layer)


def _draw_mercosul_band(img: Image.Image, geo: Geometry, s: float, font_path: str, rng: random.Random) -> None:
    draw = ImageDraw.Draw(img)
    w = geo.width
    band = _px(Box(0, 0, w, geo.band_height), s)
    radius = round(8 * s)
    draw.rounded_rectangle(band, radius=radius, fill=(*MERCOSUL_BLUE, 255))
    # Square off the band's bottom corners.
    draw.rectangle(_px(Box(0, geo.band_height / 2, w, geo.band_height / 2), s), fill=(*MERCOSUL_BLUE, 255))

    title_h = geo.band_height * 0.5
    title_w = min(w * 0.45, title_h * 4.2)
    _draw_text_in_box(img, "BRASIL", Box((w - title_w) / 2, geo.band_height * 0.25, title_w, title_h), s, font_path, WHITE)

    # Mercosul emblem (left): white stars on the band.
    cx, cy, r = 14 if w > 300 else 10, geo.band_height / 2, geo.band_height * 0.28
    for dx, dy in [(-0.5, -0.4), (0.4, -0.5), (0.0, 0.0), (-0.4, 0.5), (0.5, 0.45)]:
        px, py = (cx + dx * r) * s, (cy + dy * r) * s
        d = r * 0.18 * s
        draw.ellipse((px - d, py - d, px + d, py + d), fill=(*WHITE, 255))

    # Flag (right).
    fw, fh = geo.band_height * 0.9, geo.band_height * 0.62
    fx, fy = w - fw - (8 if w > 300 else 5), (geo.band_height - fh) / 2
    draw.rectangle(_px(Box(fx, fy, fw, fh), s), fill=(0, 151, 57, 255))
    cxf, cyf = (fx + fw / 2) * s, (fy + fh / 2) * s
    draw.polygon(
        [(cxf, (fy + fh * 0.1) * s), ((fx + fw * 0.92) * s, cyf), (cxf, (fy + fh * 0.9) * s), ((fx + fw * 0.08) * s, cyf)],
        fill=(254, 221, 0, 255),
    )
    rr = fh * 0.24 * s
    draw.ellipse((cxf - rr, cyf - rr, cxf + rr, cyf + rr), fill=(0, 39, 118, 255))

    # QR-code-like block at the left edge under the band (present on real Mercosul plates).
    if w > 300:
        q = 11.0
        qx, qy = 3.0, geo.band_height + 3
        draw.rectangle(_px(Box(qx, qy, q, q), s), fill=(*WHITE, 255))
        cells = 7
        cell = q / cells
        for i in range(cells):
            for j in range(cells):
                if rng.random() < 0.5:
                    draw.rectangle(_px(Box(qx + i * cell, qy + j * cell, cell, cell), s), fill=(40, 40, 40, 255))


def _px(box: Box, s: float) -> tuple[int, int, int, int]:
    return round(box.x * s), round(box.y * s), round((box.x + box.w) * s), round((box.y + box.h) * s)


def to_rgb_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert("RGB"))
