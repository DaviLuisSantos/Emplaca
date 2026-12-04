"""Brazilian plate text rules and random plate specification.

Format rules mirror Emplaca.Core (src/Emplaca.Core/PlateFormat.cs); keep them in sync.
"""

from __future__ import annotations

import random
import string
from dataclasses import dataclass
from enum import Enum

LETTERS = string.ascii_uppercase
DIGITS = string.digits
ALPHABET = DIGITS + LETTERS  # same index order as PlateAlphabet.Symbols in .NET
PLATE_LENGTH = 7


class PlateFormat(str, Enum):
    LEGACY = "legacy"  # LLL0000
    MERCOSUL = "mercosul"  # LLL0L00


class Layout(str, Enum):
    CAR = "car"  # single line
    MOTO = "moto"  # two lines: LLL / 0000 or 0L00


class Category(str, Enum):
    """Vehicle category; drives plate colors."""

    PRIVATE = "private"  # particular
    COMMERCIAL = "commercial"  # aluguel / comercial
    OFFICIAL = "official"  # oficial
    COLLECTOR = "collector"  # colecionador
    SPECIAL = "special"  # especial (aprendizagem, experiência) - Mercosul only here
    DIPLOMATIC = "diplomatic"  # diplomático - Mercosul only here


SLOTS: dict[PlateFormat, str] = {
    PlateFormat.LEGACY: "LLLDDDD",
    PlateFormat.MERCOSUL: "LLLDLDD",
}


def is_match(text: str, fmt: PlateFormat) -> bool:
    """True if ``text`` (7 uppercase chars, no separators) fits ``fmt``."""
    if len(text) != PLATE_LENGTH:
        return False
    for ch, slot in zip(text, SLOTS[fmt]):
        allowed = LETTERS if slot == "L" else DIGITS
        if ch not in allowed:
            return False
    return True


def detect_format(text: str) -> PlateFormat | None:
    for fmt in PlateFormat:
        if is_match(text, fmt):
            return fmt
    return None


def to_mercosul(text: str) -> str:
    """Legacy -> Mercosul conversion: 5th char digit 0-9 becomes letter A-J."""
    fmt = detect_format(text)
    if fmt is None:
        raise ValueError(f"not a valid plate: {text!r}")
    if fmt is PlateFormat.MERCOSUL:
        return text
    return text[:4] + chr(ord("A") + int(text[4])) + text[5:]


# Symbols the recognizer confuses on real captures (T/I, Q/O/K, D/0, ...). Each group is split by slot class below.
CONFUSABLE_GROUPS = ("TI17", "QOKD0", "B8", "S5", "Z2", "G6", "EF", "CGO", "UVW", "HNM")


def _confusable_pool(slot: str) -> str:
    allowed = LETTERS if slot == "L" else DIGITS
    return "".join(sorted({c for g in CONFUSABLE_GROUPS for c in g if c in allowed}))


_CONFUSABLE = {"L": _confusable_pool("L"), "D": _confusable_pool("D")}


def random_text(fmt: PlateFormat, rng: random.Random, confusable: float = 0.0) -> str:
    """Uniform random plate text. With ``confusable`` > 0, each position is drawn from the easily confused symbols
    with that probability (the rng is untouched when it is 0, so existing seeds keep producing the same plates)."""
    chars = []
    for slot in SLOTS[fmt]:
        if confusable > 0 and rng.random() < confusable:
            chars.append(rng.choice(_CONFUSABLE[slot]))
        else:
            chars.append(rng.choice(LETTERS if slot == "L" else DIGITS))
    return "".join(chars)


def split_lines(text: str, layout: Layout) -> list[str]:
    """Text as printed on the plate, line by line."""
    return [text] if layout is Layout.CAR else [text[:3], text[3:]]


# Categories that exist for each format in the generator.
CATEGORIES: dict[PlateFormat, list[tuple[Category, float]]] = {
    PlateFormat.MERCOSUL: [
        (Category.PRIVATE, 0.80),
        (Category.COMMERCIAL, 0.12),
        (Category.OFFICIAL, 0.03),
        (Category.SPECIAL, 0.02),
        (Category.COLLECTOR, 0.02),
        (Category.DIPLOMATIC, 0.01),
    ],
    PlateFormat.LEGACY: [
        (Category.PRIVATE, 0.82),
        (Category.COMMERCIAL, 0.14),
        (Category.OFFICIAL, 0.02),
        (Category.COLLECTOR, 0.02),
    ],
}


@dataclass(frozen=True)
class PlateSpec:
    text: str
    fmt: PlateFormat
    layout: Layout
    category: Category

    def __post_init__(self) -> None:
        if not is_match(self.text, self.fmt):
            raise ValueError(f"{self.text!r} does not match {self.fmt.value}")

    @property
    def lines(self) -> list[str]:
        return split_lines(self.text, self.layout)


@dataclass(frozen=True)
class SpecWeights:
    mercosul: float = 0.6
    moto: float = 0.2
    confusable: float = 0.0  # per-position probability of a symbol from CONFUSABLE_GROUPS


def random_spec(rng: random.Random, weights: SpecWeights = SpecWeights()) -> PlateSpec:
    fmt = PlateFormat.MERCOSUL if rng.random() < weights.mercosul else PlateFormat.LEGACY
    layout = Layout.MOTO if rng.random() < weights.moto else Layout.CAR
    categories, probs = zip(*CATEGORIES[fmt])
    category = rng.choices(categories, weights=probs, k=1)[0]
    return PlateSpec(random_text(fmt, rng, weights.confusable), fmt, layout, category)
