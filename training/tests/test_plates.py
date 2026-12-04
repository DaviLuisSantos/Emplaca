import json
import random
from pathlib import Path

import pytest

from placa_synth.plates import (
    ALPHABET,
    CATEGORIES,
    CONFUSABLE_GROUPS,
    Category,
    Layout,
    PlateFormat,
    PlateSpec,
    SpecWeights,
    detect_format,
    is_match,
    random_spec,
    random_text,
    split_lines,
    to_mercosul,
)

SHARED = json.loads(
    (Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "plate-format-cases.json").read_text(encoding="utf-8")
)


def test_alphabet_matches_dotnet_order():
    assert ALPHABET == "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@pytest.mark.parametrize("case", SHARED["valid"], ids=lambda c: c["text"])
def test_shared_valid_cases(case):
    assert detect_format(case["text"]) is PlateFormat(case["format"])


@pytest.mark.parametrize("text", SHARED["invalid"])
def test_shared_invalid_cases(text):
    assert detect_format(text) is None


@pytest.mark.parametrize("case", SHARED["toMercosul"], ids=lambda c: c["from"])
def test_shared_to_mercosul_cases(case):
    assert to_mercosul(case["from"]) == case["to"]


def test_to_mercosul_rejects_invalid():
    with pytest.raises(ValueError):
        to_mercosul("ABC12")


@pytest.mark.parametrize("fmt", list(PlateFormat))
def test_random_text_always_matches_format(fmt):
    rng = random.Random(0)
    for _ in range(2000):
        assert is_match(random_text(fmt, rng), fmt)


def test_random_text_covers_every_symbol_per_slot():
    rng = random.Random(0)
    texts = [random_text(PlateFormat.MERCOSUL, rng) for _ in range(5000)]
    assert {t[4] for t in texts} == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    assert {t[3] for t in texts} == set("0123456789")


def test_confusable_zero_keeps_the_existing_plates():
    a, b = random.Random(7), random.Random(7)
    assert [random_text(PlateFormat.MERCOSUL, a) for _ in range(50)] == [random_text(PlateFormat.MERCOSUL, b, 0.0) for _ in range(50)]


@pytest.mark.parametrize("fmt", list(PlateFormat))
def test_confusable_text_still_matches_the_format(fmt):
    rng = random.Random(1)
    for _ in range(2000):
        assert is_match(random_text(fmt, rng, 0.6), fmt)


def test_confusable_text_favours_the_confused_symbols():
    rng = random.Random(2)
    texts = [random_text(PlateFormat.LEGACY, rng, 0.5) for _ in range(4000)]
    letters = "".join(t[:3] for t in texts)
    share = sum(c in "TIQOKD" for c in letters) / len(letters)
    assert share > 0.25  # uniform would be 6/26 = 0.23 plus the extra draws: well above it
    assert {"T", "I", "Q", "K"} <= set(letters)
    assert set("17") <= {t[3] for t in texts}


def test_random_spec_passes_the_confusable_weight():
    rng = random.Random(3)
    specs = [random_spec(rng, SpecWeights(confusable=1.0)) for _ in range(300)]
    allowed = set("".join(CONFUSABLE_GROUPS))
    assert all(set(s.text) <= allowed for s in specs)


@pytest.mark.parametrize(
    "text,layout,expected",
    [
        ("ABC1234", Layout.CAR, ["ABC1234"]),
        ("ABC1234", Layout.MOTO, ["ABC", "1234"]),
        ("ABC1D23", Layout.MOTO, ["ABC", "1D23"]),
    ],
)
def test_split_lines(text, layout, expected):
    assert split_lines(text, layout) == expected


def test_spec_rejects_text_not_matching_format():
    with pytest.raises(ValueError):
        PlateSpec("ABC1D23", PlateFormat.LEGACY, Layout.CAR, Category.PRIVATE)


def test_random_spec_respects_weights():
    rng = random.Random(0)
    specs = [random_spec(rng, SpecWeights(mercosul=0.7, moto=0.25)) for _ in range(4000)]
    mercosul = sum(s.fmt is PlateFormat.MERCOSUL for s in specs) / len(specs)
    moto = sum(s.layout is Layout.MOTO for s in specs) / len(specs)
    assert mercosul == pytest.approx(0.7, abs=0.03)
    assert moto == pytest.approx(0.25, abs=0.03)


def test_random_spec_only_uses_categories_valid_for_format():
    rng = random.Random(1)
    for _ in range(3000):
        spec = random_spec(rng)
        assert spec.category in {c for c, _ in CATEGORIES[spec.fmt]}


def test_category_weights_sum_to_one():
    for fmt, entries in CATEGORIES.items():
        assert sum(w for _, w in entries) == pytest.approx(1.0), fmt
