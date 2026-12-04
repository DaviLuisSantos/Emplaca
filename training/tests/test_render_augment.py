import csv
import random
from pathlib import Path

import numpy as np
import pytest

from placa_synth.augment import CLEAN, AugmentConfig, augment, resize_to_height
from placa_synth.fonts import discover_fonts, glyph_mask
from placa_synth.generate import GenerateOptions, generate, make_sample
from placa_synth.plates import ALPHABET, CATEGORIES, Category, Layout, PlateFormat, PlateSpec, random_text
from placa_synth.render import GEOMETRIES, render_plate


@pytest.fixture(scope="module")
def pools():
    return discover_fonts()


ALL_COMBOS = [
    (fmt, layout, category)
    for fmt in PlateFormat
    for layout in Layout
    for category, _ in CATEGORIES[fmt]
]


@pytest.mark.parametrize("fmt,layout,category", ALL_COMBOS, ids=lambda v: getattr(v, "value", v))
def test_render_every_combination(pools, fmt, layout, category):
    spec = PlateSpec(random_text(fmt, random.Random(0)), fmt, layout, category)
    img = render_plate(spec, pools[fmt][0], random.Random(0), px_per_mm=2.0)

    geo = GEOMETRIES[(fmt, layout)]
    assert img.size == (round(geo.width * 2), round(geo.height * 2))
    alpha = np.asarray(img)[..., 3]
    assert alpha[0, 0] == 0  # rounded corner is transparent
    assert alpha[img.height // 2, img.width // 2] == 255


def test_every_symbol_has_a_glyph_in_every_font(pools):
    for font in {f for pool in pools.values() for f in pool}:
        for ch in ALPHABET:
            assert glyph_mask(font, ch).max() > 0


def test_render_is_deterministic(pools):
    spec = PlateSpec("BRA2E19", PlateFormat.MERCOSUL, Layout.CAR, Category.PRIVATE)
    a = np.asarray(render_plate(spec, pools[spec.fmt][0], random.Random(3)))
    b = np.asarray(render_plate(spec, pools[spec.fmt][0], random.Random(3)))
    assert np.array_equal(a, b)


def _plate(pools):
    spec = PlateSpec("ABC1234", PlateFormat.LEGACY, Layout.CAR, CATEGORIES[PlateFormat.LEGACY][0][0])
    return render_plate(spec, pools[spec.fmt][0], random.Random(0))


def test_augment_output_shape_and_type(pools):
    for seed in range(40):
        result = augment(_plate(pools), np.random.default_rng(seed))
        assert result.image.dtype == np.uint8
        assert result.image.ndim == 3 and result.image.shape[2] == 3


def test_augment_is_deterministic(pools):
    a = augment(_plate(pools), np.random.default_rng(5)).image
    b = augment(_plate(pools), np.random.default_rng(5)).image
    assert np.array_equal(a, b)


def test_ir_output_is_grayscale(pools):
    cfg = AugmentConfig(p_ir=1.0, p_jpeg=0.0)  # JPEG chroma subsampling can add tiny color noise
    for seed in range(10):
        result = augment(_plate(pools), np.random.default_rng(seed), cfg)
        assert result.ir
        img = result.image.astype(int)
        assert np.abs(img[..., 0] - img[..., 1]).max() <= 1


def test_clean_config_preserves_plate_pixels(pools):
    plate = _plate(pools)
    out = augment(plate, np.random.default_rng(0), CLEAN).image
    # The plate occupies the center of the crop untouched.
    center = out[out.shape[0] // 2, out.shape[1] // 2].astype(int)
    expected = np.asarray(plate.convert("RGB"))[plate.height // 2, plate.width // 2].astype(int)
    assert np.abs(center - expected).max() <= 3


@pytest.mark.parametrize("height,width", [(64, None), (48, 160)])
def test_resize_to_height(height, width):
    img = np.zeros((130, 400, 3), np.uint8)
    out = resize_to_height(img, height, width)
    assert out.shape[0] == height
    assert out.shape[1] == (width or round(400 * height / 130))


def test_make_sample_is_reproducible(pools):
    opts = GenerateOptions(count=1, seed=42)
    a, b = make_sample(7, opts, pools), make_sample(7, opts, pools)
    assert a.spec == b.spec and np.array_equal(a.image, b.image)
    assert make_sample(8, opts, pools).spec != a.spec


def test_generate_writes_images_and_labels(tmp_path):
    opts = GenerateOptions(count=12, seed=1, height=48)
    labels = generate(tmp_path, opts, workers=2, chunk=5)

    with labels.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 12
    assert [r["image_path"] for r in rows] == [f"images/{i:07d}.png" for i in range(12)]
    for row in rows:
        assert (tmp_path / row["image_path"]).is_file()
        assert len(row["plate_text"]) == 7
        assert row["format"] in {f.value for f in PlateFormat}


def test_generate_parallel_matches_serial(tmp_path):
    opts = GenerateOptions(count=6, seed=3, height=32)
    serial = generate(tmp_path / "a", opts, workers=1).read_text(encoding="utf-8")
    parallel = generate(tmp_path / "b", opts, workers=3, chunk=2).read_text(encoding="utf-8")
    assert serial == parallel


# --- typographic style -----------------------------------------------------------------------

def _variable_font(pools):
    from placa_synth.fonts import weight_range

    return next((f for pool in pools.values() for f in pool if weight_range(f)), None)


def test_variable_font_weight_changes_ink_amount(pools):
    font = _variable_font(pools)
    assert font is not None, "expected the bundled Roboto Condensed variable font"
    light = glyph_mask(font, "8", 600, 0)
    heavy = glyph_mask(font, "8", 900, 0)
    assert heavy.astype(float).sum() / heavy.size > light.astype(float).sum() / light.size


def test_static_fonts_ignore_weight(pools):
    from placa_synth.fonts import weight_range

    static = next(f for pool in pools.values() for f in pool if weight_range(f) is None)
    assert np.array_equal(glyph_mask(static, "B", 600, 0), glyph_mask(static, "B", 900, 0))


def test_thickness_grows_and_shrinks_strokes(pools):
    font = pools[PlateFormat.MERCOSUL][0]
    thin, base, thick = (glyph_mask(font, "H", None, t).astype(float).mean() for t in (-3, 0, 3))
    assert thin < base < thick


def test_sample_style_stays_in_documented_ranges(pools):
    from placa_synth.render import sample_style

    rng = random.Random(0)
    fonts = {f for pool in pools.values() for f in pool}
    for _ in range(300):
        style = sample_style(rng.choice(sorted(fonts)), rng)
        assert 0.86 <= style.width_scale <= 1.1
        assert -0.1 <= style.shear <= 0.1 and 0 <= style.jitter <= 0.04
        assert style.weight is None or 600 <= style.weight <= 900
        assert -3 <= style.thickness <= 5


def test_random_styles_make_renderings_differ(pools):
    spec = PlateSpec("ABC1234", PlateFormat.LEGACY, Layout.CAR, Category.PRIVATE)
    font = pools[spec.fmt][0]
    renders = {np.asarray(render_plate(spec, font, random.Random(s))).tobytes() for s in range(12)}
    assert len(renders) > 8


def test_neutral_style_is_independent_of_rng(pools):
    from placa_synth.render import NEUTRAL_STYLE

    spec = PlateSpec("ABC1234", PlateFormat.LEGACY, Layout.CAR, Category.PRIVATE)
    font = pools[spec.fmt][0]
    # The legacy city strip still consumes the rng, so compare only the character area (below the city strip).
    a = np.asarray(render_plate(spec, font, random.Random(1), style=NEUTRAL_STYLE))[60:, :]
    b = np.asarray(render_plate(spec, font, random.Random(2), style=NEUTRAL_STYLE))[60:, :]
    assert np.array_equal(a, b)


def test_every_symbol_renders_under_extreme_styles(pools):
    from placa_synth.render import GlyphStyle

    extreme = [GlyphStyle(weight=900, thickness=5, width_scale=1.1, shear=0.1, jitter=0.04),
               GlyphStyle(weight=600, thickness=-3, width_scale=0.86, shear=-0.1, jitter=0.04)]
    for fmt in PlateFormat:
        spec = PlateSpec("ABC1234" if fmt is PlateFormat.LEGACY else "ABC1D23", fmt, Layout.CAR, Category.PRIVATE)
        for font in pools[fmt]:
            for style in extreme:
                img = render_plate(spec, font, random.Random(0), style=style)
                assert np.asarray(img)[..., 3].max() == 255


def test_font_pools_combine_specific_and_shared_fonts(tmp_path):
    for name in ("mercosul-a.ttf", "legacy-b.ttf", "shared-c.ttf"):
        (tmp_path / name).write_bytes(b"")
    pools = discover_fonts(tmp_path)
    assert [Path(p).name for p in pools[PlateFormat.MERCOSUL]] == ["mercosul-a.ttf", "shared-c.ttf"]
    assert [Path(p).name for p in pools[PlateFormat.LEGACY]] == ["legacy-b.ttf", "shared-c.ttf"]


def test_project_fonts_give_every_format_several_fonts(pools):
    assert all(len(pool) >= 2 for pool in pools.values())
