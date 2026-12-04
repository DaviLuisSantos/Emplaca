import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from placa_train.ingest import _fix_zip_name, ingest, normalize


def png_bytes(color=(200, 30, 30), size=(40, 20), mode="RGB") -> bytes:
    buffer = io.BytesIO()
    Image.new(mode, size, color).save(buffer, "PNG")
    return buffer.getvalue()


def jpeg_bytes(color=(10, 120, 200), size=(40, 20), orientation: int | None = None) -> bytes:
    image = Image.new("RGB", size, color)
    exif = Image.Exif()
    if orientation:
        exif[0x0112] = orientation
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


def make_zip(path: Path | None, members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in members.items():
            z.writestr(name, data)
    data = buffer.getvalue()
    if path is not None:
        path.write_bytes(data)
    return data


def read_manifest(out: Path) -> list[dict]:
    with (out / "manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_rejected(out: Path) -> list[dict]:
    with (out / "rejected.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def collection(tmp_path):
    """A zip with loose images, a junk entry, a corrupt file, a nested zip (with a duplicate and a deeper zip) and a folder."""
    same = jpeg_bytes((10, 120, 200))
    deeper = make_zip(None, {"deep.png": png_bytes((1, 2, 3))})
    inner = make_zip(None, {"c.png": png_bytes((0, 255, 0)), "dup.jpg": same, "level2.zip": deeper})
    make_zip(tmp_path / "capturas.zip", {
        "dia1/a.jpg": same,
        "dia1/b.png": png_bytes((255, 255, 0)),
        "dia1/c.jfif": jpeg_bytes((90, 90, 90)),
        "__MACOSX/dia1/._a.jpg": b"junk",
        "dia1/quebrada.jpg": b"this is not an image",
        "dia1/notas.txt": b"hello",
        "dia2/interno.zip": inner,
    })
    (tmp_path / "soltas").mkdir()
    (tmp_path / "soltas" / "x.png").write_bytes(png_bytes((5, 5, 250)))
    (tmp_path / "soltas" / "ignorado.txt").write_text("no")
    return tmp_path


def run(collection: Path, out: Path, **kwargs):
    return ingest([collection / "capturas.zip", collection / "soltas"], out, progress_every=0, **kwargs)


def test_collects_nested_images_drops_duplicates_and_rejects_the_rest(collection, tmp_path):
    out = tmp_path / "out"

    counts = run(collection, out)

    # a.jpg, b.png, c.jfif, c.png (nested), deep.png (nested twice), x.png (folder) = 6; dup.jpg is a copy of a.jpg
    assert counts == {"seen": 8, "written": 6, "duplicates": 1, "rejected": 1}
    manifest = read_manifest(out)
    assert [r["image_path"] for r in manifest] == [f"images/img_{n:06d}.png" for n in range(1, 7)]
    assert all((out / r["image_path"]).is_file() for r in manifest)

    sources = {r["inner_path"]: r["source"] for r in manifest}
    assert sources["deep.png"] == "capturas.zip!dia2/interno.zip!level2.zip"
    assert sources["c.png"] == "capturas.zip!dia2/interno.zip"
    assert sources["x.png"] == "soltas"

    rejected = read_rejected(out)
    assert [r["inner_path"] for r in rejected] == ["dia1/quebrada.jpg"]
    assert "not a readable image" in rejected[0]["reason"]


def test_output_is_deterministic(collection, tmp_path):
    run(collection, tmp_path / "one")
    run(collection, tmp_path / "two")

    assert (tmp_path / "one" / "manifest.csv").read_bytes() == (tmp_path / "two" / "manifest.csv").read_bytes()


def test_images_are_written_as_rgb_png_with_the_original_resolution(collection, tmp_path):
    out = tmp_path / "out"
    run(collection, out)

    for row in read_manifest(out):
        with Image.open(out / row["image_path"]) as image:
            assert image.format == "PNG" and image.mode == "RGB"
            assert image.size == (int(row["width"]), int(row["height"])) == (40, 20)  # never resized


def test_jpg_output_option(collection, tmp_path):
    out = tmp_path / "out"
    run(collection, out, fmt="jpg")

    with Image.open(out / "images" / "img_000001.jpg") as image:
        assert image.format == "JPEG"


def test_exif_orientation_is_applied(tmp_path):
    rotated, _ = normalize(jpeg_bytes(size=(40, 20), orientation=6))  # "rotate 90 degrees clockwise to view"

    assert rotated.size == (20, 40)


def test_transparency_is_composited_over_white():
    buffer = io.BytesIO()
    Image.new("RGBA", (4, 4), (255, 0, 0, 0)).save(buffer, "PNG")  # fully transparent red

    image, fmt = normalize(buffer.getvalue())

    assert fmt == "PNG" and image.mode == "RGB"
    assert np.asarray(image).reshape(-1, 3).min() == 255  # every channel of every pixel is white


def test_grayscale_and_16_bit_are_converted_to_rgb():
    gray = io.BytesIO()
    Image.new("L", (6, 6), 77).save(gray, "PNG")
    wide = io.BytesIO()
    Image.fromarray(np.full((6, 6), 40000, np.uint16)).save(wide, "PNG")

    assert normalize(gray.getvalue())[0].getpixel((0, 0)) == (77, 77, 77)
    top = normalize(wide.getvalue())[0].getpixel((0, 0))
    assert top[0] == top[1] == top[2] and top[0] > 200


def test_tiny_images_are_rejected(tmp_path):
    make_zip(tmp_path / "t.zip", {"tiny.png": png_bytes(size=(4, 4)), "ok.png": png_bytes(size=(30, 30))})

    counts = ingest([tmp_path / "t.zip"], tmp_path / "out", progress_every=0)

    assert (counts["written"], counts["rejected"]) == (1, 1)


def test_zips_nested_deeper_than_max_depth_are_reported(tmp_path):
    level3 = make_zip(None, {"deep.png": png_bytes()})
    level2 = make_zip(None, {"z3.zip": level3})
    level1 = make_zip(None, {"z2.zip": level2})
    make_zip(tmp_path / "t.zip", {"z1.zip": level1})

    counts = ingest([tmp_path / "t.zip"], tmp_path / "out", max_depth=2, progress_every=0)

    assert counts["written"] == 0
    assert "deeper than --max-depth" in read_rejected(tmp_path / "out")[0]["reason"]


def test_a_damaged_zip_does_not_stop_the_rest(tmp_path):
    (tmp_path / "ruim.zip").write_bytes(b"PK\x03\x04 truncated nonsense")
    make_zip(tmp_path / "bom.zip", {"a.png": png_bytes()})

    counts = ingest([tmp_path / "ruim.zip", tmp_path / "bom.zip"], tmp_path / "out", progress_every=0)

    assert (counts["written"], counts["rejected"]) == (1, 1)
    assert "cannot open zip" in read_rejected(tmp_path / "out")[0]["reason"]


def test_hostile_member_names_cannot_write_outside_the_output(tmp_path):
    make_zip(tmp_path / "evil.zip", {"../../escaped.png": png_bytes(), "/abs/escaped2.png": png_bytes((1, 1, 1))})
    out = tmp_path / "deep" / "out"

    ingest([tmp_path / "evil.zip"], out, progress_every=0)

    produced = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*.png"))
    assert all(p.startswith("deep/out/images/img_") for p in produced) and len(produced) == 2


def test_hide_origin_keeps_paths_out_of_the_manifest(collection, tmp_path):
    out = tmp_path / "out"
    run(collection, out, hide_origin=True)

    assert all(r["source"] == "" and r["inner_path"] == "" for r in read_manifest(out))
    assert all(r["inner_path"] == "" for r in read_rejected(out))


def test_dry_run_writes_nothing(collection, tmp_path):
    out = tmp_path / "out"

    counts = run(collection, out, dry_run=True)

    assert counts["written"] == 6
    assert not out.exists()


def test_missing_source_is_reported(tmp_path):
    counts = ingest([tmp_path / "nao-existe"], tmp_path / "out", progress_every=0)

    assert counts["rejected"] == 1
    assert read_rejected(tmp_path / "out")[0]["reason"] == "not found"


def test_legacy_zip_names_are_repaired():
    garbled = "câmera_á.png".encode("utf-8").decode("cp437")  # what zipfile produces for a UTF-8 name without the flag

    assert _fix_zip_name(zipfile.ZipInfo(garbled)) == "câmera_á.png"
    flagged = zipfile.ZipInfo("câmera.png")
    flagged.flag_bits |= 0x800
    assert _fix_zip_name(flagged) == "câmera.png"
    assert _fix_zip_name(zipfile.ZipInfo("plain.png")) == "plain.png"


def test_auto_format_copies_clean_jpegs_untouched_and_converts_the_rest(tmp_path):
    clean = jpeg_bytes((10, 120, 200))
    rotated = jpeg_bytes((10, 120, 200), size=(40, 20), orientation=6)
    make_zip(tmp_path / "t.zip", {"a_clean.jpg": clean, "b_rotated.jpg": rotated, "c.png": png_bytes()})
    out = tmp_path / "out"

    ingest([tmp_path / "t.zip"], out, fmt="auto", progress_every=0)

    assert (out / "images" / "img_000001.jpg").read_bytes() == clean  # not a single byte changed
    with Image.open(out / "images" / "img_000002.png") as image:  # the rotated one had to be re-encoded, upright
        assert image.size == (20, 40)
    assert (out / "images" / "img_000003.png").is_file()
