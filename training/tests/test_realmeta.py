import csv

from placa_train.realmeta import build, day_of, hint_format, parse_name


def test_parse_name_extracts_hint_time_and_camera():
    assert parse_name("ABC1D23_181247_192.168.0.14.jpg") == ("ABC1D23", "18:12:47", "192.168.0.14")
    assert parse_name("pasta/Sem Placa_000102_192.168.0.10.jpg") == ("Sem Placa", "00:01:02", "192.168.0.10")
    assert parse_name("1746_181247_192.168.0.14.jpg") == ("1746", "18:12:47", "192.168.0.14")


def test_parse_name_rejects_names_that_do_not_fit():
    assert parse_name("foto.jpg") is None
    assert parse_name("ABC1D23_18_192.168.0.14.jpg") is None


def test_hint_format():
    assert hint_format("ABC1D23") == "mercosul"
    assert hint_format("ABC1234") == "legacy"
    assert [hint_format(h) for h in ("RI00D1", "Sem Placa", "1746", "abc1d23")] == ["invalid"] * 4


def test_day_of_uses_the_outermost_zip():
    assert day_of("2026-09-22.zip") == "2026-09-22"
    assert day_of("2026-09-22.zip!inner.zip") == "2026-09-22"


def test_build_writes_one_row_per_parsable_manifest_entry(tmp_path):
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "width", "height", "sha256", "original_format", "original_bytes", "source", "inner_path"])
        w.writerow(["images/img_000001.jpg", 1280, 720, "x", "JPEG", 10, "2026-09-22.zip", "ABC1D23_181247_192.168.0.14.jpg"])
        w.writerow(["images/img_000002.jpg", 1920, 1080, "y", "JPEG", 10, "2026-09-23.zip", "estranho.jpg"])
        w.writerow(["images/img_000003.jpg", 1920, 1080, "z", "JPEG", 10, "", ""])  # origin hidden: cannot be parsed

    counts = build(manifest, tmp_path / "meta.csv")

    assert counts == {"rows": 1, "skipped": 2}
    rows = list(csv.DictReader((tmp_path / "meta.csv").open(encoding="utf-8")))
    assert rows[0]["plate_hint"] == "ABC1D23" and rows[0]["camera"] == "192.168.0.14" and rows[0]["day"] == "2026-09-22"
