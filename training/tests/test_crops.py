import csv
import json

from PIL import Image

from placa_train.crops import crop_box, extract, read_detections, summarize


def test_crop_box_grows_by_the_margin_rounds_outwards_and_clamps():
    assert crop_box(100, 50, 100, 30, 1280, 720, margin=0.1) == (90, 47, 210, 83)
    assert crop_box(-10, -10, 30, 30, 100, 100, margin=0) == (0, 0, 20, 20)
    assert crop_box(95, 95, 30, 30, 100, 100, margin=0) == (95, 95, 100, 100)
    assert crop_box(500, 500, 10, 10, 100, 100) is None


def make_dataset(tmp_path):
    (tmp_path / "images").mkdir()
    for n in (1, 2, 3):
        Image.new("RGB", (400, 300), (n * 40, 90, 120)).save(tmp_path / "images" / f"img_00000{n}.jpg")
    with (tmp_path / "meta.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "day", "time", "camera", "plate_hint", "hint_format", "width", "height"])
        w.writerow(["images/img_000001.jpg", "2026-09-22", "10:00:00", "192.168.0.10", "ABC1D23", "mercosul", 400, 300])
        w.writerow(["images/img_000002.jpg", "2026-09-22", "10:00:01", "192.168.0.11", "XYZ9876", "legacy", 400, 300])
        w.writerow(["images/img_000003.jpg", "2026-09-22", "10:00:02", "192.168.0.10", "Sem Placa", "invalid", 400, 300])

    def plate(text, x, y, w=80, h=26, p=0.95, status="Success"):
        return {"plate": text, "format": "Mercosul", "probability": p, "status": status, "detection": 0.9,
                "box": {"x": x, "y": y, "width": w, "height": h}}

    lines = [
        {"file": "data/real/images/img_000001.jpg", "plates": [plate("ABC1D23", 100, 150), plate("QQQ0Q00", 10, 5, p=0.2)]},
        {"file": "data\\real\\images\\img_000002.jpg", "plates": [plate("XYZ9870", 200, 200, p=0.6)]},  # one char off
        {"file": "data/real/images/img_000003.jpg", "plates": []},
    ]
    (tmp_path / "detections.jsonl").write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")


def test_extract_writes_crops_and_a_table_joined_with_the_metadata(tmp_path):
    make_dataset(tmp_path)

    result = extract(tmp_path)

    rows = list(csv.DictReader((tmp_path / "crops.csv").open(encoding="utf-8")))
    assert len(rows) == 3 and len(list((tmp_path / "crops").glob("*.png"))) == 3
    first = rows[0]
    assert (first["image_path"], first["camera"], first["plate_hint"], first["pred_plate"]) == (
        "images/img_000001.jpg", "192.168.0.10", "ABC1D23", "ABC1D23")
    assert first["matches_hint"] == "1" and rows[2]["matches_hint"] == "0"
    with Image.open(tmp_path / first["crop_path"]) as crop:  # 80x26 box + 8% on each side, rounded outwards: 93..187 x 147..179
        assert crop.size == (int(first["crop_w"]), int(first["crop_h"])) == (94, 32)
    assert result["frames_with_plate"] == {"192.168.0.10": 1, "192.168.0.11": 1}


def test_summary_reports_coverage_and_agreement(tmp_path):
    make_dataset(tmp_path)

    text = summarize(extract(tmp_path))

    assert "frames with at least one detection" in text
    assert "crops: 3" in text
    assert "reading == file-name plate" in text
    assert "1/3" in text  # three crops with a valid-looking hint, one of which reads exactly the hinted plate


def test_read_detections_normalizes_windows_paths(tmp_path):
    (tmp_path / "d.jsonl").write_text(json.dumps({"file": "a\\b\\img_000007.jpg", "plates": []}) + "\n\n", encoding="utf-8")

    assert read_detections(tmp_path / "d.jsonl") == {"img_000007.jpg": []}
