import csv

import pytest

from placa_train.combine import combine


def write(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        w.writerows(rows)


def make_source(root, camera, payload):
    (root / "images").mkdir(parents=True)
    (root / "crops").mkdir()
    (root / "images" / "img_000001.jpg").write_bytes(payload)
    (root / "crops" / "crop_000001.png").write_bytes(payload + b"c")
    write(root / "split_frames.csv", ["image_path", "plate", "split", "kept", "camera"],
          [["images/img_000001.jpg", "ABC1D23", "train", 1, camera]])
    write(root / "split_crops.csv", ["crop_path", "image_path", "split", "camera"],
          [["crops/crop_000001.png", "images/img_000001.jpg", "train", camera]])
    return root


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_sources_with_the_same_file_names_and_addresses_stay_apart(tmp_path):
    a = make_source(tmp_path / "a", "192.168.0.10", b"A")
    b = make_source(tmp_path / "b", "192.168.0.10", b"B")

    counts = combine(tmp_path / "out", {"a": a, "b": b})

    frames = read(tmp_path / "out" / "split_frames.csv")
    crops = read(tmp_path / "out" / "split_crops.csv")
    assert [r["image_path"] for r in frames] == ["images/a_img_000001.jpg", "images/b_img_000001.jpg"]
    assert [r["camera"] for r in frames] == ["a:192.168.0.10", "b:192.168.0.10"]
    assert crops[1]["crop_path"] == "crops/b_crop_000001.png" and crops[1]["image_path"] == "images/b_img_000001.jpg"
    assert (tmp_path / "out" / "images" / "b_img_000001.jpg").read_bytes() == b"B"
    assert (tmp_path / "out" / "crops" / "a_crop_000001.png").read_bytes() == b"Ac"
    assert counts["split_frames.csv"] == {"a": 1, "b": 1} and "meta.csv" not in counts  # absent tables are skipped


def test_camera_suffixes_still_work_for_leaving_cameras_out(tmp_path):
    a = make_source(tmp_path / "a", "192.168.0.14", b"A")
    combine(tmp_path / "out", {"a": a})

    assert read(tmp_path / "out" / "split_frames.csv")[0]["camera"].endswith((".14", ".15"))


def test_sources_with_different_columns_are_refused(tmp_path):
    a = make_source(tmp_path / "a", "x", b"A")
    b = make_source(tmp_path / "b", "x", b"B")
    write(b / "split_frames.csv", ["image_path", "split"], [["images/img_000001.jpg", "train"]])

    with pytest.raises(ValueError, match="columns differ"):
        combine(tmp_path / "out", {"a": a, "b": b})
