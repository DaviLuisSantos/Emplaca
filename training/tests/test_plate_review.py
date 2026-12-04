import csv
import json
import re

from placa_train import plate_review as pr
from placa_train.realdata import select_real

COLUMNS = ["crop_path", "image_path", "plate", "split", "kept", "header_overlap", "camera", "day", "plate_hint", "det_conf", "w", "h",
           "pred_plate", "pred_prob", "matches_hint"]


def crop(i, plate, hint, read, p, split="train"):
    return {"crop_path": f"crops/crop_{i:06d}.png", "image_path": f"images/img_{i:06d}.jpg", "plate": plate, "split": split, "kept": "1",
            "header_overlap": "0", "camera": "10.0.0.1", "day": "d", "plate_hint": hint, "det_conf": "0.9", "w": "100", "h": "30",
            "pred_plate": read, "pred_prob": str(p), "matches_hint": str(int(read == hint))}


def write_dataset(root, rows, other_vehicles=None):
    """``other_vehicles``: {plate: split} for vehicles that only appear as corrections."""
    (root / "crops").mkdir(parents=True)
    assignments = {r["plate"]: r["split"] for r in rows} | (other_vehicles or {})
    (root / "split_lock.json").write_text(json.dumps({"seed": 2026, "fractions": [0.7, 0.1, 0.2], "assignments": assignments}),
                                          encoding="utf-8")
    for r in rows:
        (root / r["crop_path"]).write_bytes(b"png")
    with (root / "split_crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return root


ROWS = [
    crop(1, "ABI1C23", "ABI1C23", "ABT1C23", 0.97),   # the name says I, the model confidently reads T
    crop(2, "ABI1C23", "ABI1C23", "ABT1C23", 0.95),
    crop(3, "ABI1C23", "ABI1C23", "ABI1C23", 0.60),
    crop(4, "XYZ9K87", "XYZ9K87", "XYZ9K87", 0.99),   # agrees: not suspicious
    crop(5, "QRS2D34", "QRS2D34", "QRS2O34", 0.70),   # disagrees, but not confidently
    crop(6, "FAR1A11", "FAR1A11", "ZZZ9Z99", 0.99),   # too far from the name: another plate in the crop, not a name error
]


def test_only_confident_near_disagreements_are_suspicious_and_both_sides_are_shown():
    s = pr.suspicious(ROWS)

    assert set(s) == {"ABI1C23"}
    assert s["ABI1C23"]["name"] == "ABI1C23" and s["ABI1C23"]["model"] == "ABT1C23"
    shown = [r["crop_path"] for r in s["ABI1C23"]["crops"]]
    assert shown[:2] == ["crops/crop_000001.png", "crops/crop_000002.png"] and "crops/crop_000003.png" in shown


def test_the_page_embeds_the_suspicious_plates_with_copied_crops(tmp_path):
    a = write_dataset(tmp_path / "a", ROWS)

    page = pr.build({"a": a}, model=tmp_path / "unused.onnx", out=tmp_path / "review", read=lambda ds, rows, model: rows)

    data = json.loads(re.search(r"const DATA = (\[.*\]);", page.read_text(encoding="utf-8")).group(1))
    assert [d["key"] for d in data] == ["a:ABI1C23"]
    assert all((tmp_path / "review" / s["src"]).exists() for s in data[0]["shots"])


def test_answers_become_label_fixes_that_select_real_applies_to_train_only(tmp_path):
    rows = ROWS + [crop(7, "ABI1C23", "ABI1C23", "ABI1C23", 0.9, split="val"), crop(8, "QRS2D34", "QRS2D34", "QRS2D34", 0.9)]
    a = write_dataset(tmp_path / "a", rows, {"ABT1C23": "train"})
    answers = tmp_path / "answers.csv"
    answers.write_text("key,name,model,verdict,plate_correct\n"
                       '"a:ABI1C23","ABI1C23","ABT1C23","model",""\n'
                       '"a:QRS2D34","QRS2D34","QRS2O34","unreadable",""\n'
                       '"zz:XYZ9K87","XYZ9K87","XYZ9K87","name",""\n', encoding="utf-8")   # an unknown site is ignored

    counts = pr.import_answers({"a": a}, answers)
    train = select_real(a, "train")
    val = select_real(a, "val")

    assert counts["a"] == {"model": 1, "unreadable": 1}
    assert {r["plate_hint"] for r in train if r["plate"] == "ABI1C23"} == {"ABT1C23"}
    assert all(r["plate_hint_original"] == "ABI1C23" for r in train if r["plate"] == "ABI1C23")
    assert not [r for r in train if r["plate"] == "QRS2D34"]                     # nobody could read it: left out of training
    assert [r["plate_hint"] for r in val] == ["ABI1C23"]                          # validation keeps the names as they are
    assert {r["plate_hint"] for r in select_real(a, "train", apply_fixes=False) if r["plate"] == "ABI1C23"} == {"ABI1C23"}


def test_a_correction_to_a_test_vehicle_takes_its_photos_out_of_training(tmp_path):
    a = write_dataset(tmp_path / "a", ROWS, {"ABT1C23": "test"})   # the vehicle the name hid is in the test set
    answers = tmp_path / "answers.csv"
    answers.write_text('key,name,model,verdict,plate_correct\n"a:ABI1C23","ABI1C23","ABT1C23","model",""\n', encoding="utf-8")

    counts = pr.import_answers({"a": a}, answers)
    fixes = list(csv.DictReader((a / "label_fixes.csv").open(encoding="utf-8")))

    assert counts["a"] == {"other_split": 1}
    assert fixes[0]["verdict"] == "other_split" and fixes[0]["correct_split"] == "test" and fixes[0]["plate_correct"] == "ABT1C23"
    assert not [r for r in select_real(a, "train") if r["plate"] == "ABI1C23"]
    assert [r for r in select_real(a, "train", apply_fixes=False) if r["plate"] == "ABI1C23"]
