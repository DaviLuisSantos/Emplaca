import csv
import json

import cv2
import numpy as np

from placa_train import eval_review as er
from placa_train.pipeline_yield import load_frames
from placa_train.reread import Box, cut_boxes

FRAME_COLUMNS = ["image_path", "plate", "split", "kept", "camera", "day", "time", "plate_hint", "hint_format", "width", "height", "header_rows"]


def box(frame, **readings):
    return Box(frame, "", np.zeros((64, 192), np.uint8), None, dict(readings))


FRAMES = {
    "f1.jpg": {"plate": "ABI1C23", "plate_hint": "ABI1C23"},
    "f2.jpg": {"plate": "ABI1C23", "plate_hint": "ABI1C23"},
    "f3.jpg": {"plate": "XYZ9K87", "plate_hint": "XYZ9K87"},
    "f4.jpg": {"plate": "QRS2D34", "plate_hint": "QRS2D34"},
}


def test_only_vehicles_with_a_confident_near_dispute_are_candidates():
    boxes = [
        box("f1.jpg", r1=("ABT1C23", 0.97), r2=("ABI1C23", 0.80)),   # one model disputes the name confidently
        box("f1.jpg", r1=("ZZZ0Z00", 0.99), r2=("ZZZ0Z00", 0.99)),   # another vehicle in the frame: not near the name
        box("f2.jpg", r1=("ABI1C23", 0.95), r2=("ABI1C23", 0.90)),
        box("f3.jpg", r1=("XYZ9K87", 0.99), r2=("XYZ9K87", 0.99)),   # everybody agrees with the name
        box("f4.jpg", r1=("QRS2O34", 0.60), r2=("QRS2D34", 0.50)),   # a dispute, but not a confident one
    ]

    c = er.candidates(boxes, FRAMES)

    assert set(c) == {"ABI1C23"}
    assert c["ABI1C23"]["name"] == "ABI1C23" and c["ABI1C23"]["alternatives"] == ["ABT1C23"]
    assert [b.frame for b in c["ABI1C23"]["shots"]] == ["f1.jpg", "f2.jpg"]   # the disputed frame first
    assert c["ABI1C23"]["shots"][0].readings["r1"][0] == "ABT1C23"            # the box near the name, not the other vehicle


def test_the_order_of_the_options_depends_only_on_the_key():
    texts = ["ABI1C23", "ABT1C23", "ABL1C23"]   # the name always comes first in the input
    assert er.shuffled(texts, "a:test:ABI1C23") == er.shuffled(texts, "a:test:ABI1C23")
    assert sorted(er.shuffled(texts, "k0")) == sorted(texts)
    name_positions = {er.shuffled(texts, f"k{i}").index("ABI1C23") for i in range(30)}
    assert name_positions == {0, 1, 2}           # the position of the name gives nothing away


def make_site(root, lock_extra):
    root.mkdir()
    rows = [["images/f1.jpg", "ABI1C23", "test", 1, "c", "d", "t", "ABI1C23", "mercosul", 100, 50, 0],
            ["images/f2.jpg", "LMN4P56", "test", 1, "c", "d", "t", "LMN4P56", "mercosul", 100, 50, 0],
            ["images/f3.jpg", "QRS2D34", "test", 1, "c", "d", "t", "QRS2D34", "mercosul", 100, 50, 0],
            ["images/f4.jpg", "XYZ9K87", "test", 1, "c", "d", "t", "XYZ9K87", "mercosul", 100, 50, 0],
            ["images/f5.jpg", "XYZ9K87", "val", 1, "c", "d", "t", "XYZ9K87", "mercosul", 100, 50, 0]]
    with (root / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FRAME_COLUMNS)
        w.writerows(rows)
    assignments = {"ABI1C23": "test", "LMN4P56": "test", "QRS2D34": "test", "XYZ9K87": "test"} | lock_extra
    (root / "split_lock.json").write_text(json.dumps({"seed": 2026, "fractions": [0.7, 0.1, 0.2], "assignments": assignments}),
                                          encoding="utf-8")
    return root


def test_answers_fix_names_drop_other_split_vehicles_and_keep_unsure_ones(tmp_path):
    site = make_site(tmp_path / "a", {"ABT1C23": "test", "LMV4P56": "train"})
    out = tmp_path / "review"
    out.mkdir()
    (out / "eval_names.json").write_text(json.dumps({"a:test:ABI1C23": "ABI1C23", "a:test:LMN4P56": "LMN4P56",
                                                     "a:test:QRS2D34": "QRS2D34", "a:test:XYZ9K87": "XYZ9K87"}), encoding="utf-8")
    (out / "eval_answers.csv").write_text(
        "key,verdict,plate\n"
        '"a:test:ABI1C23","text","ABT1C23"\n'     # another text of a test vehicle: fixed
        '"a:test:LMN4P56","text","LMV4P56"\n'     # really a training vehicle: out of the evaluation
        '"a:test:QRS2D34","unsure",""\n'          # nobody can tell: the name stays
        '"a:test:XYZ9K87","text","XYZ9K87"\n',    # the name was right
        encoding="utf-8")

    counts = er.import_answers({"a": site}, out)
    test = load_frames(site, "test")

    assert counts["a"] == {"fixed": 1, "other_split": 1, "unsure": 1, "same": 1}
    assert test["f1.jpg"]["plate_hint"] == "ABT1C23" and test["f1.jpg"]["plate_hint_original"] == "ABI1C23"
    assert "f2.jpg" not in test
    assert test["f3.jpg"]["plate_hint"] == "QRS2D34" and test["f4.jpg"]["plate_hint"] == "XYZ9K87"
    assert load_frames(site, "test", fixed=False)["f1.jpg"]["plate_hint"] == "ABI1C23"
    assert load_frames(site, "val")["f5.jpg"]["plate_hint"] == "XYZ9K87"   # the fixes are per split


def test_boxes_are_cut_with_the_pipeline_margin_and_the_header_blanked(tmp_path):
    (tmp_path / "images").mkdir()
    frame = np.full((50, 100), 200, np.uint8)
    cv2.imwrite(str(tmp_path / "images" / "f.png"), frame)
    frames = {"f.png": {"image_path": "images/f.png", "width": "100", "header_rows": "10"}}
    run = {"f.png": [{"plate": "ABC1D23", "box": {"x": 20, "y": 0, "width": 50, "height": 25}}]}

    [b] = cut_boxes(tmp_path, frames, run, keep_raw=True)

    assert b.raw.shape == (27, 58)                    # 8% margin each side, clamped at the top
    assert b.raw[:10].max() == 0 and b.raw[10:].min() == 200
    assert b.crop.shape == (64, 192) and b.stored == "ABC1D23"
