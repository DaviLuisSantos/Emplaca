import csv
import hashlib
import json
import re

from placa_train import frame_review as fr

COLUMNS = ["image_path", "plate", "split", "kept", "camera", "day", "time", "plate_hint", "hint_format", "width", "height"]


def plate(text, p, box, det=0.9):
    return {"plate": text, "probability": p, "detection": det, "status": "Success",
            "box": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]}}


def test_extra_only_keeps_boxes_that_no_primary_box_covers():
    primary = [plate("A", 0.9, (100, 100, 80, 25))]
    extra = [plate("A", 0.9, (102, 101, 80, 25)),      # the same plate again
             plate("B", 0.5, (400, 300, 60, 20))]      # a new one

    assert [e["box"]["x"] for e in fr.extra_only(primary, extra)] == [400]
    assert fr.extra_only([], extra) == extra


def make_dataset(tmp_path, n=120):
    """Per frame a hidden truth about whether the plate is visible and which pass finds it, and the two runs that follow from it."""
    (tmp_path / "images").mkdir()
    rows, whole, tiled, truth = [], [], [], {}
    for i in range(n):
        name = f"img_{i:06d}.jpg"
        (tmp_path / "images" / name).write_bytes(b"x")
        hint = f"AB{chr(65 + i % 26)}{i % 10}C{(i // 10) % 10}{i % 7}"
        cam = "192.168.0.11" if i % 4 == 0 else "192.168.0.12"
        rows.append([f"images/{name}", f"P{i // 2}", "test", 1, cam, "d", "t", hint, "mercosul", 1280, 720])
        u = int.from_bytes(hashlib.sha256(f"q{i}".encode()).digest()[:4], "big") / 2**32
        # truth: not visible 10%, visible and the whole-frame pass has a green box 45%, only the tiles find it 25%, nobody 20%
        verdict = "notvisible" if u < 0.10 else "found" if u < 0.55 else "tileonly" if u < 0.80 else "missed"
        truth[name] = verdict
        green = [plate(hint, 0.9, (100, 100, 80, 25))] if verdict == "found" else []
        orange = [plate(hint, 0.9, (300, 200, 70, 22))] if verdict == "tileonly" else []
        whole.append({"file": f"x\\{name}", "plates": green})
        tiled.append({"file": f"x\\{name}", "plates": green + orange})
    with (tmp_path / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    (tmp_path / "whole.jsonl").write_text("\n".join(json.dumps(r) for r in whole), encoding="utf-8")
    (tmp_path / "tiled.jsonl").write_text("\n".join(json.dumps(r) for r in tiled), encoding="utf-8")
    return tmp_path, truth


def test_the_two_run_page_draws_green_and_orange_boxes_and_offers_the_extra_verdict(tmp_path):
    root, _ = make_dataset(tmp_path)

    page = fr.build(root, root / "whole.jsonl", sample=40, extra_run=root / "tiled.jsonl")

    text = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r"DATA = (\[.*\]), TWO =", text).group(1))
    kinds = {b["k"] for d in data for b in d["boxes"]}
    design = json.loads((root / "review" / "frames_test_sample.json").read_text(encoding="utf-8"))
    assert kinds == {"p", "x"} and "TWO = true" in text and 'data-v="tileonly"' in text
    assert design["extra"] is True and set(design["yield"][data[0]["key"]]) <= {True, False}


def test_a_one_run_page_has_no_orange(tmp_path):
    root, _ = make_dataset(tmp_path)

    text = fr.build(root, root / "whole.jsonl", sample=40).read_text(encoding="utf-8")

    assert "TWO = false" in text
    assert {b["k"] for d in json.loads(re.search(r"DATA = (\[.*\]), TWO =", text).group(1)) for b in d["boxes"]} <= {"p"}


def test_both_configurations_are_estimated_from_one_set_of_answers(tmp_path):
    root, truth = make_dataset(tmp_path, n=240)
    fr.build(root, root / "whole.jsonl", sample=120, extra_run=root / "tiled.jsonl")
    design = json.loads((root / "review" / "frames_test_sample.json").read_text(encoding="utf-8"))
    with (root / "review" / "frames_test_answers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "plate_hint", "verdict"])
        w.writerows([[n, "x", truth[n]] for n in sorted(fr._sampled(design))])

    result = fr.import_answers(root, "test")
    est = fr.estimate_with_interval(result["rows"], design)

    n = len(truth)
    visible = sum(v != "notvisible" for v in truth.values())
    recall_main = sum(v == "found" for v in truth.values()) / visible
    recall_extra = sum(v in ("found", "tileonly") for v in truth.values()) / visible
    assert abs(est["recall"][0] - recall_main) < 0.12
    assert abs(est["extra_recall"][0] - recall_extra) < 0.12
    assert est["extra_recall"][0] > est["recall"][0]                       # the tiles find more
    assert abs(est["notvisible"][0] + est["missed"][0] + est["found_misread"][0] + est["found_right"][0] - 1.0) < 1e-9
    assert abs(est["notvisible"][0] + est["extra_missed"][0] + est["extra_found_misread"][0] + est["extra_found_right"][0] - 1.0) < 1e-9
    text = fr.summarize(result)
    assert "with the extra boxes as well" in text and "detector recall on visible plates" in text
