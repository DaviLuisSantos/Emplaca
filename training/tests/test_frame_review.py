import csv
import hashlib
import json
import re

from placa_train import frame_review as fr

COLUMNS = ["image_path", "plate", "split", "kept", "camera", "day", "time", "plate_hint", "hint_format", "width", "height"]


def plate(text, p, det=0.9, box=(100, 100, 80, 25)):
    return {"plate": text, "probability": p, "detection": det, "status": "Success",
            "box": {"x": box[0], "y": box[1], "width": box[2], "height": box[3]}}


def test_outcome_and_stratum_follow_what_the_pipeline_did_and_the_camera():
    frame = {"plate_hint": "ABC1D23", "camera": "192.168.0.10"}
    far = {"plate_hint": "ABC1D23", "camera": "192.168.0.11"}

    assert fr.outcome_of(frame, [plate("ABC1D23", 0.9)]) == "yield"
    assert fr.outcome_of(frame, [plate("ABC1D23", 0.3)]) == "box"        # right text but below the read threshold
    assert fr.outcome_of(frame, [plate("XYZ9876", 0.99)]) == "box"
    assert fr.outcome_of(frame, []) == "nobox"
    assert fr.stratum_of(frame, []) == "nobox|near" and fr.stratum_of(far, [plate("ABC1D23", 0.9)]) == "yield|far"


def test_allocation_follows_the_shares_the_caps_and_the_total():
    sizes = {"yield|near": 260, "box|near": 126, "nobox|near": 122, "yield|far": 6, "box|far": 15, "nobox|far": 242}
    quota = fr.allocate(sizes, 150)

    assert sum(quota.values()) == 150 and all(quota[k] <= sizes[k] for k in sizes)
    assert quota["yield|far"] == 6 and quota["box|far"] == 15 and quota["box|near"] > quota["yield|near"]
    assert fr.allocate(sizes, 10_000) == sizes


def make_dataset(tmp_path, n=60):
    """n test frames: one plate each, mixed outcomes and cameras, a run file, and the hidden truth for each frame."""
    (tmp_path / "images").mkdir()
    rows, run, truth = [], [], {}
    for i in range(n):
        cam = "192.168.0.11" if i % 4 == 0 else "192.168.0.12"
        name = f"img_{i:06d}.jpg"
        (tmp_path / "images" / name).write_bytes(b"x")
        hint = f"AB{chr(65 + i % 26)}{i % 10}C{(i // 10) % 10}{i % 7}"
        rows.append([f"images/{name}", f"P{i // 2}", "test", 1, cam, "d", "t", hint, "mercosul", 1280, 720])
        kind = i % 3
        plates = [plate(hint, 0.95)] if kind == 0 else [plate("ZZZ0Z00", 0.05)] if kind == 1 else []
        run.append({"file": "data" + chr(92) + "real" + chr(92) + "images" + chr(92) + name, "plates": plates})  # a Windows path, as the CLI prints it
        u = int.from_bytes(hashlib.sha256(f"t{i}".encode()).digest()[:4], "big") / 2**32
        # the hidden truth: a pipeline yield always means the plate was found; otherwise it depends
        truth[name] = "found" if kind == 0 else ("notvisible" if u < 0.55 else "missed") if kind == 2 else ("found" if u < 0.25 else "notvisible" if u < 0.7 else "missed")
    with (tmp_path / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    (tmp_path / "run.jsonl").write_text("\n".join(json.dumps(r) for r in run), encoding="utf-8")
    return tmp_path, truth


def test_the_page_embeds_the_sampled_frames_with_their_boxes_and_never_the_unsampled_ones(tmp_path):
    root, _ = make_dataset(tmp_path)

    page = fr.build(root, root / "run.jsonl", sample=30)

    text = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r"DATA = (\[.*\]), TWO =", text).group(1))
    design = json.loads((root / "review" / "frames_test_sample.json").read_text(encoding="utf-8"))
    assert len(data) == 30 and {d["key"] for d in data} == fr._sampled(design)
    assert all(d["src"].startswith("../images/") for d in data)
    assert any(d["boxes"] for d in data) and any(not d["boxes"] for d in data)
    assert data[0]["boxes"] == [] or {"x", "y", "w", "h", "d", "read", "p"} <= set(data[0]["boxes"][0])


def test_the_weighted_estimates_recover_the_true_split_of_where_frames_are_lost(tmp_path):
    root, truth = make_dataset(tmp_path, n=120)
    fr.build(root, root / "run.jsonl", sample=60)
    design = json.loads((root / "review" / "frames_test_sample.json").read_text(encoding="utf-8"))
    with (root / "review" / "frames_test_answers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "plate_hint", "verdict"])
        w.writerows([[n, "x", truth[n]] for n in sorted(fr._sampled(design))])

    result = fr.import_answers(root, "test")
    est = fr.estimate_with_interval(result["rows"], design)

    n = len(truth)
    true_notvisible = sum(v == "notvisible" for v in truth.values()) / n
    true_visible = 1 - true_notvisible
    true_recall = sum(v == "found" for v in truth.values()) / sum(v in ("found", "missed") for v in truth.values())
    assert abs(est["notvisible"][0] - true_notvisible) < 0.12
    assert abs(est["recall"][0] - true_recall) < 0.15
    assert est["notvisible"][1] <= est["notvisible"][0] <= est["notvisible"][2]
    assert abs(est["notvisible"][0] + est["missed"][0] + est["found_misread"][0] + est["found_right"][0] - 1.0) < 1e-9
    assert abs(est["visible"][0] - true_visible) < 0.12


def test_answers_outside_the_sample_and_unknown_verdicts_are_not_counted(tmp_path):
    root, _ = make_dataset(tmp_path)
    fr.build(root, root / "run.jsonl", sample=20)
    design = json.loads((root / "review" / "frames_test_sample.json").read_text(encoding="utf-8"))
    inside = sorted(fr._sampled(design))[0]
    outside = next(n for n in design["stratum_of"] if n not in fr._sampled(design))
    with (root / "review" / "frames_test_answers.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "plate_hint", "verdict"])
        w.writerows([[inside, "x", "found"], [outside, "x", "found"], [inside, "x", "maybe"]])

    result = fr.import_answers(root, "test")

    assert [r["frame"] for r in result["rows"]] == [inside] and len(result["problems"]) == 1
    assert "answered 1 of 20" in fr.summarize(result)


def test_an_empty_review_summarizes_without_crashing(tmp_path):
    root, _ = make_dataset(tmp_path)
    fr.build(root, root / "run.jsonl", sample=20)
    (root / "review" / "frames_test_answers.csv").write_text("frame,plate_hint,verdict\n", encoding="utf-8")

    assert "answered 0 of 20" in fr.summarize(fr.import_answers(root, "test"))
