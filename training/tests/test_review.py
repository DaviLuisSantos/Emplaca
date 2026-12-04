import csv
import json
import re

from placa_train.review import build, import_answers, select, summarize

COLUMNS = ["crop_path", "image_path", "plate", "split", "kept", "header_overlap", "camera", "day", "plate_hint", "det_conf", "w", "h",
           "pred_plate", "pred_prob", "matches_hint"]


def make_dataset(tmp_path):
    """Four reviewable test crops plus rows that must be skipped (train, not kept, header text)."""
    rows = [
        # crop, split, kept, header, camera, hint, pred, p
        ("crops/c1.png", "test", 1, 0, "192.168.0.10", "ABC1D23", "ABC1D23", 0.97),
        ("crops/c2.png", "test", 1, 0, "192.168.0.11", "XYZ9K87", "XYZ9K81", 0.95),
        ("crops/c3.png", "test", 1, 0, "192.168.0.12", "QWE1R23", "AAA0A00", 0.05),
        ("crops/c4.png", "test", 1, 0, "192.168.0.10", "MNO4P56", "MNO4P56", 0.60),
        ("crops/t1.png", "train", 1, 0, "192.168.0.10", "TRA1N23", "TRA1N23", 0.9),
        ("crops/t2.png", "test", 0, 0, "192.168.0.10", "NOT1K33", "NOT1K33", 0.9),
        ("crops/t3.png", "test", 1, 1, "192.168.0.10", "HDR1A23", "HDR1A23", 0.9),
    ]
    with (tmp_path / "split_crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for crop, split, kept, header, cam, hint, pred, p in rows:
            w.writerow([crop, "images/img.jpg", hint, split, kept, header, cam, "2026-09-22", hint, 0.9, 100, 30, pred, p, int(hint == pred)])
    return tmp_path


def write_answers(path, answers):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop_path", "plate_hint", "verdict", "plate_correct"])
        w.writerows(answers)


def test_select_keeps_only_reviewable_crops_in_a_stable_order(tmp_path):
    root = make_dataset(tmp_path)

    first = [r["crop_path"] for r in select(root, "test")]

    assert sorted(first) == ["crops/c1.png", "crops/c2.png", "crops/c3.png", "crops/c4.png"]
    assert first == [r["crop_path"] for r in select(root, "test")]


def test_page_embeds_the_crops_and_hides_the_model_by_default(tmp_path):
    root = make_dataset(tmp_path)

    page = build(root, "test")

    text = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r"DATA = (\[.*\]);", text).group(1))
    assert len(data) == 4 and {d["hint"] for d in data} == {"ABC1D23", "XYZ9K87", "QWE1R23", "MNO4P56"}
    assert all(d["crop"].startswith("../crops/") for d in data)  # relative to review/, no absolute paths
    assert "showModel.checked = false" in text
    assert "TRA1N23" not in text and "HDR1A23" not in text and "NOT1K33" not in text
    assert build(root, "test", show_model=True).read_text(encoding="utf-8").count("showModel.checked = true") == 1


def test_import_computes_the_real_accuracy_from_the_answers(tmp_path):
    root = make_dataset(tmp_path)
    (root / "review").mkdir()
    write_answers(root / "review" / "test_answers.csv", [
        ["crops/c1.png", "ABC1D23", "ok", ""],         # read right
        ["crops/c2.png", "XYZ9K87", "ok", ""],         # name right, model wrong (one character)
        ["crops/c3.png", "QWE1R23", "notplate", ""],   # a detector false positive
        ["crops/c4.png", "MNO4P56", "name", "mno-4p57"],  # the name was wrong; typed in a messy way
    ])

    result = import_answers(root, "test")
    text = summarize(result)

    assert not result["problems"]
    assert [r["verified_plate"] for r in result["rows"]] == ["ABC1D23", "XYZ9K87", "", "MNO4P57"]
    assert "reviewed 4 of 4" in text and "notplate 1" in text
    assert "file name right when a plate is readable: 2/3" in text
    assert "1/3 = 33.3% exact" in text  # only c1 is read right; c4's reading matched the wrong name, not the real plate
    assert "agreement with the file name alone was 66.7%" in text
    assert "7->1" in text  # X..K87 read as K81 and MNO4P56 read as P56/P57 confusions are listed true -> read


def test_unreviewed_rows_unknown_crops_and_bad_plates_are_reported_not_counted(tmp_path):
    root = make_dataset(tmp_path)
    (root / "review").mkdir()
    write_answers(root / "review" / "test_answers.csv", [
        ["crops/c1.png", "ABC1D23", "", ""],            # no verdict yet
        ["crops/zzz.png", "ABC1D23", "ok", ""],         # not in the dataset
        ["crops/c2.png", "XYZ9K87", "name", "12"],      # typed text is not a plate
        ["crops/c4.png", "MNO4P56", "unreadable", ""],
    ])

    result = import_answers(root, "test")

    assert len(result["rows"]) == 1 and result["rows"][0]["verdict"] == "unreadable"
    assert len(result["problems"]) == 2
    assert "reviewed 1 of 4" in summarize(result)


def test_summary_of_an_empty_review_does_not_crash(tmp_path):
    root = make_dataset(tmp_path)
    (root / "review").mkdir()
    write_answers(root / "review" / "test_answers.csv", [])

    assert "reviewed 0 of 4" in summarize(import_answers(root, "test"))


# --- stratified sampling -----------------------------------------------------------------------------------------------------

import hashlib  # noqa: E402

from placa_train.review import _sampled, allocate, estimate_with_interval, stratum_of  # noqa: E402

# stratum -> (rows, model reading equals the name, p, outcomes with probabilities)
SPEC = {
    "S1": (60, True, 0.95, [("hint_right", 1.0)]),
    "S2": (30, True, 0.60, [("hint_right", 0.8), ("both_wrong", 0.2)]),
    "S3": (40, False, 0.95, [("hint_right", 0.85), ("pred_right", 0.15)]),
    "S4": (60, False, 0.70, [("hint_right", 0.5), ("pred_right", 0.2), ("notplate", 0.3)]),
    "S5": (150, False, 0.20, [("notplate", 0.7), ("hint_right", 0.2), ("unreadable", 0.1)]),
}


def u(*parts) -> float:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big") / 2**64


def make_big(tmp_path):
    """A test split whose hidden truth is known; returns (folder, {crop: (verdict, verified_plate)})."""
    truth, rows, n = {}, [], 0
    for stratum, (count, agree, p, outcomes) in SPEC.items():
        for k in range(count):
            n += 1
            hint = f"AAA{n // 100 % 10}B{n // 10 % 10}{n % 10}"
            pred = hint if agree else f"CCC{n // 100 % 10}D{n // 10 % 10}{n % 10}"
            crop = f"crops/b{n:04d}.png"
            r, outcome = u(stratum, k), outcomes[-1][0]
            acc = 0.0
            for name, share in outcomes:
                acc += share
                if r < acc:
                    outcome = name
                    break
            verdict, plate = {"hint_right": ("ok", hint), "pred_right": ("name", pred), "both_wrong": ("name", "ZZZ9Z99"),
                              "notplate": ("notplate", ""), "unreadable": ("unreadable", "")}[outcome]
            truth[crop] = (verdict, plate)
            rows.append((crop, "test", 1, 0, "192.168.0.10", hint, pred, p))
    with (tmp_path / "split_crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for crop, split, kept, header, cam, hint, pred, p in rows:
            w.writerow([crop, "images/img.jpg", hint, split, kept, header, cam, "2026-09-22", hint, 0.9, 100, 30, pred, p, int(hint == pred)])
    return tmp_path, truth


def true_accuracy(root, truth):
    with (root / "split_crops.csv").open(encoding="utf-8", newline="") as f:
        pred = {r["crop_path"]: r["pred_plate"] for r in csv.DictReader(f)}
    readable = [c for c, (v, _) in truth.items() if v in ("ok", "name")]
    return sum(pred[c] == truth[c][1] for c in readable) / len(readable)


def answer_sampled(root, truth, only=None):
    design = json.loads((root / "review" / "test_sample.json").read_text(encoding="utf-8"))
    chosen = sorted(_sampled(design)) if only is None else only
    write_answers(root / "review" / "test_answers.csv",
                  [[c, "x", truth[c][0], truth[c][1] if truth[c][0] == "name" else ""] for c in chosen])
    return design


def test_allocate_follows_the_shares_respects_stratum_sizes_and_the_total():
    sizes = {"S1": 114, "S2": 50, "S3": 45, "S4": 80, "S5": 264}
    quota = allocate(sizes, 150)
    assert sum(quota.values()) == 150 and quota["S3"] > quota["S1"] and all(quota[k] <= sizes[k] for k in sizes)
    tiny = allocate({"S1": 3, "S2": 0, "S3": 5, "S4": 2, "S5": 100}, 60)
    assert sum(tiny.values()) == 60 and tiny["S1"] <= 3 and tiny["S2"] == 0 and tiny["S4"] <= 2
    assert allocate(sizes, 10_000) == sizes  # asking for more than exists gives everything


def test_strata_follow_agreement_and_confidence():
    row = lambda hint, pred, p: {"plate_hint": hint, "pred_plate": pred, "pred_prob": p}  # noqa: E731
    assert [stratum_of(row("A", "A", 0.95)), stratum_of(row("A", "A", 0.5)), stratum_of(row("A", "B", 0.95)),
            stratum_of(row("A", "B", 0.6)), stratum_of(row("A", "B", 0.1))] == ["S1", "S2", "S3", "S4", "S5"]


def test_a_larger_sample_contains_the_smaller_one(tmp_path):
    root, _ = make_big(tmp_path)
    build(root, "test", sample=40)
    small = _sampled(json.loads((root / "review" / "test_sample.json").read_text(encoding="utf-8")))
    build(root, "test", sample=100)
    large = _sampled(json.loads((root / "review" / "test_sample.json").read_text(encoding="utf-8")))

    assert len(small) == 40 and len(large) == 100 and small <= large


def test_the_page_shows_exactly_the_sampled_crops(tmp_path):
    root, _ = make_big(tmp_path)
    page = build(root, "test", sample=60)

    shown = {d["crop"][3:] for d in json.loads(re.search(r"DATA = (\[.*\]);", page.read_text(encoding="utf-8")).group(1))}
    assert shown == _sampled(json.loads((root / "review" / "test_sample.json").read_text(encoding="utf-8")))


def test_the_weighted_estimate_recovers_the_true_accuracy_and_its_interval_covers_it(tmp_path):
    root, truth = make_big(tmp_path)
    build(root, "test", sample=120)
    answer_sampled(root, truth)

    result = import_answers(root, "test")
    est = estimate_with_interval(result["rows"], result["design"])
    expected = true_accuracy(root, truth)

    value, low, high = est["accuracy"]
    assert abs(value - expected) < 0.08, (value, expected)
    assert low <= expected <= high, (low, expected, high)
    # the naive average over the sample would be wrong: the doubtful strata are over-sampled
    naive = sum(r["pred_plate"] == r["verified_plate"] for r in result["rows"] if r["verdict"] in ("ok", "name")) / \
        sum(r["verdict"] in ("ok", "name") for r in result["rows"])
    assert abs(value - expected) < abs(naive - expected)


def test_a_census_gives_the_exact_truth(tmp_path):
    root, truth = make_big(tmp_path)
    build(root, "test", sample=10_000)  # at least as many as exist: no sampling design
    assert not (root / "review" / "test_sample.json").exists()
    write_answers(root / "review" / "test_answers.csv",
                  [[c, "x", v, p if v == "name" else ""] for c, (v, p) in truth.items()])

    text = summarize(import_answers(root, "test"))

    assert f"{true_accuracy(root, truth):.1%} exact" in text


def test_answers_outside_the_sample_are_ignored_and_missing_strata_are_reported(tmp_path):
    root, truth = make_big(tmp_path)
    build(root, "test", sample=60)
    design = json.loads((root / "review" / "test_sample.json").read_text(encoding="utf-8"))
    sampled = _sampled(design)
    outside = next(c for c in truth if c not in sampled)
    only_s1 = [c for c in sorted(sampled) if design["stratum_of"][c] == "S1"]
    answer_sampled(root, truth, only=only_s1 + [outside])

    result = import_answers(root, "test")
    text = summarize(result)

    assert len(result["rows"]) == len(only_s1)
    assert any("outside the sample" in p for p in result["problems"])
    assert "NOT ENOUGH" in text and "S5" in text
