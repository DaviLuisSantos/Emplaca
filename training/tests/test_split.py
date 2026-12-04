import csv
import json

import pytest

from placa_train.split import assign, build_split, canonical, frame_header_rows, header_overlap, header_rows_by_width

META = ["image_path", "day", "time", "camera", "plate_hint", "hint_format", "width", "height"]
CROPS = ["crop_path", "image_path", "day", "camera", "plate_hint", "hint_format", "det_conf", "x", "y", "w", "h", "crop_w", "crop_h",
         "pred_plate", "pred_prob", "status", "matches_hint"]


def write_dataset(root, hints: list[str], crops_per_frame: int = 1):
    """One frame per hint (``"PLATE"``); hints may repeat. Returns the dataset folder."""
    with (root / "meta.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(META)
        for i, hint in enumerate(hints):
            fmt = "invalid" if canonical(hint) is None else ("legacy" if hint[4].isdigit() else "mercosul")
            w.writerow([f"images/img_{i:06d}.jpg", "2026-09-22", "10:00:00", f"192.168.0.{10 + i % 3}", hint, fmt, 1280, 720])
    with (root / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CROPS)
        for i, hint in enumerate(hints):
            for k in range(crops_per_frame):
                w.writerow([f"crops/crop_{i:06d}_{k}.png", f"images/img_{i:06d}.jpg", "2026-09-22", f"192.168.0.{10 + i % 3}", hint,
                            "mercosul", 0.9, 0, 0, 100, 30, 110, 36, hint, 0.95, "Success", 1])
    return root


def plates(n: int) -> list[str]:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return [f"{letters[i % 26]}{letters[(i // 26) % 26]}{letters[(i // 676) % 26]}{i % 10}{letters[(i * 7) % 26]}{(i // 10) % 10}{(i // 100) % 10}"
            for i in range(n)]


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_canonical_unifies_legacy_and_mercosul_and_rejects_the_rest():
    assert canonical("ABC1234") == canonical("ABC1C34") == "ABC1C34"  # legacy digit 2 -> letter C
    assert canonical("Sem Placa") is None and canonical("RI00D1") is None


def test_assignment_is_deterministic_and_roughly_follows_the_fractions():
    first = [assign(p, 1, (0.7, 0.1, 0.2)) for p in plates(3000)]
    assert first == [assign(p, 1, (0.7, 0.1, 0.2)) for p in plates(3000)]
    share = {s: first.count(s) / len(first) for s in ("train", "val", "test")}
    assert abs(share["train"] - 0.7) < 0.04 and abs(share["val"] - 0.1) < 0.03 and abs(share["test"] - 0.2) < 0.04
    assert first != [assign(p, 2, (0.7, 0.1, 0.2)) for p in plates(3000)]  # another seed, another split


def test_no_plate_is_in_two_splits_and_its_frames_and_crops_stay_together(tmp_path):
    hints = [p for p in plates(120) for _ in range(3)]
    root = write_dataset(tmp_path, hints, crops_per_frame=2)

    build_split(root)

    frames, crops = read(root / "split_frames.csv"), read(root / "split_crops.csv")
    by_plate = {}
    for r in frames + crops:
        assert by_plate.setdefault(r["plate"], r["split"]) == r["split"]
    assert set(by_plate.values()) == {"train", "val", "test"}


def test_a_legacy_plate_and_its_mercosul_form_share_a_split(tmp_path):
    root = write_dataset(tmp_path, ["ABC1234", "ABC1C34"] * 5 + [p for p in plates(60)])

    build_split(root)

    split = {r["plate_hint"]: r["split"] for r in read(root / "split_frames.csv")}
    assert split["ABC1234"] == split["ABC1C34"]


def test_frames_without_a_valid_plate_name_are_left_out(tmp_path):
    root = write_dataset(tmp_path, ["ABC1D23", "Sem Placa", "RI00D1"])

    result = build_split(root)

    assert len(read(root / "split_frames.csv")) == 1 and result["dropped_frames"] == 2


def test_caps_keep_a_stable_subset_per_plate(tmp_path):
    dominant = "QZX0Z00"
    others = plates(80)
    root = write_dataset(tmp_path, [dominant] * 200 + others)

    build_split(root, cap_train=40, cap_eval=10)
    rows = read(root / "split_frames.csv")
    kept = [r for r in rows if r["plate_hint"] == dominant and r["kept"] == "1"]
    limit = 40 if kept and kept[0]["split"] == "train" else 10
    assert len(kept) == limit
    assert all(r["kept"] == "1" for r in rows if r["plate_hint"] != dominant)  # single-image plates are never dropped

    first = {r["image_path"] for r in kept}
    build_split(root, cap_train=40, cap_eval=10)
    assert {r["image_path"] for r in read(root / "split_frames.csv") if r["plate_hint"] == dominant and r["kept"] == "1"} == first


def test_new_images_of_known_plates_and_changed_fractions_never_move_a_plate(tmp_path):
    first = write_dataset(tmp_path, plates(200))
    build_split(first)
    before = {r["plate"]: r["split"] for r in read(first / "split_frames.csv")}

    write_dataset(tmp_path, plates(200) + plates(260)[200:])  # more data, including new plates
    build_split(tmp_path, fractions=(0.5, 0.2, 0.3))  # and different fractions

    after = {r["plate"]: r["split"] for r in read(tmp_path / "split_frames.csv")}
    assert all(after[p] == s for p, s in before.items())
    assert len(after) == 260
    lock = json.loads((tmp_path / "split_lock.json").read_text(encoding="utf-8"))
    assert lock["assignments"] == after | {p: s for p, s in lock["assignments"].items() if p not in after}


def test_fractions_must_make_sense(tmp_path):
    root = write_dataset(tmp_path, ["ABC1D23"])
    with pytest.raises(ValueError):
        build_split(root, fractions=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        build_split(root, fractions=(1.0, 0.0, 0.0))


def test_header_overlap_only_applies_to_the_cameras_that_burn_a_header():
    assert header_overlap(48, 0) and header_overlap(48, 47.9)
    assert not header_overlap(48, 48) and not header_overlap(48, 300)
    assert not header_overlap(0, 0)  # a camera without a header


def test_the_header_is_declared_per_dataset_and_copied_into_every_frame(tmp_path):
    assert header_rows_by_width(tmp_path) == {1280: 48}  # no header.json: the first site's rule
    (tmp_path / "header.json").write_text('{"1280": 48, "1920": 64}', encoding="utf-8")
    assert header_rows_by_width(tmp_path) == {1280: 48, 1920: 64}

    assert frame_header_rows({"width": "1920", "header_rows": "64"}) == 64
    assert frame_header_rows({"width": "1920", "header_rows": "0"}) == 0
    assert frame_header_rows({"width": "1920"}) == 0 and frame_header_rows({"width": "1280"}) == 48  # older tables


def test_crops_starting_inside_the_header_are_never_kept(tmp_path):
    root = write_dataset(tmp_path, plates(40))
    rows = read(root / "crops.csv")
    for i, r in enumerate(rows):
        r["y"] = "10" if i % 2 == 0 else "300"  # half the crops start inside the header text
    with (root / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    build_split(root)

    crops = read(root / "split_crops.csv")
    flagged = [r for r in crops if r["header_overlap"] == "1"]
    assert len(flagged) == 20 and all(r["kept"] == "0" for r in flagged)
    assert all(r["kept"] == "1" for r in crops if r["header_overlap"] == "0")


def test_vehicles_found_to_be_another_split_are_not_kept_anywhere(tmp_path):
    hints = plates(40)
    root = write_dataset(tmp_path, hints)
    leaked = canonical(hints[3])
    (root / "label_fixes.csv").write_text("plate,plate_hint,verdict,plate_correct,correct_split\n"
                                          f"{leaked},{hints[3]},other_split,ZZZ9Z99,test\n", encoding="utf-8")

    build_split(root)

    frames, crops = read(root / "split_frames.csv"), read(root / "split_crops.csv")
    assert [r["kept"] for r in frames if r["plate"] == leaked] == ["0"]
    assert all(r["kept"] == "0" for r in crops if r["plate"] == leaked)
    assert any(r["kept"] == "1" for r in frames if r["plate"] != leaked)
