import csv
import json
import random

import cv2
import numpy as np
import pytest
import torch

from placa_train import detector_finetune, tiled_mining as tm
from placa_train.detector_model import PlateDetector
from placa_train.realdata import select_real

FRAME_COLUMNS = ["image_path", "plate", "split", "kept", "camera", "day", "time", "plate_hint", "hint_format", "width", "height"]
CROP_COLUMNS = ["crop_path", "image_path", "day", "camera", "plate_hint", "hint_format", "det_conf", "x", "y", "w", "h", "crop_w", "crop_h",
                "pred_plate", "pred_prob", "status", "matches_hint"]


def plate(text, prob, box, det=0.9):
    x, y, w, h = box
    return {"plate": text, "probability": prob, "detection": det, "status": "Success", "box": {"x": x, "y": y, "width": w, "height": h}}


def test_window_contains_the_box_and_stays_inside_the_frame():
    rng = random.Random(0)
    for _ in range(50):
        box = (900.0, 500.0, 960.0, 530.0)
        x0, y0 = tm._window(rng, 1280, 720, box)
        assert 0 <= x0 <= 1280 - tm.TILE_WIDTH and 0 <= y0 <= 720 - tm.TILE_HEIGHT
        assert x0 <= box[0] and box[2] <= x0 + tm.TILE_WIDTH and y0 <= box[1] and box[3] <= y0 + tm.TILE_HEIGHT


def test_scene_maps_boxes_to_the_tile_scale_and_rejects_a_plate_cut_by_the_window_border():
    gray = np.full((720, 1280), 90, np.uint8)

    scene = tm._scene(gray, 600, 300, [(700.0, 400.0, 780.0, 430.0)])  # fully inside the window at (600, 300)
    image, boxes, count = scene
    assert image.shape == (320, 512) and count == 1
    assert boxes[0].tolist() == pytest.approx([80.0, 80.0, 144.0, 104.0])   # (700-600)*0.8, (400-300)*0.8, ...

    assert tm._scene(gray, 600, 300, [(1200.0, 400.0, 1300.0, 430.0)]) is None  # cut by the right border of the window... and the frame
    image, boxes, count = tm._scene(gray, 0, 0, [(1000.0, 500.0, 1060.0, 520.0)])  # entirely outside the window: a clean negative
    assert count == 0 and not boxes.any()


def make_dataset(tmp_path, with_rival=False):
    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "f0.jpg"), np.full((720, 1280), 120, np.uint8))
    cv2.imwrite(str(tmp_path / "images" / "f1.jpg"), np.full((720, 1280), 130, np.uint8))
    with (tmp_path / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FRAME_COLUMNS)
        for i in (0, 1):
            w.writerow([f"images/f{i}.jpg", "P1", "train", 1, "192.168.0.12", "2026-09-22", "10:00:00", "ABC1D23", "mercosul", 1280, 720])
    run = {
        "f0.jpg": [plate("ABC1D23", 0.95, (700, 400, 80, 26)),                    # a confirmed small plate
                   plate("QQQ0Q00", 0.01, (1100, 100, 70, 22))],                   # garbage
        "f1.jpg": [plate("XYZ9876", 0.9, (300, 300, 80, 26))],                    # reads another plate: no confirmed plate
    }
    if with_rival:
        run["f0.jpg"].append(plate("KLM2N45", 0.6, (200, 600, 80, 26)))           # a second plausible plate
    (tmp_path / "run.jsonl").write_text("\n".join(json.dumps({"file": f"x\\{n}", "plates": p}) for n, p in run.items()), encoding="utf-8")
    with (tmp_path / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CROP_COLUMNS)
        w.writerow(["crops/c1.png", "images/f0.jpg", "d", "cam", "ABC1D23", "mercosul", 0.9, 1100, 100, 70, 22, 80, 30, "QQQ0Q00", 0.01, "Success", 0])
    return tmp_path


def test_confirm_keeps_frames_with_a_confirmed_plate_and_no_rival(tmp_path):
    root = make_dataset(tmp_path)
    usable, tally = tm.confirm(tm.load_frames(root, "train"), tm.read_run(root / "run.jsonl"))
    assert list(usable) == ["f0.jpg"] and len(usable["f0.jpg"][0]) == 1 and tally == {"usable": 1, "no confirmed plate": 1}

    root2 = make_dataset(tmp_path / "rival", with_rival=True) if (tmp_path / "rival").mkdir() is None else None
    usable2, tally2 = tm.confirm(tm.load_frames(root2, "train"), tm.read_run(root2 / "run.jsonl"))
    assert usable2 == {} and tally2["another plausible plate in the frame"] == 1


def test_scenes_contain_whole_frame_tile_and_negative_samples_with_the_plate_labeled(tmp_path):
    root = make_dataset(tmp_path)

    summary = tm.build_scenes(root, "train", root / "run.jsonl", tmp_path / "out", negatives_per_positive=1.0)

    z = np.load(tmp_path / "out" / "shard_0000.npz")
    assert summary["frames"] == 1 and summary["scenes"] == len(z["images"]) >= 3 and z["images"].shape[1:] == (320, 512)
    assert z["counts"][0] == 1                      # the whole-frame scene comes first and carries the plate
    assert 1 in z["counts"][1:] and 0 in z["counts"] # a tile with the plate and a plate-free tile
    # whole frame: scale 0.4, pad (0, 16): box (700, 400, 780, 426) -> (280, 176, 312, 186.4)
    assert z["boxes"][0, 0].tolist() == pytest.approx([280.0, 176.0, 312.0, 186.4], abs=0.1)
    # in every scene with a plate, the box covers pixels of the scene (it lies inside the 512x320 canvas)
    for boxes, count in zip(z["boxes"], z["counts"]):
        for x1, y1, x2, y2 in boxes[:count]:
            assert 0 <= x1 < x2 <= 512 and 0 <= y1 < y2 <= 320


def test_crops_are_new_only_capped_per_plate_and_flag_the_ones_that_read_the_name(tmp_path):
    root = make_dataset(tmp_path)

    result = tm.build_crops(root, {"train": root / "run.jsonl"})

    rows = list(csv.DictReader((root / "split_crops_tiled.csv").open(encoding="utf-8")))
    # f0: the garbage box at (1100,100,70,22) already exists in crops.csv -> skipped; the plate and f1's box are new
    assert result["crops"] == len(rows) == 2 and all((root / r["crop_path"]).is_file() for r in rows)
    assert {r["pred_plate"] for r in rows} == {"ABC1D23", "XYZ9876"} and all(r["kept"] == "1" for r in rows)
    assert result["kept_reading_the_name"] == 1
    assert list(rows[0]) == tm.TILED_CROP_COLUMNS


def test_the_per_plate_cap_limits_the_extra_crops(tmp_path):
    root = make_dataset(tmp_path)
    many = [plate("ABC1D23", 0.9, (10 * i % 900, 20 * (i % 20), 60, 20)) for i in range(40)]
    (root / "run.jsonl").write_text(json.dumps({"file": "f0.jpg", "plates": many}), encoding="utf-8")

    result = tm.build_crops(root, {"train": root / "run.jsonl"})

    assert result["kept"] == tm.CAP_PER_PLATE and result["crops"] > tm.CAP_PER_PLATE


def test_select_real_can_read_extra_tables(tmp_path):
    root = make_dataset(tmp_path)
    (root / "crops_tiled").mkdir(exist_ok=True)
    with (root / "split_crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(tm.TILED_CROP_COLUMNS)
        w.writerow(["crops/a.png", "images/f0.jpg", "P1", "train", 1, 0, "c", "d", "ABC1D23", 0.9, 80, 30, "ABC1D23", 0.9, 1])
    tm.build_crops(root, {"train": root / "run.jsonl"})

    assert len(select_real(root, "train")) == 1
    assert len(select_real(root, "train", tables=("split_crops.csv", "split_crops_tiled.csv"))) == 3


def test_the_detector_finetune_pools_several_real_sources(tmp_path):
    rng = np.random.default_rng(0)

    def shards(folder, n):
        folder.mkdir(parents=True)
        boxes = np.zeros((n, 4, 4), np.float32)
        boxes[:, 0] = [100, 100, 160, 120]
        np.savez(folder / "shard_0000.npz", images=rng.integers(0, 255, (n, 320, 512), dtype=np.uint8), boxes=boxes,
                 counts=np.ones(n, np.uint8), labels=np.ones(n, np.uint8))

    for src in ("realA", "realB"):
        shards(tmp_path / src / "train", 4)
        shards(tmp_path / src / "val", 2)
    shards(tmp_path / "synth", 8)
    shards(tmp_path / "synth_val", 4)
    base = tmp_path / "base.pt"
    torch.save({"model": PlateDetector(width=8).state_dict(), "width": 8}, base)

    detector_finetune.main(["--base", str(base), "--real", str(tmp_path / "realA"), str(tmp_path / "realB"),
                            "--synth", str(tmp_path / "synth"), "--val-synth", str(tmp_path / "synth_val"), "--out", str(tmp_path / "run"),
                            "--epochs", "1", "--epoch-size", "16", "--batch-size", "8", "--threads", "2"])

    state = json.loads((tmp_path / "run" / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "finished" and state["config"]["real_train_frames"] == 8 and state["config"]["real_val_frames"] == 4
