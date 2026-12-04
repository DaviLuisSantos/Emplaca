import csv
import json

import cv2
import numpy as np
import pytest
import torch

from placa_train import detector_finetune
from placa_train.detector_model import PlateDetector
from placa_train.detector_real import PAD_VALUE, build, letterbox, mask_header, mine_frames
from placa_train.pipeline_yield import compare, load_frames, measure, prepare, read_run

FRAME_COLUMNS = ["image_path", "plate", "split", "kept", "camera", "day", "time", "plate_hint", "hint_format", "width", "height"]
CROP_COLUMNS = ["crop_path", "image_path", "day", "camera", "plate_hint", "hint_format", "det_conf", "x", "y", "w", "h", "crop_w", "crop_h",
                "pred_plate", "pred_prob", "status", "matches_hint"]


def test_letterbox_matches_the_detector_geometry_and_pads_with_gray():
    canvas, scale, pad_x, pad_y = letterbox(np.full((720, 1280), 200, np.uint8))  # 1280x720 -> scale 0.4 -> 512x288, padded 16 rows each side
    assert canvas.shape == (320, 512) and scale == pytest.approx(0.4) and (pad_x, pad_y) == (0, 16)
    assert canvas[0, 0] == PAD_VALUE and canvas[160, 256] == 200 and canvas[319, 0] == PAD_VALUE

    tall, s, px, py = letterbox(np.full((1000, 400), 50, np.uint8))  # taller than wide: limited by height, centered horizontally
    assert s == pytest.approx(0.32) and py == 0 and px == (512 - 128) // 2 and tall[160, 256] == 50


def test_header_is_blanked_only_for_the_cameras_that_burn_it_in():
    frame = np.full((720, 1280), 9, np.uint8)

    masked = mask_header(frame, 48)

    assert masked[:48].max() == 0 and masked[48:].min() == 9
    assert mask_header(frame, 0).min() == 9 and frame.min() == 9  # no header: untouched; the input is never modified


def make_dataset(tmp_path, readings):
    """Frames f0..f3 of one event each. ``readings[frame]`` = list of (box x, y, w, h, reading, probability)."""
    (tmp_path / "images").mkdir()
    (tmp_path / "crops").mkdir()
    with (tmp_path / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FRAME_COLUMNS)
        for i in range(len(readings)):
            cv2.imwrite(str(tmp_path / "images" / f"f{i}.jpg"), np.full((720, 1280), 100 + i, np.uint8))
            w.writerow([f"images/f{i}.jpg", "ABC1D23", "train", 1, "192.168.0.10", "2026-09-22", "10:00:00", "ABC1D23", "mercosul", 1280, 720])
    rows, n = [], 0
    for i, dets in enumerate(readings):
        for x, y, bw, bh, reading, prob in dets:
            n += 1
            cv2.imwrite(str(tmp_path / "crops" / f"c{n}.png"), np.full((30, 90), 128, np.uint8))
            rows.append([f"crops/c{n}.png", f"images/f{i}.jpg", "2026-09-22", "192.168.0.10", "ABC1D23", "mercosul", 0.9, x, y, bw, bh, 90, 30,
                         reading, prob, "Success", 0])
    with (tmp_path / "crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CROP_COLUMNS)
        w.writerows(rows)
    return tmp_path


@pytest.fixture
def fake_recognizer(monkeypatch):
    """The 'recognizer' returns the reading stored for each crop, in the order asked (crops.csv order)."""
    state = {"queue": []}

    def predict(model, images):
        take, state["queue"] = state["queue"][: len(images)], state["queue"][len(images):]
        return [t for t, _ in take], np.array([p for _, p in take])

    monkeypatch.setattr("placa_train.detector_real.predict_onnx", predict)
    return state


def test_mining_keeps_frames_with_a_confirmed_plate_and_skips_ambiguous_ones(tmp_path, fake_recognizer):
    readings = [
        [(100, 200, 90, 30, "ABC1D23", 0.95), (500, 400, 80, 25, "QQQ0Q00", 0.01)],   # f0: confirmed + garbage elsewhere: usable
        [(100, 200, 90, 30, "XYZ9876", 0.95)],                                          # f1: reads another plate: no confirmed plate
        [(100, 200, 90, 30, "ABC1D23", 0.95), (700, 300, 80, 25, "KLM2N45", 0.6)],     # f2: a second readable plate: skip
        [(100, 200, 90, 30, "ABC1D23", 0.3)],                                           # f3: right text but low probability
    ]
    root = make_dataset(tmp_path, readings)
    fake_recognizer["queue"] = [(t, p) for dets in readings for *_, t, p in dets]

    kept, tally = mine_frames(root, tmp_path / "any.onnx", "train")

    assert list(kept) == ["images/f0.jpg"] and kept["images/f0.jpg"] == [(100.0, 200.0, 190.0, 230.0)]
    assert tally == {"usable": 1, "no confirmed plate": 2, "another plausible plate in the frame": 1}


def test_a_second_box_on_the_same_plate_is_not_a_rival(tmp_path, fake_recognizer):
    readings = [[(100, 200, 90, 30, "ABC1D23", 0.95), (105, 203, 88, 28, "ABC1D2Z", 0.4)]]  # near-duplicate of the plate
    root = make_dataset(tmp_path, readings)
    fake_recognizer["queue"] = [(t, p) for dets in readings for *_, t, p in dets]

    kept, tally = mine_frames(root, tmp_path / "any.onnx", "train")

    assert len(kept) == 1 and tally["usable"] == 1


def test_boxes_inside_the_burned_in_header_are_ignored(tmp_path, fake_recognizer):
    readings = [[(100, 200, 90, 30, "ABC1D23", 0.95), (300, 5, 200, 30, "ABC1D23", 0.9)]]  # the second box sits on the header text
    root = make_dataset(tmp_path, readings)
    fake_recognizer["queue"] = [("ABC1D23", 0.95)]  # only the header-free crop is read

    kept, _ = mine_frames(root, tmp_path / "any.onnx", "train")

    assert kept["images/f0.jpg"] == [(100.0, 200.0, 190.0, 230.0)]


def test_build_writes_detector_scenes_with_boxes_in_letterboxed_coordinates(tmp_path, fake_recognizer):
    readings = [[(100, 200, 90, 30, "ABC1D23", 0.95)]]
    root = make_dataset(tmp_path, readings)
    fake_recognizer["queue"] = [("ABC1D23", 0.95)]

    result = build(root, tmp_path / "any.onnx", tmp_path / "out", "train")

    z = np.load(tmp_path / "out" / "shard_0000.npz")
    assert result == {"frames": 1, "plates": 1, "tally": {"usable": 1}}
    assert z["images"].shape == (1, 320, 512) and z["counts"][0] == 1
    # frame 1280x720 -> scale 0.4, pad (0, 16): box (100,200,190,230) -> (40, 96, 76, 108)
    assert z["boxes"][0, 0].tolist() == pytest.approx([40.0, 96.0, 76.0, 108.0])
    assert z["images"][0, 5, 100] == 114 and z["images"][0, 25, 100] == 0 and z["images"][0, 200, 100] == 100  # pad, blanked header, scene


# --- the detector fine-tuning, tiny end to end ----------------------------------------------------------------------------------

def test_a_tiny_detector_finetune_runs_and_exports(tmp_path):
    rng = np.random.default_rng(0)

    def shards(folder, n):
        folder.mkdir(parents=True)
        boxes = np.zeros((n, 4, 4), np.float32)
        boxes[:, 0] = [100, 100, 160, 120]
        np.savez(folder / "shard_0000.npz", images=rng.integers(0, 255, (n, 320, 512), dtype=np.uint8), boxes=boxes,
                 counts=np.ones(n, np.uint8), labels=np.ones(n, np.uint8))

    shards(tmp_path / "real" / "train", 8)
    shards(tmp_path / "real" / "val", 4)
    shards(tmp_path / "synth", 8)
    shards(tmp_path / "synth_val", 4)
    base = tmp_path / "base.pt"
    torch.save({"model": PlateDetector(width=8).state_dict(), "width": 8}, base)
    out = tmp_path / "run"

    detector_finetune.main(["--base", str(base), "--real", str(tmp_path / "real"), "--synth", str(tmp_path / "synth"),
                            "--val-synth", str(tmp_path / "synth_val"), "--out", str(out), "--epochs", "2", "--epoch-size", "16",
                            "--batch-size", "8", "--threads", "2"])

    state = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "finished" and [h["epoch"] for h in state["history"]] == [1, 2]
    assert state["columns"][0][0] == "f1_real" and (out / "detector_candidate.onnx").is_file()


# --- pipeline yield -------------------------------------------------------------------------------------------------------------

def yield_dataset(tmp_path):
    (tmp_path / "images").mkdir()
    with (tmp_path / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FRAME_COLUMNS)
        for i, cam in enumerate(["10", "10", "11", "11"]):
            (tmp_path / "images" / f"f{i}.jpg").write_bytes(b"x")
            w.writerow([f"images/f{i}.jpg", "A", "test", 1, f"192.168.0.{cam}", "d", "t", "ABC1D23", "mercosul", 1280, 720])
        w.writerow(["images/other.jpg", "B", "train", 1, "192.168.0.10", "d", "t", "XYZ9876", "legacy", 1280, 720])
    return tmp_path


def plate(text, p, det=0.9):
    return {"plate": text, "probability": p, "detection": det, "status": "Success", "box": {"x": 0, "y": 0, "width": 10, "height": 5}}


def test_prepare_links_only_the_kept_frames_of_the_split(tmp_path):
    root = yield_dataset(tmp_path)

    folder = prepare(root, "test")

    assert sorted(p.name for p in folder.iterdir()) == ["f0.jpg", "f1.jpg", "f2.jpg", "f3.jpg"]


def test_measure_counts_yield_boxes_and_confident_reads(tmp_path):
    frames = load_frames(yield_dataset(tmp_path), "test")
    run = {"f0.jpg": [plate("ABC1D23", 0.97), plate("QQQ0Q00", 0.01)],       # yield, 2 boxes, one confident right read
           "f1.jpg": [plate("ABC1D28", 0.95)],                               # a confident WRONG read: no yield
           "f2.jpg": [],                                                      # nothing found
           "f3.jpg": [plate("ABC1D23", 0.4)]}                                 # right text but p < 0.5: no yield

    m = measure(frames, run)

    assert m["frames"] == 4 and m["yield"] == 0.25 and m["boxes_per_frame"] == 1.0
    assert (m["confident_reads"], m["confident_right"]) == (2, 1) and m["frames_with_box"] == 0.75
    assert m["per_camera"] == {"10": (1, 2), "11": (0, 2)}


def test_compare_reports_both_detectors_and_what_only_one_yields(tmp_path):
    frames = load_frames(yield_dataset(tmp_path), "test")
    old = {"f0.jpg": [plate("ABC1D23", 0.97)], "f1.jpg": [], "f2.jpg": [plate("QQQ0Q00", 0.01)] * 3, "f3.jpg": []}
    new = {"f0.jpg": [plate("ABC1D23", 0.97)], "f1.jpg": [plate("ABC1D23", 0.9)], "f2.jpg": [], "f3.jpg": []}

    text = compare(frames, [old, new], ["old", "new"])

    assert "only old yields: 0 | only new yields: 1 | both: 1" in text
    assert "old" in text and "new" in text and "yield per camera" in text


def test_read_run_normalizes_windows_paths(tmp_path):
    (tmp_path / "r.jsonl").write_text(json.dumps({"file": "a\\b\\f0.jpg", "plates": []}) + "\n\n", encoding="utf-8")

    assert read_run(tmp_path / "r.jsonl") == {"f0.jpg": []}
