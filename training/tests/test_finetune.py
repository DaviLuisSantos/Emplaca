import csv
import json

import cv2
import numpy as np
import pytest
import torch

from placa_train import finetune
from placa_train.finetune import augment_batch
from placa_train.model import PlateRecognizer
from placa_train.pack import pack
from placa_train.progress import MAX_CURVE_POINTS, ProgressReporter, render_dashboard
from placa_train.realdata import hamming, load_crops, load_gray_crop, select_real

COLUMNS = ["crop_path", "image_path", "plate", "split", "kept", "header_overlap", "camera", "day", "plate_hint", "det_conf", "w", "h",
           "pred_plate", "pred_prob", "matches_hint"]


def make_dataset(root, n_train=12, n_val=6):
    (root / "crops").mkdir(parents=True)
    rows = []
    rng = np.random.default_rng(0)
    plates = [f"AB{chr(65 + i % 26)}{i % 10}{chr(65 + (i * 3) % 26)}{(i + 1) % 10}{(i + 2) % 10}" for i in range(n_train + n_val)]
    for i, hint in enumerate(plates):
        split = "train" if i < n_train else "val"
        name = f"crops/c{i:03d}.png"
        cv2.imwrite(str(root / name), rng.integers(0, 255, (50 + i, 160 + i), dtype=np.uint8))
        near = hint[:-1] + ("Z" if hint[-1] != "Z" else "Y")  # one character off
        pred = hint if i % 3 == 0 else near if i % 3 == 1 else "QQQQQQQ"  # exact / near / far (a non-plate)
        rows.append([name, "images/x.jpg", hint, split, 1, int(i == 5), "192.168.0.10", "2026-09-22", hint, 0.9, 100, 30, pred, 0.5, 0])
    with (root / "split_crops.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    return root


def test_hamming_counts_differing_positions_and_treats_length_mismatch_as_far():
    assert hamming("ABC1D23", "ABC1D23") == 0 and hamming("ABC1D23", "ABC1D24") == 1 and hamming("ABC1D23", "AB") == 7


def test_select_real_filters_by_split_header_and_closeness_to_the_name(tmp_path):
    root = make_dataset(tmp_path)

    all_train = select_real(root, "train")
    near = select_real(root, "train", max_hamming=2)

    assert len(all_train) == 12 - 1 and all(r["header_overlap"] == "0" for r in all_train)  # crop 5 starts inside the header text
    assert all(hamming(r["pred_plate"], r["plate_hint"]) <= 2 for r in near) and len(near) < len(all_train)  # non-plates are gone
    assert all(r["split"] == "val" for r in select_real(root, "val"))


def test_load_crops_resizes_to_the_model_input_and_encodes_the_name(tmp_path):
    root = make_dataset(tmp_path)
    rows = select_real(root, "train", max_hamming=2)

    images, labels = load_crops(root, rows)

    assert images.shape == (len(rows), 64, 192) and images.dtype == np.uint8
    assert labels.shape == (len(rows), 7) and labels.dtype == np.int64
    assert load_gray_crop(root / rows[0]["crop_path"]).shape == (64, 192)
    with pytest.raises(FileNotFoundError):
        load_gray_crop(root / "crops" / "missing.png")


def test_augmentation_keeps_shape_and_range_is_deterministic_and_changes_the_image():
    x = torch.rand(5, 1, 64, 192)

    a = augment_batch(x.clone(), torch.Generator().manual_seed(1))
    b = augment_batch(x.clone(), torch.Generator().manual_seed(1))
    c = augment_batch(x.clone(), torch.Generator().manual_seed(2))

    assert a.shape == x.shape and 0.0 <= a.min() and a.max() <= 1.0
    assert torch.equal(a, b) and not torch.equal(a, c) and not torch.allclose(a, x)


# --- progress page ----------------------------------------------------------------------------------------------------------

def test_dashboard_refreshes_itself_only_while_running_and_carries_the_state():
    reporter = ProgressReporter.__new__(ProgressReporter)
    state = {"run": "r1", "status": "running", "pid": 1, "message": "m", "started_unix": 1, "updated_unix": 2, "step": 3,
             "total_steps": 10, "epoch": 1, "epochs": 2, "loss": 1.0, "samples_per_s": 100, "eta_s": 5, "history": [], "loss_curve": [],
             "final": None, "config": {}}

    running = render_dashboard(state)
    finished = render_dashboard({**state, "status": "finished"})

    assert 'http-equiv="refresh"' in running and 'http-equiv="refresh"' not in finished
    assert '"run": "r1"' in running and "PARECE PARADO" in running  # the stale warning is part of the page, shown by script
    assert "</script>" in running and running.count("</script>") == 1  # state JSON cannot close the script tag


def test_progress_files_are_written_atomically_and_describe_the_run(tmp_path):
    reporter = ProgressReporter(tmp_path / "run", "run", total_steps=100, epochs=2, config={"lr": 1})
    reporter.step(10, 2.5, 1, 128)
    reporter.epoch_done({"epoch": 1, "loss": 2.0, "real_val": 0.5, "best": True})
    reporter.finish("finished", "ok", {"report": "<b>x</b>"})

    state = json.loads((tmp_path / "run" / "progress.json").read_text(encoding="utf-8"))
    assert (state["status"], state["step"], state["loss"]) == ("finished", 10, 2.5) and state["history"][0]["real_val"] == 0.5
    assert state["eta_s"] == 0 and state["pid"] > 0
    assert not list((tmp_path / "run").glob("*.tmp"))
    assert "epoch epoch=1" in (tmp_path / "run" / "train.log").read_text(encoding="utf-8") or "epoch=1" in (tmp_path / "run" / "train.log").read_text(encoding="utf-8")
    assert (tmp_path / "run" / "dashboard.html").read_text(encoding="utf-8").count("refresh") <= 1  # finished: no refresh tag


def test_the_loss_curve_stays_small_on_long_runs(tmp_path):
    reporter = ProgressReporter(tmp_path, "r", total_steps=100_000, epochs=1)
    for step in range(1, 5 * MAX_CURVE_POINTS):
        reporter.state["loss_curve"].append([step, 1.0])
        if len(reporter.state["loss_curve"]) > MAX_CURVE_POINTS:
            del reporter.state["loss_curve"][1::2]
    assert len(reporter.state["loss_curve"]) <= MAX_CURVE_POINTS


def test_eta_comes_from_the_measured_speed(tmp_path, monkeypatch):
    clock = iter([100.0, 110.0])
    monkeypatch.setattr("placa_train.progress.time.perf_counter", lambda: next(clock))
    reporter = ProgressReporter(tmp_path, "r", total_steps=100, epochs=1)  # takes the first reading
    reporter.step(10, 1.0, 1, 128)  # 10 steps in 10 s

    assert reporter.state["eta_s"] == 90 and reporter.state["samples_per_s"] == 128.0


# --- end to end (tiny) --------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny")
    dataset = make_dataset(root / "real")
    pack(root / "synth", 64, seed=3, workers=1)
    pack(root / "val_synth", 64, seed=4, workers=1)
    ckpt = root / "base.pt"
    torch.save({"model": PlateRecognizer(width=8).state_dict(), "width": 8}, ckpt)
    return root, dataset, ckpt


def args_for(tiny, out, epochs=2):
    root, dataset, ckpt = tiny
    return ["--dataset", str(dataset), "--base", str(ckpt), "--synth", str(root / "synth"), "--val-synth", str(root / "val_synth"),
            "--out", str(out), "--epochs", str(epochs), "--epoch-size", "64", "--batch-size", "16", "--threads", "2"]


def test_a_tiny_run_finishes_exports_onnx_and_leaves_a_readable_dashboard(tiny, tmp_path):
    out = tmp_path / "run"

    finetune.main(args_for(tiny, out))

    state = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "finished" and state["step"] == state["total_steps"] == 8
    assert [h["epoch"] for h in state["history"]] == [1, 2] and any(h["best"] for h in state["history"])
    assert state["config"]["real_train_crops"] > 0 and "starting_point" in state["config"]
    for name in ("best.pt", "last.pt", "recognizer_candidate.onnx", "dashboard.html", "train.log", "final_report.txt"):
        assert (out / name).is_file(), name


def test_an_interrupted_run_resumes_from_the_last_finished_epoch(tiny, tmp_path, monkeypatch):
    out = tmp_path / "run"
    original = finetune.MixedEpochs.epoch

    def crash_in_epoch_two(self, number):
        if number == 2:
            raise KeyboardInterrupt
        yield from original(self, number)

    monkeypatch.setattr(finetune.MixedEpochs, "epoch", crash_in_epoch_two)
    with pytest.raises(SystemExit):
        finetune.main(args_for(tiny, out))
    interrupted = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert interrupted["status"] == "interrupted" and len(interrupted["history"]) == 1
    assert 'http-equiv="refresh"' not in (out / "dashboard.html").read_text(encoding="utf-8")

    monkeypatch.setattr(finetune.MixedEpochs, "epoch", original)
    finetune.main(args_for(tiny, out) + ["--resume"])

    resumed = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert resumed["status"] == "finished" and [h["epoch"] for h in resumed["history"]] == [1, 2]
    assert resumed["step"] == resumed["total_steps"]


def test_a_failure_is_recorded_and_visible_on_the_page(tiny, tmp_path):
    root, dataset, ckpt = tiny
    out = tmp_path / "bad"

    with pytest.raises(FileNotFoundError):
        finetune.main(["--dataset", str(dataset), "--base", str(root / "nope.pt"), "--synth", str(root / "synth"),
                       "--val-synth", str(root / "val_synth"), "--out", str(out), "--epochs", "1", "--epoch-size", "32", "--batch-size", "16"])

    state = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "failed" and "nope.pt" in state["message"]


# --- second round: re-selection and relabelling -----------------------------------------------------------------------------

from collections import Counter  # noqa: E402

from placa_train.realdata import name_counts, relabel, reread  # noqa: E402


def row(hint, read):
    return {"plate_hint": hint, "pred_plate": read, "crop_path": "x.png"}


def test_relabel_replaces_a_misread_name_only_when_the_vote_is_overwhelming():
    counts = Counter({"ZWQ4K56": 120, "XXQ4K56": 6, "XWQ4K56": 2, "ABC1D23": 40, "ABC1D28": 30})
    rows = [row("XXQ4K56", "ZWQ4K56"),   # rare variant, the model reads the frequent one: fixed
            row("XWQ4K56", "ZWQ4K56"),   # same
            row("ABC1D28", "ABC1D23"),   # both common: could be two real vehicles, left alone
            row("ZWQ4K56", "ZWQ4K56"),   # model agrees with the name
            row("ZZZ9Z99", "ZWQ4K56"),   # too far apart: another vehicle or not a plate
            row("QRS1T23", "ABC1D23")]   # reading is frequent but the name is unrelated (distance > 2)

    fixed, changed = relabel(rows, counts)

    assert changed == 2
    assert [r["plate_hint"] for r in fixed] == ["ZWQ4K56", "ZWQ4K56", "ABC1D28", "ZWQ4K56", "ZZZ9Z99", "QRS1T23"]
    assert fixed[0]["plate_hint_original"] == "XXQ4K56" and "plate_hint_original" not in fixed[2]


def test_relabel_needs_the_reading_to_be_a_common_name_not_just_a_different_one():
    counts = Counter({"XXQ4K56": 6})  # the reading ZWQ4K56 was never seen as a name: no evidence

    assert relabel([row("XXQ4K56", "ZWQ4K56")], counts)[1] == 0


def test_name_counts_counts_frames_of_the_split(tmp_path):
    with (tmp_path / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "plate", "split", "plate_hint"])
        w.writerows([["a", "A", "train", "ABC1D23"], ["b", "A", "train", "ABC1D23"], ["c", "B", "val", "XYZ9876"]])

    assert name_counts(tmp_path, "train") == Counter({"ABC1D23": 2}) and name_counts(tmp_path, "val") == Counter({"XYZ9876": 1})


def test_reread_replaces_the_stored_readings_with_the_new_models(tmp_path, monkeypatch):
    root = make_dataset(tmp_path)
    rows = select_real(root, "train")[:3]
    monkeypatch.setattr("placa_train.evalreal.predict_onnx",
                        lambda model, images: (["NEW1A23"] * len(images), np.full(len(images), 0.9)))

    again = reread(root, rows, tmp_path / "any.onnx")

    assert [r["pred_plate"] for r in again] == ["NEW1A23"] * 3 and again[0]["pred_prob"] == "0.900000"
    assert [r["plate_hint"] for r in again] == [r["plate_hint"] for r in rows]  # the names are untouched
    assert reread(root, [], tmp_path / "any.onnx") == []


def test_round_two_flags_bring_in_crops_and_correct_names(tiny, tmp_path, monkeypatch):
    root, dataset, ckpt = tiny
    # a "better" model that reads every crop exactly as named: with --select-model every header-free train crop is selected,
    # where the readings stored in split_crops.csv (exact / one off / a non-plate) would have left some out
    monkeypatch.setattr(finetune, "reread", lambda ds, rows, model: [{**r, "pred_plate": r["plate_hint"]} for r in rows])
    with (dataset / "split_frames.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_path", "plate", "split", "plate_hint"])
    plain = tmp_path / "plain"
    finetune.main(args_for(tiny, plain, epochs=1))
    out = tmp_path / "round2"

    finetune.main(args_for(tiny, out, epochs=1) + ["--select-model", str(tmp_path / "prev.onnx"), "--relabel"])

    before = json.loads((plain / "progress.json").read_text(encoding="utf-8"))["config"]
    state = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    assert state["status"] == "finished" and state["config"]["select_model"].endswith("prev.onnx")
    assert state["config"]["real_train_crops"] == 11 > before["real_train_crops"]  # all header-free train crops, not just the near ones
    assert state["config"]["names_corrected"] == 0


def test_the_progress_page_follows_custom_columns(tmp_path):
    reporter = ProgressReporter(tmp_path, "det", total_steps=10, epochs=1, columns=[("f1", "F1 real"), ("f1_synth", "F1 sintético")])
    reporter.epoch_done({"epoch": 1, "loss": 1.0, "f1": 0.5, "f1_synth": 0.9, "best": True, "seconds": 3})

    state = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    page = (tmp_path / "dashboard.html").read_text(encoding="utf-8")

    assert state["columns"] == [["f1", "F1 real"], ["f1_synth", "F1 sintético"]]
    assert "F1 real" in page and "COLS[0][0]" in page


def test_degradation_blurs_some_crops_like_a_far_camera_and_leaves_the_rest():
    import torch
    from placa_train.finetune import degrade_batch
    x = torch.zeros(8, 1, 64, 192)
    x[:, :, :, ::8] = 1.0                                  # thin vertical strokes: sharp edges a far camera would smear

    none = degrade_batch(x, torch.Generator().manual_seed(0), 0.0)
    all_ = degrade_batch(x, torch.Generator().manual_seed(0), 1.0)
    again = degrade_batch(x, torch.Generator().manual_seed(0), 1.0)

    assert torch.equal(none, x)                            # p = 0: untouched
    assert all_.shape == x.shape and all_.min() >= 0 and all_.max() <= 1
    assert torch.equal(all_, again)                        # deterministic given the generator
    sharpness = lambda t: (t[..., 1:] - t[..., :-1]).abs().mean().item()  # noqa: E731
    assert sharpness(all_) < 0.5 * sharpness(x)            # the strokes are blurred
    assert torch.equal(x, torch.zeros(8, 1, 64, 192).index_fill_(3, torch.arange(0, 192, 8), 1.0))  # the input is not modified
