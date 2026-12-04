import numpy as np
import pytest
import torch

from placa_synth.plates import ALPHABET
from placa_train.data import decode, encode, to_tensor
from placa_train.export import export
from placa_train.metrics import constrained_decode
from placa_train.model import IMAGE_HEIGHT, IMAGE_WIDTH, NUM_CLASSES, PlateRecognizer


def one_hot(text: str, p: float = 0.9) -> np.ndarray:
    probs = np.full((7, NUM_CLASSES), (1 - p) / (NUM_CLASSES - 1), np.float32)
    for i, ch in enumerate(text):
        probs[i, ALPHABET.index(ch)] = p
    return probs


def test_encode_decode_roundtrip():
    assert decode(encode("BRA2E19")) == "BRA2E19"


def test_model_output_shape():
    out = PlateRecognizer()(torch.zeros(3, 1, IMAGE_HEIGHT, IMAGE_WIDTH))
    assert out.shape == (3, 7, NUM_CLASSES)


def test_to_tensor_resizes_and_scales():
    t = to_tensor(np.full((130, 400, 3), 255, np.uint8))
    assert t.shape == (1, IMAGE_HEIGHT, IMAGE_WIDTH)
    assert t.dtype == torch.float32 and float(t.max()) == pytest.approx(1.0)


# Mirrors the .NET decoder behavior (PlateDecoderDistributionTests).
def test_constrained_decode_passes_valid_plates_through():
    probs = np.stack([one_hot("ABC1234"), one_hot("BRA2E19")])
    assert constrained_decode(probs) == ["ABC1234", "BRA2E19"]


def test_constrained_decode_fixes_letter_digit_swaps():
    probs = one_hot("ABC1234")
    probs[0] = 0.0
    probs[0, ALPHABET.index("0")] = 0.6  # recognizer prefers '0' in a letter slot
    probs[0, ALPHABET.index("O")] = 0.35
    assert constrained_decode(probs[None]) == ["OBC1234"]


def test_constrained_decode_picks_format_from_position_four():
    probs = one_hot("ABC1234")
    probs[4] = 0.0
    probs[4, ALPHABET.index("2")] = 0.40
    probs[4, ALPHABET.index("Z")] = 0.55
    assert constrained_decode(probs[None]) == ["ABC1Z34"]
    probs[4, ALPHABET.index("2")] = 0.55
    probs[4, ALPHABET.index("Z")] = 0.40
    assert constrained_decode(probs[None]) == ["ABC1234"]


def test_export_matches_torch_and_supports_dynamic_batch(tmp_path):
    ckpt = tmp_path / "m.pt"
    torch.save({"model": PlateRecognizer(width=8).state_dict(), "width": 8}, ckpt)
    out = export(ckpt, tmp_path / "m.onnx")

    import onnxruntime as ort

    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    for n in (1, 7):
        probs = session.run(["probs"], {"image": np.random.rand(n, 1, IMAGE_HEIGHT, IMAGE_WIDTH).astype(np.float32)})[0]
        assert probs.shape == (n, 7, NUM_CLASSES)
        assert np.allclose(probs.sum(-1), 1.0, atol=1e-5)


def test_pack_is_deterministic_and_trainable_shape(tmp_path):
    from placa_train.data import PackedBatches
    from placa_train.pack import pack

    pack(tmp_path / "a", count=24, seed=5, workers=1)
    pack(tmp_path / "b", count=24, seed=5, workers=2)
    ia, la = PackedBatches.load(tmp_path / "a")
    ib, lb = PackedBatches.load(tmp_path / "b")
    assert ia.shape == (24, IMAGE_HEIGHT, IMAGE_WIDTH) and ia.dtype == torch.uint8
    assert torch.equal(ia, ib) and torch.equal(la, lb)

    batches = PackedBatches(ia, la, batch_size=10, shuffle=False)
    sizes = [x.shape[0] for x, _ in batches]
    assert sizes == [10, 10, 4]
    x, y = next(iter(batches))
    assert x.shape == (10, 1, IMAGE_HEIGHT, IMAGE_WIDTH) and 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    assert y.shape == (10, 7) and y.dtype == torch.int64


def test_packed_training_runs_end_to_end(tmp_path):
    from placa_train.pack import pack
    from placa_train.train import main

    pack(tmp_path / "data", count=64, seed=1, workers=1)
    out = tmp_path / "run"
    main(["--packed-dir", str(tmp_path / "data"), "--out", str(out), "--batch-size", "16", "--epochs", "1",
          "--val-size", "8", "--eval-every", "2", "--width", "8", "--device", "cpu"])
    assert (out / "best.pt").is_file() and (out / "history.json").is_file()


def test_holdout_fonts_are_disjoint_from_training_fonts():
    from pathlib import Path

    from placa_synth.fonts import PROJECT_FONT_DIR, discover_fonts

    holdout_dir = PROJECT_FONT_DIR.parent / "fonts_holdout"
    train = {Path(f).name for pool in discover_fonts().values() for f in pool}
    holdout = {Path(f).name for pool in discover_fonts(holdout_dir).values() for f in pool}
    assert holdout and not (train & holdout)


def test_training_validates_on_a_separate_packed_set(tmp_path):
    from placa_synth.fonts import PROJECT_FONT_DIR
    from placa_train.pack import pack
    from placa_train.train import main
    import json

    pack(tmp_path / "train", count=48, seed=1, workers=1)
    pack(tmp_path / "val", count=20, seed=2, workers=1, font_dir=PROJECT_FONT_DIR.parent / "fonts_holdout", neutral_style=True)
    out = tmp_path / "run"
    main(["--packed-dir", str(tmp_path / "train"), "--val-packed-dir", str(tmp_path / "val"), "--out", str(out),
          "--batch-size", "16", "--epochs", "1", "--eval-every", "1", "--width", "8", "--device", "cpu"])
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    assert history and "plate_acc_decoded" in history[-1]


def test_pack_marks_completion_and_reruns_cleanly(tmp_path):
    from placa_train.data import PackedBatches
    from placa_train.pack import MARKER, is_complete, pack

    out = tmp_path / "p"
    assert not is_complete(out, 10)
    pack(out, count=30, seed=1, workers=3)
    assert (out / MARKER).is_file()
    assert is_complete(out, 30) and is_complete(out, 10) and not is_complete(out, 31)
    assert len(PackedBatches.load(out)[0]) == 30

    # Re-running with a smaller count must not leave stale shards from the previous run behind.
    pack(out, count=12, seed=1, workers=1)
    assert len(PackedBatches.load(out)[0]) == 12 and not is_complete(out, 30)


def test_pack_uses_every_worker_for_small_counts(tmp_path):
    from placa_train.pack import pack

    pack(tmp_path / "p", count=40, seed=0, workers=4)
    assert len(list((tmp_path / "p").glob("shard_*.npz"))) == 4


def test_is_complete_accepts_legacy_packs_without_marker(tmp_path):
    from placa_train.pack import MARKER, count_samples, is_complete, pack

    out = tmp_path / "p"
    pack(out, count=20, seed=1, workers=2)
    (out / MARKER).unlink()  # what packs from older versions look like
    assert count_samples(out) == 20
    assert is_complete(out, 20) and is_complete(out, 5) and not is_complete(out, 21)


def test_evaluate_accepts_loaders_that_yield_targets_off_the_model_device():
    # The Kaggle run crashed because predictions were moved to the CPU while targets stayed on the GPU.
    # Here both live on the CPU, so this guards the behavior (targets are moved explicitly), not the device mix.
    from placa_train.metrics import evaluate

    model = PlateRecognizer(width=4)
    images = torch.rand(6, 1, IMAGE_HEIGHT, IMAGE_WIDTH)
    targets = torch.randint(0, NUM_CLASSES, (6, 7))
    result = evaluate(model, [(images, targets)], "cpu")
    assert set(result) == {"char_acc", "plate_acc", "plate_acc_decoded"}
