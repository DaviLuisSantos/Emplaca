"""Evaluate recognizer models on the crops a person verified (the stratified test sample of ``placa_train.review``).

    python -m placa_train.evalreal data/real --models models/recognizer.onnx data/finetune/run1/recognizer_candidate.onnx

The sample design (strata chosen by the old model) is fixed, so the same answers evaluate ANY model: weights and confidence
intervals come from ``review.estimate_with_interval``. Models are run through ONNX Runtime, the path the product uses.
The test set is frozen: use this to measure, never to pick hyperparameters.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort

from placa_synth.plates import ALPHABET

from .metrics import constrained_decode
from .realdata import load_gray_crop
from .review import estimate_with_interval, import_answers


def predict_onnx(model: Path, images: np.ndarray, batch: int = 128) -> tuple[list[str], np.ndarray]:
    """Decoded plate text and its joint probability (product of the chosen characters' probabilities) per image."""
    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    texts: list[str] = []
    joint: list[float] = []
    for start in range(0, len(images), batch):
        x = (images[start:start + batch].astype(np.float32) / 255.0)[:, None]
        probs = session.run(["probs"], {"image": x})[0]
        for text, p in zip(constrained_decode(probs), probs):
            texts.append(text)
            joint.append(float(np.prod([p[k, ALPHABET.index(c)] for k, c in enumerate(text)])))
    return texts, np.asarray(joint)


def evaluate_model(dataset: Path, model: Path, split: str = "test", answers: Path | None = None) -> dict:
    result = import_answers(dataset, split, answers)
    design = result["design"]
    if not design:
        raise SystemExit("evalreal needs a stratified sample (review build --sample N) and its answers")
    rows = result["rows"]
    texts, joint = predict_onnx(model, np.stack([load_gray_crop(dataset / r["crop_path"]) for r in rows]))
    scored = [{**r, "pred_plate": t, "pred_prob": f"{p:.6f}"} for r, t, p in zip(rows, texts, joint)]
    return {"estimates": estimate_with_interval(scored, design), "answered": len(rows), "problems": result["problems"]}


def report(dataset: Path, models: list[Path], split: str = "test", answers: Path | None = None) -> str:
    results = [(m, evaluate_model(dataset, m, split, answers)) for m in models]
    rows = [("accuracy", "exact on readable plates"), ("conf_accuracy", "exact when p >= 0.9"), ("conf_coverage", "share of crops with p >= 0.9"),
            ("notplate", "crops that are not plates (detector)")]
    lines = [f"verified crops answered: {results[0][1]['answered']} (stratified sample; every number has a 95% interval)"]
    for m, r in results:
        lines.append(f"\n{m.name}  [{m.parent.name}]")
        for key, label in rows:
            v, lo, hi = r["estimates"][key]
            lines.append(f"  {label:<38} {v:6.1%}   ({lo:.1%} to {hi:.1%})")
    if len(results) >= 2:
        last = results[-1][1]["estimates"]["accuracy"][0]
        lines.append("")
        for m, r in results[:-1]:
            before = r["estimates"]["accuracy"][0]
            lines.append(f"change in exact accuracy vs {m.parent.name}/{m.name}: {before:.1%} -> {last:.1%}  ({(last - before) * 100:+.1f} points)")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate recognizer ONNX models on the human-verified crops.")
    p.add_argument("dataset", type=Path)
    p.add_argument("--models", type=Path, nargs="+", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--answers", type=Path, default=None)
    args = p.parse_args()
    print(report(args.dataset, args.models, args.split, args.answers))


if __name__ == "__main__":
    main()
