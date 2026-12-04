"""Regenerate notebooks/train_detector_kaggle.ipynb: ``python scripts/build_detector_notebook.py``.

Same cell layout as train_kaggle.ipynb (setup, GPU check, definitions, smoke test, full run) so that
``scripts/check_notebook.py`` can exercise both.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "train_detector_kaggle.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


CELLS = [
    md("""
# Emplaca — treino do detector de placas (Kaggle / Colab)

Gera cenas sintéticas (placas coladas em quadros com ruído, faróis, letreiros e outros distratores), treina o detector (CenterNet compacto, ~0,6 M parâmetros) e exporta `detector.onnx`.

Antes da execução longa roda um **teste rápido** do mesmo caminho de código, com dados minúsculos.

**Antes de rodar**
- Kaggle: *Session options → Accelerator → GPU* e *Internet → On*. Adicione como *Input* o dataset `placa-training` (zip criado por `scripts/bundle.py`).
- Colab: *Runtime → Change runtime type → T4 GPU*; envie o zip para `/content/` e descompacte.
"""),
    code("""
import os, glob, shutil, subprocess, sys, time, json
from pathlib import Path

def run(cmd, **kwargs):
    # Stream output into the cell: a plain subprocess.run does not show its output in Jupyter cells.
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, **kwargs)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


ON_KAGGLE = Path("/kaggle").exists()
WORK = Path("/kaggle/working") if ON_KAGGLE else Path("/content")
PROJECT = WORK / "training"

if not PROJECT.exists():
    # Kaggle mounts dataset inputs read-only, so copy the project to the working directory.
    candidates = glob.glob("/kaggle/input/**/pyproject.toml", recursive=True) + glob.glob("/content/**/pyproject.toml", recursive=True)
    candidates = [c for c in candidates if "placa-synth" in Path(c).read_text(encoding="utf-8")]
    assert candidates, "project not found: add the dataset as input (Kaggle) or upload+unzip it (Colab)"
    shutil.copytree(Path(candidates[0]).parent, PROJECT)

run([sys.executable, "-m", "pip", "install", "-q", "-e", f"{PROJECT}[train]"])
# The editable install is invisible to this already-running kernel (subprocesses see it), so import from source.
sys.path.insert(0, str(PROJECT / "src"))
import importlib
importlib.invalidate_caches()
print("project at", PROJECT)
"""),
    code("""
import torch
N_GPU = torch.cuda.device_count()
print("torch", torch.__version__, "| GPUs:", N_GPU, "| cpus:", os.cpu_count())
for i in range(N_GPU):
    print(f"  cuda:{i}", torch.cuda.get_device_name(i))
if N_GPU == 0:
    print("WARNING: no GPU. Enable the accelerator in the notebook settings.")
"""),
    md("""
## Pipeline
`run_pipeline` gera as cenas de treino e de validação (sementes diferentes), treina numa GPU e exporta o ONNX. Métrica: F1 com IoU ≥ 0,5 e limiar de confiança 0,3, em cenas de validação nunca vistas no treino.

Limite importante: tudo aqui é sintético. O F1 mede a facilidade das cenas geradas, não o desempenho em câmeras reais; valide em imagens reais antes de confiar.
"""),
    code("""
from placa_train.pack import is_complete


def pack(out, count, seed):
    out = Path(out)
    if is_complete(out, count):
        print(out.name, "already generated")
        return
    run([sys.executable, "-m", "placa_train.detector_pack", "--out", str(out), "--count", str(count),
         "--seed", str(seed), "--workers", str(os.cpu_count())])


def find_existing(count):
    # Reuse a finished pack attached as an input dataset (e.g. made from the output of a previous run).
    for path in glob.glob("/kaggle/input/**/packed_scenes", recursive=True):
        if is_complete(Path(path), count):
            return Path(path)
    return None


def run_pipeline(root, count, val_count, epochs, reuse=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    existing = find_existing(count) if reuse else None
    if existing:
        print(f"reusing {existing}")
    scenes = existing or root / "packed_scenes"
    if not existing:
        pack(scenes, count, 0)
    val = root / "packed_scenes_val"
    pack(val, val_count, 20_000_003)

    out = root / "run_detector"
    device = "cuda" if N_GPU else "cpu"
    run([sys.executable, "-u", "-m", "placa_train.detector_train",
         "--packed-dir", str(scenes), "--val-packed-dir", str(val), "--out", str(out),
         "--epochs", str(epochs), "--batch-size", "32", "--lr", "2e-3", "--eval-every", "500", "--device", device])

    last = json.loads((out / "history.json").read_text())[-1]
    print(f"\\nprecision {last['precision']:.4f}  recall {last['recall']:.4f}  f1 {last['f1']:.4f}  mean IoU {last['mean_iou']:.3f}"
          "   (validation scenes, IoU >= 0.5, last evaluation)")
    run([sys.executable, "-m", "placa_train.detector_export", str(out / "best.pt"), "--out", str(root / "models" / "detector.onnx")])
    return last
"""),
    md("""
## 1. Teste rápido
Pipeline inteiro com 300 cenas e 1 época, **na GPU de verdade**: geração, treino, validação, exportação ONNX.
"""),
    code("""
smoke = WORK / "smoke"
run_pipeline(smoke, count=300, val_count=64, epochs=1)
shutil.rmtree(smoke)
print("\\nSMOKE TEST PASSED — starting the full run")
"""),
    md("""
## 2. Execução completa
20 mil cenas de treino, 30 épocas. O arquivo final fica em `models/detector.onnx` (aba *Output*), com `detector.json` descrevendo o contrato.
"""),
    code("""
results = run_pipeline(WORK, count=20_000, val_count=1_000, epochs=30, reuse=True)
for f in sorted((WORK / "models").glob("*")):
    print(f"{f.stat().st_size/1e6:8.2f} MB  {f}")
# Kaggle: baixe de "Output" (ou use "Save Version").  Colab: files.download(...)
"""),
]


def main() -> None:
    notebook = {
        "cells": CELLS,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    OUT.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()
