"""Regenerate notebooks/train_kaggle.ipynb: ``python scripts/build_notebook.py``.

The notebook is generated so its code can be reviewed as plain Python here instead of as JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "notebooks" / "train_kaggle.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


CELLS = [
    md("""
# Emplaca — treino do reconhecedor (Kaggle / Colab)

Gera o dataset sintético na própria sessão, treina **duas larguras do reconhecedor em paralelo** (24 e 32; o modelo atual tem 16), uma por GPU se houver duas, e compara as duas em fontes que nunca aparecem no treino. Só dados sintéticos: nenhuma imagem real é usada aqui; o ajuste fino com imagens reais é feito localmente a partir dos `base_w*.pt`.

Antes da execução longa roda um **teste rápido (~2 min)** do mesmo caminho de código, com dados minúsculos, para que um erro de GPU apareça em minutos e não depois de uma hora de geração.

**Antes de rodar**
- Kaggle: *Session options → Accelerator → GPU T4 x2* e *Internet → On*. Adicione como *Input* o dataset `placa-training` (zip criado por `scripts/bundle.py`).
- Colab: *Runtime → Change runtime type → T4 GPU* (uma GPU: os dois treinos rodam em sequência); envie o zip para `/content/` e descompacte.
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
Uma única função (`run_pipeline`) faz tudo: gera o dataset, treina e compara. Duas variantes, mesmos dados e mesmo orçamento, só a largura do modelo muda:
- **w24**: `--width 24` (5,5 M parâmetros, 2,2x a parte convolucional do modelo atual);
- **w32**: `--width 32` (7,6 M parâmetros, 4x).

Os dados são os do modelo atual: variação tipográfica por placa (*styled*).

A validação é **comum** e usa Oswald e Saira Condensed (`fonts_holdout/`), fontes que nunca entram no treino: mede se o modelo lê uma fonte que ele não viu. Com 2 GPUs, cada variante treina na sua (via `CUDA_VISIBLE_DEVICES`), ao mesmo tempo; com 1 GPU ou CPU, em sequência. Métrica principal: `decoded` (placa completa depois do decodificador sintático).

A geração usa só a CPU e é a parte mais demorada. Cada bloco concluído imprime `N/total (x/s)`.
"""),
    code("""
from placa_train.pack import is_complete

VARIANTS = {"w24": 24, "w32": 32}   # name -> model width; both train on the same styled data
DATA = "styled"


def pack(out, count, seed, neutral, font_dir=None):
    out = Path(out)
    if is_complete(out, count):
        print(out.name, "already generated")
        return
    cmd = [sys.executable, "-m", "placa_train.pack", "--out", str(out), "--count", str(count),
           "--seed", str(seed), "--workers", str(os.cpu_count())]
    if neutral:
        cmd.append("--neutral-style")
    if font_dir:
        cmd += ["--font-dir", str(font_dir)]
    run(cmd)


def find_existing(name, count):
    # Reuse a finished pack attached as an input dataset (e.g. made from the output of a previous run).
    for path in glob.glob(f"/kaggle/input/**/packed_{name}", recursive=True):
        if is_complete(Path(path), count):
            return Path(path)
    return None


def launch(name, gpu, packed, val, out, epochs, log_path, width):
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)   # the process sees its GPU as cuda:0
    cmd = [sys.executable, "-u", "-m", "placa_train.train",
           "--packed-dir", str(packed), "--val-packed-dir", str(val),
           "--out", str(out), "--epochs", str(epochs), "--batch-size", "256", "--lr", "3e-3", "--width", str(width),
           "--eval-every", "500", "--device", "cuda" if gpu is not None else "cpu"]
    return subprocess.Popen(cmd, env=env, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)


def tail(path, n=1):
    lines = Path(path).read_text().strip().splitlines()
    return "\\n".join(lines[-n:]) if lines else "(starting)"


def run_pipeline(root, count, val_count, epochs, reuse=False):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    val = root / "packed_val_holdout"
    pack(val, val_count, 10_000_019, neutral=True, font_dir=PROJECT / "fonts_holdout")

    existing = find_existing(DATA, count) if reuse else None
    if existing:
        print(f"reusing {existing}")
    data = existing or root / f"packed_{DATA}"
    if not existing:
        pack(data, count, 0, neutral=False)
    runs, logs = {}, {}
    for name in VARIANTS:
        runs[name], logs[name] = root / f"run_{name}", root / f"train_{name}.log"

    names = list(VARIANTS)
    kwargs = lambda name: dict(packed=data, val=val, out=runs[name], epochs=epochs, log_path=logs[name], width=VARIANTS[name])
    if N_GPU >= 2:
        procs = {name: launch(name, gpu=i, **kwargs(name)) for i, name in enumerate(names)}   # in parallel
        while any(p.poll() is None for p in procs.values()):
            time.sleep(30 if epochs == 1 else 60)
            for name in names:
                print(f"[{name:8s}] {tail(logs[name])}")
    else:
        procs = {}
        for name in names:                                                                    # one after the other
            procs[name] = launch(name, gpu=0 if N_GPU == 1 else None, **kwargs(name))
            while procs[name].poll() is None:
                time.sleep(30 if epochs == 1 else 60)
                print(f"[{name:8s}] {tail(logs[name])}")

    for name, p in procs.items():
        if p.returncode != 0:
            print(f"--- last lines of {logs[name]}\\n{tail(logs[name], 25)}")
            raise RuntimeError(f"training '{name}' failed (exit code {p.returncode})")

    print(f"\\n{'variant':10s} {'char':>8s} {'plate':>8s} {'decoded':>8s}   (held-out fonts, last evaluation)")
    results = {}
    for name in names:
        last = json.loads((runs[name] / "history.json").read_text())[-1]
        results[name] = last
        print(f"{name:10s} {last['char_acc']:8.4f} {last['plate_acc']:8.4f} {last['plate_acc_decoded']:8.4f}")

    models = root / "models"
    for name in names:
        run([sys.executable, "-m", "placa_train.export", str(runs[name] / "best.pt"),
             "--out", str(models / f"recognizer_{name}.onnx")])
        shutil.copy2(runs[name] / "best.pt", models / f"base_{name}.pt")   # the starting point of the local fine-tuning
    return results
"""),
    md("""
## 1. Teste rápido (~2 min)
Roda o pipeline inteiro com 1.200 amostras e 1 época, **nas GPUs de verdade**: geração, treino em paralelo, validação, exportação ONNX. Se algo estiver errado no caminho da GPU, falha aqui, em minutos, e não depois de uma hora de geração.
"""),
    code("""
smoke = WORK / "smoke"
run_pipeline(smoke, count=1_200, val_count=200, epochs=1)
shutil.rmtree(smoke)
print("\\nSMOKE TEST PASSED — starting the full run")
"""),
    md("""
## 2. Execução completa
200 mil amostras, 12 épocas, as duas larguras sobre os mesmos dados. Baixe a pasta `models/` (aba *Output*): `base_w24.pt` e `base_w32.pt` (pontos de partida do ajuste fino local) e os ONNX correspondentes.

Para reaproveitar o dataset de uma execução anterior, anexe-o como *Input* (dataset criado a partir do *Output*, com a pasta `packed_styled`): `reuse=True` o encontra sozinho.
"""),
    code("""
results = run_pipeline(WORK, count=200_000, val_count=5_000, epochs=12, reuse=True)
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
