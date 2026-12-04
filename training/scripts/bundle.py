"""Zip the training project for upload as a Kaggle dataset: ``python scripts/bundle.py``.

Excludes the venv, caches, generated data and run outputs. Fonts in ``fonts/`` are included, so only
put fonts there whose license allows it (see fonts/README.md).
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {".venv", "__pycache__", ".pytest_cache", "data", "runs", "models", "out", "dist"}
OUT = ROOT / "dist" / "placa-training.zip"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(ROOT.rglob("*")):
            rel = path.relative_to(ROOT)
            if path.is_dir() or EXCLUDE_DIRS & set(rel.parts) or ".egg-info" in str(rel):
                continue
            if path.suffix in {".pyc", ".png", ".pt", ".onnx", ".npz"}:
                continue
            z.write(path, Path("training") / rel)
    print(f"{OUT} ({OUT.stat().st_size / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
