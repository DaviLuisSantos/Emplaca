"""Check the Kaggle notebook locally before publishing it: ``python scripts/check_notebook.py [notebook.ipynb]``.

Runs the notebook cells on the CPU path: the smoke cell as written, the full-run cell with tiny sizes.
The GPU path itself can only be exercised on Kaggle (the notebook's smoke test does that first).

Simulates a fresh kernel that started BEFORE `pip install -e` ran: the editable-install import hook is
removed, so `import placa_train` only works if the notebook itself puts the project on sys.path.
"""
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
NOTEBOOK = sys.argv[1] if len(sys.argv) > 1 else "train_kaggle.ipynb"

# --- emulate the kernel that cannot see the editable install -------------------------------------------
sys.meta_path[:] = [f for f in sys.meta_path if "editable" not in repr(f).lower()]
sys.path[:] = [p for p in sys.path if Path(p).resolve() != (PROJECT / "src").resolve()]
for name in [m for m in sys.modules if m.split(".")[0] in ("placa_train", "placa_synth")]:
    del sys.modules[name]
importlib.invalidate_caches()
try:
    import placa_train  # noqa: F401
    raise SystemExit("harness error: placa_train is still importable before the notebook set up sys.path")
except ModuleNotFoundError:
    print("precondition ok: placa_train not importable yet (like the Kaggle kernel)")

nb = json.loads((PROJECT / "notebooks" / NOTEBOOK).read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
setup, _gpu, defs, smoke_cell, full_cell = cells

work = Path(tempfile.mkdtemp(prefix="nbtest_"))
ns = {"__name__": "nb", "WORK": work, "PROJECT": PROJECT, "N_GPU": 0, "os": os, "sys": sys}
exec("import glob, shutil, subprocess, time, json\nfrom pathlib import Path", ns)
exec(setup[setup.index("def run("):setup.index("ON_KAGGLE")], ns)  # the streaming helper
# The path set-up lines of the setup cell, exactly as written in the notebook:
exec(setup[setup.index("sys.path.insert"):setup.index('print("project at"')], ns)

import re
full_cell = re.sub(r"val_count=[\d_]+", "val_count=64", re.sub(r"count=[\d_]+", "count=300", full_cell))
full_cell = re.sub(r"epochs=\d+", "epochs=1", full_cell)
assert "count=300" in full_cell and "val_count=64" in full_cell and "epochs=1," in full_cell, "sizes not reduced: " + full_cell
for label, src in [("definitions", defs), ("smoke", smoke_cell), ("full (tiny)", full_cell)]:
    print(f"=== {label}", flush=True)
    exec(src, ns)
print("OK", work, "| leftover smoke dir:", (work / "smoke").exists())
