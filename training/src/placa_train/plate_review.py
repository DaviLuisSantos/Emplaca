"""Human check of the training plates whose file name the recognizer confidently disagrees with.

    python -m placa_train.plate_review build --model data/combined/rec4/recognizer_candidate.onnx a=data/real a2=data/sites/a2 b=data/sites/b
    (open data/review_plates/plates.html, answer, "Exportar CSV", save as data/review_plates/plates_answers.csv)
    python -m placa_train.plate_review import a=data/real a2=data/sites/a2 b=data/sites/b

The partner's system sometimes writes a plate wrongly in the file name, and when it does so for every event of a vehicle the
majority vote (``finetune --relabel``) cannot fix it: the crop of a plate with a T is then trained as an I. This page shows, per
suspicious plate (some training crop read with p >= 0.9 as a text one or two characters away from the name), up to three crops
with the two candidates; the answer becomes ``label_fixes.csv`` in that dataset, which ``realdata.select_real`` applies to the
training crops (and ``combine`` carries along). Only the train split is reviewed: validation and test keep the names as they are.

A corrected name can belong to ANOTHER vehicle of the split by plate. When that vehicle is in validation or test, its photos were
in training only because the name was wrong: they are marked ``other_split`` and left out of everything (``split`` sets them
``kept=0``), so they neither leak into training nor change the frozen test set.

The page and its crops hold real plates: they stay under data/ (ignored by git).
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from .realdata import hamming, reread, select_real
from .split import LOCK_NAME, assign, canonical

CONFIDENT = 0.9
DROPPED = ("unreadable", "other_split")  # verdicts whose crops never reach training
CROPS_PER_PLATE = 3
FIX_COLUMNS = ["plate", "plate_hint", "verdict", "plate_correct", "correct_split"]
VERDICTS = {"name", "model", "other", "unreadable"}


def suspicious(rows: list[dict], confident: float = CONFIDENT) -> dict[str, dict]:
    """{plate: {"name", "model", "crops"}} for the plates with a confident reading 1-2 characters away from their name.

    ``crops`` lists up to CROPS_PER_PLATE rows: the most confident disagreements first, then one crop read as the name (if any),
    so the reviewer sees both what made the model doubt and what the name claims."""
    by_plate: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if hamming(r["pred_plate"], r["plate_hint"]) <= 2:
            by_plate[r["plate"]].append(r)
    out = {}
    for plate, items in by_plate.items():
        off = [r for r in items if r["pred_plate"] != r["plate_hint"] and float(r["pred_prob"]) >= confident]
        if not off:
            continue
        name = Counter(r["plate_hint"] for r in items).most_common(1)[0][0]
        model = Counter(r["pred_plate"] for r in off).most_common(1)[0][0]
        off.sort(key=lambda r: -float(r["pred_prob"]))
        agree = [r for r in items if r["pred_plate"] == r["plate_hint"]]
        crops = off[:CROPS_PER_PLATE - 1] + agree[:1] if agree else off[:CROPS_PER_PLATE]
        if len(crops) < CROPS_PER_PLATE:
            crops += [r for r in off if r not in crops][:CROPS_PER_PLATE - len(crops)]
        out[plate] = {"name": name, "model": model, "crops": crops}
    return out


def build(sources: dict[str, Path], model: Path, out: Path,
          read: Callable[[Path, list[dict], Path], list[dict]] = reread) -> Path:
    """Writes ``out/plates.html`` (crops copied to ``out/img``) and returns its path."""
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    data = []
    for key, dataset in sources.items():
        rows = read(dataset, select_real(dataset, "train", apply_fixes=False), model)
        for plate, s in sorted(suspicious(rows).items()):
            shots = []
            for r in s["crops"]:
                target = img / f"{key}_{Path(r['crop_path']).name}"
                if not target.exists():
                    shutil.copy2(dataset / r["crop_path"], target)
                shots.append({"src": f"img/{target.name}", "read": r["pred_plate"], "p": round(float(r["pred_prob"]), 2)})
            data.append({"key": f"{key}:{plate}", "site": key, "plate": plate, "name": s["name"], "model": s["model"], "shots": shots})
    page = out / "plates.html"
    page.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    (out / "plates_sample.json").write_text(json.dumps([d["key"] for d in data]), encoding="utf-8")
    return page


def split_of(plate: str, sources: dict[str, Path]) -> str:
    """The split a vehicle belongs to: from any source's lock file, else from the same hash rule (all sources share the seed)."""
    first = None
    for dataset in sources.values():
        lock = json.loads((dataset / LOCK_NAME).read_text(encoding="utf-8"))
        first = first or lock
        if plate in lock["assignments"]:
            return lock["assignments"][plate]
    return assign(plate, first["seed"], tuple(first["fractions"]))


def import_answers(sources: dict[str, Path], answers: Path) -> dict[str, Counter]:
    """Writes ``label_fixes.csv`` in every source that has answers; returns the verdicts counted per source."""
    fixes: dict[str, list[list[str]]] = defaultdict(list)
    counts: dict[str, Counter] = defaultdict(Counter)
    with answers.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            site, _, plate = r["key"].partition(":")
            verdict = r["verdict"]
            if site not in sources or verdict not in VERDICTS:
                continue
            correct = {"name": r["name"], "model": r["model"], "other": r["plate_correct"].strip().upper(), "unreadable": ""}[verdict]
            if verdict == "other" and not correct:
                continue
            vehicle = canonical(correct) if correct else None
            target = split_of(vehicle, sources) if vehicle and vehicle != plate else "train"
            if verdict != "unreadable" and target != "train":
                verdict = "other_split"
            fixes[site].append([plate, r["name"], verdict, correct, target])
            counts[site][verdict] += 1
    for site, rows in fixes.items():
        with (sources[site] / "label_fixes.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(FIX_COLUMNS)
            w.writerows(rows)
    return counts


def _sources(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        key, sep, folder = item.partition("=")
        if not sep:
            raise SystemExit(f"expected KEY=FOLDER, got '{item}'")
        out[key] = Path(folder)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Review the training plates whose name the recognizer confidently disagrees with.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("sources", nargs="+", metavar="KEY=FOLDER")
    b.add_argument("--model", type=Path, required=True)
    b.add_argument("--out", type=Path, default=Path("data/review_plates"))
    i = sub.add_parser("import")
    i.add_argument("sources", nargs="+", metavar="KEY=FOLDER")
    i.add_argument("--answers", type=Path, default=Path("data/review_plates/plates_answers.csv"))
    args = p.parse_args()
    if args.cmd == "build":
        page = build(_sources(args.sources), args.model, args.out)
        print(f"{len(json.loads((args.out / 'plates_sample.json').read_text(encoding='utf-8')))} plates -> {page}")
    else:
        for site, c in import_answers(_sources(args.sources), args.answers).items():
            print(f"{site}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f" -> {_sources(args.sources)[site] / 'label_fixes.csv'}")


PAGE = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Revisão de placas</title>
<style>
  :root { --bg:#111317; --card:#1a1d23; --line:#2c3038; --text:#e8eaed; --dim:#9aa0a6; --name:#f9ab00; --model:#7ee787; --other:#8ab4f8; --unr:#f28b82; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px system-ui, sans-serif; }
  header { position:sticky; top:0; z-index:2; background:#15171c; border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  h1 { font-size:17px; margin:0 8px 0 0; }
  #progress { color:var(--dim); font-variant-numeric:tabular-nums; }
  #bar { height:4px; background:var(--line); flex-basis:100%; border-radius:2px; overflow:hidden; }
  #bar i { display:block; height:100%; width:0; background:var(--model); transition:width .2s; }
  button, select { background:var(--card); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:5px 10px; font:inherit; cursor:pointer; }
  .help { color:var(--dim); font-size:13px; flex-basis:100%; }
  kbd { background:#2a2e36; border:1px solid #3c4048; border-bottom-width:2px; border-radius:4px; padding:0 5px; font:12px ui-monospace, Consolas, monospace; color:var(--text); }
  main { max-width:1100px; margin:0 auto; padding:14px 16px 80px; }
  .card { background:var(--card); border:1px solid var(--line); border-left:5px solid var(--line); border-radius:8px; padding:10px 12px; margin:10px 0; }
  .card.cur { outline:2px solid #8ab4f8; }
  .card.v-name { border-left-color:var(--name); } .card.v-model { border-left-color:var(--model); }
  .card.v-other { border-left-color:var(--other); } .card.v-unreadable { border-left-color:var(--unr); }
  .shots { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; }
  .shot { background:#0b0c0f; border-radius:6px; display:flex; flex-direction:column; align-items:center; justify-content:center; min-height:90px; padding:4px; }
  .shot img { max-width:100%; max-height:120px; }
  .shot small { color:var(--dim); font:12px ui-monospace, Consolas, monospace; margin-top:3px; }
  .actions { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; align-items:center; }
  .cand { font:600 20px ui-monospace, Consolas, monospace; letter-spacing:.05em; padding:6px 12px; }
  .cand small { font:12px system-ui, sans-serif; color:var(--dim); letter-spacing:0; margin-left:6px; }
  .on.name { background:var(--name); color:#2b2100; } .on.model { background:var(--model); color:#06210f; }
  .on.other { background:var(--other); color:#0a1f3d; } .on.unreadable { background:var(--unr); color:#3b0a07; }
  .on small { color:inherit; }
  input.fix { width:9em; background:#0f1115; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:6px 8px; font:18px ui-monospace, Consolas, monospace; text-transform:uppercase; }
  input.fix.bad { border-color:var(--unr); }
  .meta { color:var(--dim); font-size:13px; margin-bottom:6px; }
  .hide { display:none !important; }
  @media (max-width:700px){ .shots{ grid-template-columns:1fr; } }
  @media (max-height:760px), (max-width:760px){ header { position:static; } }
</style>
</head>
<body>
<header>
  <h1>Revisão de placas (rótulos de treino)</h1>
  <span id="progress"></span>
  <select id="filter"><option value="all">Todas</option><option value="pending">Pendentes</option></select>
  <button id="export">Exportar CSV</button>
  <button id="reset">Recomeçar</button>
  <div id="bar"><i></i></div>
  <div class="help">Qual texto está escrito na placa? &nbsp; <kbd>1</kbd> o do nome &nbsp; <kbd>2</kbd> o do modelo &nbsp;
    <kbd>n</kbd> outro (digite e <kbd>Enter</kbd>) &nbsp; <kbd>i</kbd> não dá para ter certeza &nbsp; <kbd>Backspace</kbd> desfazer &nbsp; <kbd>↑</kbd><kbd>↓</kbd> mover</div>
</header>
<main id="list"></main>
<script>
const DATA = __DATA__;
const KEY = "emplaca-plate-review";
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }
const list = document.getElementById("list"), cards = [];
let cur = 0;
const valid = t => /^[A-Z]{3}[0-9]{4}$/.test(t) || /^[A-Z]{3}[0-9][A-Z][0-9]{2}$/.test(t);
const norm = t => t.toUpperCase().replace(/[^A-Z0-9]/g, "");

DATA.forEach((d, i) => {
  const el = document.createElement("div");
  el.className = "card";
  el.innerHTML = '<div class="meta"></div><div class="shots"></div><div class="actions">' +
    '<button class="cand name" data-v="name"></button><button class="cand model" data-v="model"></button>' +
    '<input class="fix" maxlength="8" placeholder="outro texto" spellcheck="false"><button class="other" data-v="other">Outro (n)</button>' +
    '<button class="unreadable" data-v="unreadable">Sem certeza (i)</button></div>';
  el.querySelector(".meta").textContent = "#" + (i + 1) + " de " + DATA.length + " · local " + d.site;
  const shots = el.querySelector(".shots");
  d.shots.forEach(s => {
    const box = document.createElement("div"); box.className = "shot";
    const img = document.createElement("img"); img.loading = "lazy"; img.src = s.src; box.append(img);
    const cap = document.createElement("small"); cap.textContent = "modelo: " + s.read + " (" + s.p.toFixed(2) + ")"; box.append(cap);
    shots.append(box);
  });
  el.querySelector('[data-v="name"]').innerHTML = d.name + "<small>(1) nome</small>";
  el.querySelector('[data-v="model"]').innerHTML = d.model + "<small>(2) modelo</small>";
  el.addEventListener("click", ev => { if (!ev.target.closest("button,input")) setCur(i); });
  el.querySelectorAll("button[data-v]").forEach(b => b.addEventListener("click", () => { setCur(i); b.dataset.v === "other" ? commit(i) : answer(i, b.dataset.v); }));
  const fix = el.querySelector("input.fix");
  fix.addEventListener("keydown", ev => { if (ev.key === "Enter") { ev.preventDefault(); commit(i); } else if (ev.key === "Escape") fix.blur(); ev.stopPropagation(); });
  fix.addEventListener("focus", () => { if (cur !== i) setCur(i); });
  list.append(el); cards.push(el);
});

function paint(i) {
  const s = state[DATA[i].key], el = cards[i];
  el.className = "card" + (s ? " v-" + s.v : "") + (i === cur ? " cur" : "") + (el.classList.contains("hide") ? " hide" : "");
  el.querySelectorAll("button[data-v]").forEach(b => b.classList.toggle("on", !!s && s.v === b.dataset.v));
  if (s && s.v === "other" && document.activeElement !== el.querySelector("input.fix")) el.querySelector("input.fix").value = s.plate;
}
function progress() {
  const done = DATA.filter(d => state[d.key]).length;
  document.getElementById("progress").textContent = done + " / " + DATA.length + " revisadas";
  document.querySelector("#bar i").style.width = (100 * done / DATA.length) + "%";
}
function applyFilter() {
  const f = document.getElementById("filter").value;
  cards.forEach((el, i) => el.classList.toggle("hide", f === "pending" && !!state[DATA[i].key] && i !== cur));
}
function setCur(i, scroll) { const old = cur; cur = i; paint(old); paint(i); if (scroll) cards[i].scrollIntoView({ block: "center", behavior: "smooth" }); }
function move(delta) {
  let j = cur + delta;
  while (j >= 0 && j < cards.length && cards[j].classList.contains("hide")) j += delta;
  if (j >= 0 && j < cards.length) setCur(j, true);
}
function answer(i, v, plate) {
  state[DATA[i].key] = v === "other" ? { v, plate } : { v };
  save(); paint(i); progress();
  if (cur !== i) setCur(i);
  move(1);
}
function commit(i) {
  const f = cards[i].querySelector("input.fix"), t = norm(f.value);
  if (!valid(t)) { f.classList.add("bad"); f.focus(); return; }
  f.classList.remove("bad"); answer(i, "other", t); f.blur();
}
document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = ev.key.toLowerCase();
  if (k === "1") answer(cur, "name");
  else if (k === "2") answer(cur, "model");
  else if (k === "i") answer(cur, "unreadable");
  else if (k === "n") { ev.preventDefault(); const f = cards[cur].querySelector("input.fix"); f.focus(); f.select(); }
  else if (k === "backspace") { ev.preventDefault(); delete state[DATA[cur].key]; save(); paint(cur); progress(); }
  else if (k === "arrowdown" || k === "j") { ev.preventDefault(); move(1); }
  else if (k === "arrowup" || k === "k") { ev.preventDefault(); move(-1); }
});
document.getElementById("filter").addEventListener("change", applyFilter);
document.getElementById("reset").addEventListener("click", () => { if (confirm("Apagar todas as respostas deste navegador?")) { state = {}; save(); cards.forEach((_, i) => paint(i)); progress(); } });
document.getElementById("export").addEventListener("click", () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = ["key,name,model,verdict,plate_correct"];
  DATA.forEach(d => { const s = state[d.key]; if (s) lines.push([q(d.key), q(d.name), q(d.model), q(s.v), q(s.plate || "")].join(",")); });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }));
  a.download = "plates_answers.csv"; document.body.append(a); a.click(); a.remove();
});
cards.forEach((_, i) => paint(i)); progress(); setCur(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
