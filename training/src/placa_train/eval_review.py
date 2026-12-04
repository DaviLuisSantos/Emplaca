"""Blind human check of the validation and test names the recognizers confidently dispute.

    python -m placa_train.eval_review build --out data/review_eval \\
        --rec rec4=data/combined/rec4/recognizer_candidate.onnx --rec rec6a=data/combined/rec6a/recognizer_candidate.onnx \\
        --run a:val=data/combined/runs/a_val_tiled.jsonl --run a:test=data/combined/eval/a_cur_tiles.jsonl ... \\
        a=data/real a2=data/sites/a2 b=data/sites/b
    (open data/review_eval/eval.html, answer, "Exportar CSV", save as data/review_eval/eval_answers.csv)
    python -m placa_train.eval_review import --out data/review_eval a=data/real a2=data/sites/a2 b=data/sites/b

The file names are wrong for a few percent of the frames (the partner's system writes I for T, a digit for a letter...), and the
yield counts a recognizer that reads such a plate correctly as wrong. This page shows, per validation/test vehicle that some
recognizer reads with p >= 0.9 one or two characters away from its name, up to three crops and the candidate texts (the name and
the recognizers' readings) in a shuffled order, WITHOUT saying which one is the name or which model proposed what: the answer
depends only on what the plate shows. The answers become ``eval_label_fixes.csv`` in each dataset, which
``pipeline_yield.load_frames`` applies:
  * same      the name was right; nothing changes
  * fixed     the plate shows another text of the same split's vehicle; the frames are scored against it
  * other_split  the plate is a vehicle of ANOTHER split (e.g. a training vehicle): the model saw it, so its frames leave the evaluation
  * unsure    nobody can tell; the name stays (hard frames are not dropped)
Fix the names BEFORE comparing the next models, and never re-open the review after seeing a comparison: the set must not be tuned.

The page and its crops hold real plates: they stay under data/ (ignored by git).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from .pipeline_yield import EVAL_FIXES, load_frames, read_run
from .plate_review import split_of
from .realdata import hamming
from .reread import Box, cut_boxes, read_all
from .split import canonical

CONFIDENT = 0.9
SHOTS = 3
FIX_COLUMNS = ["plate", "split", "plate_hint", "plate_correct", "verdict", "correct_split"]


def candidates(boxes: list[Box], frames: dict[str, dict], confident: float = CONFIDENT) -> dict[str, dict]:
    """{plate: {"name", "alternatives", "shots"}} for the vehicles some recognizer reads confidently 1-2 characters from the name.

    ``alternatives`` are the disputed readings, most frequent first (at most two); ``shots`` up to SHOTS boxes, one per frame, the
    frames with a dispute first, each frame shown through its box closest to the name."""
    by_frame: dict[str, list[Box]] = defaultdict(list)
    for b in boxes:
        by_frame[b.frame].append(b)
    plates: dict[str, dict] = {}
    for frame, items in by_frame.items():
        f = frames[frame]
        name = f["plate_hint"]
        near = [(min(hamming(t, name) for t, _ in b.readings.values()), b) for b in items]
        best = min(near, key=lambda x: x[0])
        if best[0] > 2:
            continue
        disputed = [t for b in items for t, p in b.readings.values() if t != name and p >= confident and hamming(t, name) <= 2]
        entry = plates.setdefault(f["plate"], {"names": Counter(), "alternatives": Counter(), "shots": []})
        entry["names"][name] += 1
        entry["alternatives"].update(disputed)
        entry["shots"].append((bool(disputed), best[1]))
    out = {}
    for plate, e in plates.items():
        if not e["alternatives"]:
            continue
        shots = [b for _, b in sorted(e["shots"], key=lambda x: not x[0])][:SHOTS]
        out[plate] = {"name": e["names"].most_common(1)[0][0], "alternatives": [t for t, _ in e["alternatives"].most_common(2)],
                      "shots": shots}
    return out


def shuffled(texts: list[str], key: str) -> list[str]:
    """The texts in an order that depends only on the key (stable across rebuilds, unrelated to which one is the name)."""
    out = list(texts)
    random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:12], 16)).shuffle(out)
    return out


def build(sources: dict[str, Path], runs: dict[tuple[str, str], Path], recognizers: dict[str, Path], out: Path) -> Path:
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    data, names = [], {}
    for (site, split), run_path in sorted(runs.items()):
        dataset = sources[site]
        frames = load_frames(dataset, split, fixed=False)
        boxes = read_all(cut_boxes(dataset, frames, read_run(run_path), keep_raw=True), recognizers)
        for plate, c in sorted(candidates(boxes, frames).items()):
            key = f"{site}:{split}:{plate}"
            shots = []
            for i, b in enumerate(c["shots"]):
                target = img / f"{site}_{split}_{plate}_{i}.png"
                cv2.imwrite(str(target), b.raw)
                shots.append(f"img/{target.name}")
            data.append({"key": key, "cands": shuffled([c["name"]] + c["alternatives"], key), "shots": shots})
            names[key] = c["name"]
    page = out / "eval.html"
    page.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    (out / "eval_names.json").write_text(json.dumps(names, indent=0), encoding="utf-8")  # the names stay out of the page
    return page


def import_answers(sources: dict[str, Path], out: Path, answers: Path | None = None) -> dict[str, Counter]:
    """Writes ``eval_label_fixes.csv`` in every source with answers; returns the verdicts counted per source."""
    names = json.loads((out / "eval_names.json").read_text(encoding="utf-8"))
    rows: dict[str, list[list[str]]] = defaultdict(list)
    counts: dict[str, Counter] = defaultdict(Counter)
    with (answers or out / "eval_answers.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            key = r["key"]
            site, split, plate = key.split(":")
            if site not in sources or key not in names:
                continue
            name, text = names[key], r["plate"].strip().upper()
            if r["verdict"] == "unsure":
                verdict, target, text = "unsure", split, ""
            elif not text:
                continue
            elif text == name:
                verdict, target = "same", split
            else:
                vehicle = canonical(text)
                target = split_of(vehicle, sources) if vehicle and vehicle != plate else split
                verdict = "fixed" if target == split else "other_split"
            rows[site].append([plate, split, name, text, verdict, target])
            counts[site][verdict] += 1
    for site, items in rows.items():
        with (sources[site] / EVAL_FIXES).open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(FIX_COLUMNS)
            w.writerows(items)
    return counts


def _pairs(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"expected NAME=PATH, got '{item}'")
        out[key] = Path(value)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Blind review of the validation/test names the recognizers dispute.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("sources", nargs="+", metavar="KEY=FOLDER")
    b.add_argument("--rec", action="append", required=True, metavar="NAME=ONNX")
    b.add_argument("--run", action="append", required=True, metavar="KEY:SPLIT=RUN.jsonl", help="a stored pipeline run per site and split")
    b.add_argument("--out", type=Path, default=Path("data/review_eval"))
    i = sub.add_parser("import")
    i.add_argument("sources", nargs="+", metavar="KEY=FOLDER")
    i.add_argument("--out", type=Path, default=Path("data/review_eval"))
    args = p.parse_args()
    sources = _pairs(args.sources)
    if args.cmd == "build":
        runs = {tuple(k.split(":", 1)): v for k, v in _pairs(args.run).items()}
        page = build(sources, runs, _pairs(args.rec), args.out)
        print(f"{len(json.loads((args.out / 'eval_names.json').read_text(encoding='utf-8')))} vehicles -> {page}")
    else:
        for site, c in import_answers(sources, args.out).items():
            print(f"{site}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())) + f" -> {sources[site] / EVAL_FIXES}")


PAGE = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Revisão de avaliação</title>
<style>
  :root { --bg:#111317; --card:#1a1d23; --line:#2c3038; --text:#e8eaed; --dim:#9aa0a6; --pick:#8ab4f8; --unr:#f28b82; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px system-ui, sans-serif; }
  header { position:sticky; top:0; z-index:2; background:#15171c; border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; }
  h1 { font-size:17px; margin:0 8px 0 0; }
  #progress { color:var(--dim); font-variant-numeric:tabular-nums; }
  #bar { height:4px; background:var(--line); flex-basis:100%; border-radius:2px; overflow:hidden; }
  #bar i { display:block; height:100%; width:0; background:var(--pick); transition:width .2s; }
  button, select { background:var(--card); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:5px 10px; font:inherit; cursor:pointer; }
  .help { color:var(--dim); font-size:13px; flex-basis:100%; }
  kbd { background:#2a2e36; border:1px solid #3c4048; border-bottom-width:2px; border-radius:4px; padding:0 5px; font:12px ui-monospace, Consolas, monospace; color:var(--text); }
  main { max-width:1100px; margin:0 auto; padding:14px 16px 80px; }
  .card { background:var(--card); border:1px solid var(--line); border-left:5px solid var(--line); border-radius:8px; padding:10px 12px; margin:10px 0; }
  .card.cur { outline:2px solid #8ab4f8; }
  .card.done { border-left-color:var(--pick); } .card.v-unsure { border-left-color:var(--unr); }
  .shots { display:grid; grid-template-columns:repeat(3, 1fr); gap:8px; }
  .shot { background:#0b0c0f; border-radius:6px; display:flex; align-items:center; justify-content:center; min-height:90px; padding:4px; }
  .shot img { max-width:100%; max-height:130px; }
  .actions { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; align-items:center; }
  .cand { font:600 20px ui-monospace, Consolas, monospace; letter-spacing:.05em; padding:6px 12px; }
  .cand small { font:12px system-ui, sans-serif; color:var(--dim); letter-spacing:0; margin-right:6px; }
  .on { background:var(--pick); color:#0a1f3d; } .on small { color:inherit; } .on.unsure { background:var(--unr); color:#3b0a07; }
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
  <h1>Revisão de avaliação (validação e teste)</h1>
  <span id="progress"></span>
  <select id="filter"><option value="all">Todas</option><option value="pending">Pendentes</option></select>
  <button id="export">Exportar CSV</button>
  <button id="reset">Recomeçar</button>
  <div id="bar"><i></i></div>
  <div class="help">Qual texto está escrito na placa? A ordem das opções é aleatória. &nbsp; <kbd>1</kbd><kbd>2</kbd><kbd>3</kbd> escolher &nbsp;
    <kbd>n</kbd> outro (digite e <kbd>Enter</kbd>) &nbsp; <kbd>i</kbd> não dá para ter certeza &nbsp; <kbd>Backspace</kbd> desfazer &nbsp; <kbd>↑</kbd><kbd>↓</kbd> mover</div>
</header>
<main id="list"></main>
<script>
const DATA = __DATA__;
const KEY = "emplaca-eval-review";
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
  el.innerHTML = '<div class="meta"></div><div class="shots"></div><div class="actions"></div>';
  el.querySelector(".meta").textContent = "#" + (i + 1) + " de " + DATA.length;
  const shots = el.querySelector(".shots");
  d.shots.forEach(src => { const box = document.createElement("div"); box.className = "shot"; const img = document.createElement("img"); img.loading = "lazy"; img.src = src; box.append(img); shots.append(box); });
  const actions = el.querySelector(".actions");
  d.cands.forEach((t, k) => {
    const b = document.createElement("button"); b.className = "cand"; b.dataset.t = t;
    b.innerHTML = "<small>(" + (k + 1) + ")</small>" + t;
    b.addEventListener("click", () => { setCur(i); pick(i, t); });
    actions.append(b);
  });
  const fix = document.createElement("input"); fix.className = "fix"; fix.maxLength = 8; fix.placeholder = "outro texto"; fix.spellcheck = false;
  fix.addEventListener("keydown", ev => { if (ev.key === "Enter") { ev.preventDefault(); commit(i); } else if (ev.key === "Escape") fix.blur(); ev.stopPropagation(); });
  fix.addEventListener("focus", () => { if (cur !== i) setCur(i); });
  const other = document.createElement("button"); other.textContent = "Outro (n)"; other.addEventListener("click", () => { setCur(i); commit(i); });
  const unsure = document.createElement("button"); unsure.className = "unsure"; unsure.textContent = "Sem certeza (i)";
  unsure.addEventListener("click", () => { setCur(i); answer(i, { v: "unsure" }); });
  actions.append(fix, other, unsure);
  el.addEventListener("click", ev => { if (!ev.target.closest("button,input")) setCur(i); });
  list.append(el); cards.push(el);
});

function paint(i) {
  const s = state[DATA[i].key], el = cards[i];
  el.className = "card" + (s ? (s.v === "unsure" ? " v-unsure" : " done") : "") + (i === cur ? " cur" : "") + (el.classList.contains("hide") ? " hide" : "");
  el.querySelectorAll("button.cand").forEach(b => b.classList.toggle("on", !!s && s.v === "text" && s.plate === b.dataset.t));
  el.querySelector("button.unsure").classList.toggle("on", !!s && s.v === "unsure");
  const f = el.querySelector("input.fix");
  if (s && s.v === "text" && !DATA[i].cands.includes(s.plate) && document.activeElement !== f) f.value = s.plate;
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
function answer(i, s) { state[DATA[i].key] = s; save(); paint(i); progress(); if (cur !== i) setCur(i); move(1); }
function pick(i, t) { answer(i, { v: "text", plate: t }); }
function commit(i) {
  const f = cards[i].querySelector("input.fix"), t = norm(f.value);
  if (!valid(t)) { f.classList.add("bad"); f.focus(); return; }
  f.classList.remove("bad"); pick(i, t); f.blur();
}
document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = ev.key.toLowerCase(), c = DATA[cur].cands;
  if (/^[1-9]$/.test(k) && +k <= c.length) pick(cur, c[+k - 1]);
  else if (k === "i") answer(cur, { v: "unsure" });
  else if (k === "n") { ev.preventDefault(); const f = cards[cur].querySelector("input.fix"); f.focus(); f.select(); }
  else if (k === "backspace") { ev.preventDefault(); delete state[DATA[cur].key]; save(); paint(cur); progress(); }
  else if (k === "arrowdown" || k === "j") { ev.preventDefault(); move(1); }
  else if (k === "arrowup" || k === "k") { ev.preventDefault(); move(-1); }
});
document.getElementById("filter").addEventListener("change", applyFilter);
document.getElementById("reset").addEventListener("click", () => { if (confirm("Apagar todas as respostas deste navegador?")) { state = {}; save(); cards.forEach((_, i) => paint(i)); progress(); } });
document.getElementById("export").addEventListener("click", () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = ["key,verdict,plate"];
  DATA.forEach(d => { const s = state[d.key]; if (s) lines.push([q(d.key), q(s.v), q(s.plate || "")].join(",")); });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }));
  a.download = "eval_answers.csv"; document.body.append(a); a.click(); a.remove();
});
cards.forEach((_, i) => paint(i)); progress(); setCur(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
