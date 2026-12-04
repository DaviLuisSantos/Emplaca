"""Human review of plate crops: a local HTML page to confirm the plates, and the importer that turns the answers into numbers.

    python -m placa_train.review build data/real --split test      # writes data/real/review/test.html
    (open it in a browser, review, press "Exportar CSV", save the file as data/real/review/test_answers.csv)
    python -m placa_train.review import data/real --split test     # writes verified_test.csv and prints the first real accuracy

The file name of a capture is the plate the partner's system read: a hint, not the truth. For every crop you decide whether
the plate you SEE is the one in the name. The model's own reading is hidden by default so it cannot sway the judgment.

Verdicts (keyboard: o / Enter / Space, n, x, i):
  ok          the name is the plate in the picture
  name        the picture shows a readable plate, but not the one in the name: type the right one
  notplate    the CROP does not show a plate (ground, bumper, wall, a light...): a detector false positive. Use it even when the
              name is the right plate for that vehicle: a crop without a plate says nothing about the name or about the model
  unreadable  there is a plate but a person cannot tell what it says, or only part of the plate is in the crop

You do not have to review everything. ``build --sample 150`` picks a stratified sample: crops where the model and the name agree
with high confidence (the bulk, almost surely right) are sampled lightly, the doubtful ones heavily. The importer then weights
each stratum back to its real size and reports every number with a 95% confidence interval, so the margin of error is explicit.
The sample is nested: asking for more later keeps what you already answered.

The page runs offline from the dataset folder and keeps your progress in the browser, so you can close it and continue. Nothing
is uploaded anywhere. These are images of third parties' vehicles: do not publish or share the page or the crops.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .split import canonical

VERDICTS = ("ok", "name", "notplate", "unreadable")

# Strata by what the model and the file name say, known for every crop before any human looks:
STRATA = {
    "S1": "model = name, p >= 0.9",
    "S2": "model = name, p < 0.9",
    "S3": "model != name, p >= 0.9",
    "S4": "model != name, 0.5 <= p < 0.9",
    "S5": "model != name, p < 0.5",
}
SHARES = {"S1": 0.15, "S2": 0.10, "S3": 0.25, "S4": 0.20, "S5": 0.30}  # of the sample: the doubtful strata get the effort
BOOTSTRAP = 2000


def stratum_of(row: dict) -> str:
    p = float(row["pred_prob"])
    if row["pred_plate"] == row["plate_hint"]:
        return "S1" if p >= 0.9 else "S2"
    return "S3" if p >= 0.9 else "S4" if p >= 0.5 else "S5"


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """How many crops to sample per stratum: the shares above, capped by the stratum size, leftovers to strata with room."""
    quota = {k: min(sizes.get(k, 0), round(total * SHARES[k])) for k in STRATA}
    while sum(quota.values()) < min(total, sum(sizes.values())):
        room = [k for k in STRATA if quota[k] < sizes.get(k, 0)]
        k = max(room, key=lambda k: SHARES[k])
        quota[k] += 1
    while sum(quota.values()) > total:
        k = max(quota, key=lambda k: quota[k])
        quota[k] -= 1
    return quota


def select(dataset: Path, split: str, seed: int = 1) -> list[dict]:
    """The crops to review: kept, outside the header text, in a stable pseudo-random order (so every session sees the same list)."""
    with (dataset / "split_crops.csv").open(encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split and r["kept"] == "1" and r["header_overlap"] == "0"]
    rows.sort(key=lambda r: hashlib.sha256(f"{seed}:{r['crop_path']}".encode()).hexdigest())
    return rows


def build(dataset: Path, split: str = "test", seed: int = 1, show_model: bool = False, sample: int | None = None) -> Path:
    everything = select(dataset, split, seed)
    if not everything:
        raise SystemExit(f"no crops to review for split '{split}' (run placa_train.split first)")

    rows, design = everything, None
    if sample is not None and sample < len(everything):
        by_stratum: dict[str, list[dict]] = {k: [] for k in STRATA}
        for r in everything:
            by_stratum[stratum_of(r)].append(r)  # already in the stable shuffled order, so a larger sample contains a smaller one
        quota = allocate({k: len(v) for k, v in by_stratum.items()}, sample)
        chosen = {k: by_stratum[k][: quota[k]] for k in STRATA}
        picked = {r["crop_path"] for v in chosen.values() for r in v}
        rows = [r for r in everything if r["crop_path"] in picked]
        design = {"seed": seed, "sample": sample,
                  "strata": {k: {"N": len(by_stratum[k]), "n": quota[k], "what": STRATA[k]} for k in STRATA},
                  "stratum_of": {r["crop_path"]: stratum_of(r) for r in everything}}
    (dataset / "review").mkdir(exist_ok=True)
    sample_path = dataset / "review" / f"{split}_sample.json"
    if design:
        sample_path.write_text(json.dumps(design, indent=1), encoding="utf-8")
    elif sample_path.exists():
        sample_path.unlink()  # a full review has no sampling design

    items = [{"id": i, "crop": f"../{r['crop_path']}", "frame": f"../{r['image_path']}", "hint": r["plate_hint"],
              "pred": r["pred_plate"], "p": round(float(r["pred_prob"]), 3), "cam": r["camera"].split(".")[-1]}
             for i, r in enumerate(rows)]
    # Answers given on the first version of the page were stored by position in the full list: carry them over by crop.
    legacy = {"key": "placaocr-review-" + hashlib.sha256("|".join(r["crop_path"] for r in everything).encode()).hexdigest()[:12],
              "order": [r["crop_path"] for r in everything]}
    page = _TEMPLATE.replace("__TITLE__", html.escape(f"Revisão — {split}")) \
        .replace("__SPLIT__", json.dumps(split)) \
        .replace("__LEGACY__", json.dumps(legacy)) \
        .replace("__SHOW_MODEL__", "true" if show_model else "false") \
        .replace("__DATA__", json.dumps(items))
    out = dataset / "review" / f"{split}.html"
    out.write_text(page, encoding="utf-8")
    return out


def import_answers(dataset: Path, split: str = "test", answers: Path | None = None) -> dict:
    answers = answers or dataset / "review" / f"{split}_answers.csv"
    with (dataset / "split_crops.csv").open(encoding="utf-8", newline="") as f:
        crops = {r["crop_path"]: r for r in csv.DictReader(f)}
    with answers.open(encoding="utf-8", newline="") as f:
        given = list(csv.DictReader(f))

    rows, problems = [], []
    for a in given:
        crop = crops.get(a["crop_path"])
        verdict = a["verdict"].strip().lower()
        if crop is None:
            problems.append(f"unknown crop {a['crop_path']}")
        elif verdict not in VERDICTS:
            continue  # not reviewed yet
        elif verdict == "ok":
            rows.append({**crop, "verdict": verdict, "verified_plate": crop["plate_hint"]})
        elif verdict == "name":
            typed = a["plate_correct"].strip().upper().replace("-", "").replace(" ", "")
            if canonical(typed) is None:
                problems.append(f"{a['crop_path']}: '{a['plate_correct']}' is not a valid plate")
                continue
            rows.append({**crop, "verdict": verdict, "verified_plate": typed})
        else:
            rows.append({**crop, "verdict": verdict, "verified_plate": ""})

    columns = ["crop_path", "image_path", "plate", "camera", "day", "verdict", "plate_hint", "verified_plate", "pred_plate", "pred_prob"]
    with (dataset / f"verified_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for r in rows:
            w.writerow([r[c] for c in columns])
    design_path = dataset / "review" / f"{split}_sample.json"
    design = json.loads(design_path.read_text(encoding="utf-8")) if design_path.exists() else None
    if design:
        sampled = _sampled(design)
        in_sample = [r for r in rows if r["crop_path"] in sampled]
        if len(rows) != len(in_sample):
            problems.append(f"{len(rows) - len(in_sample)} answers are for crops outside the sample and were ignored "
                            "(they would bias the estimate)")
        rows = in_sample
        for r in rows:
            r["stratum"] = design["stratum_of"][r["crop_path"]]
    return {"rows": rows, "problems": problems, "total_crops": len(select(dataset, split)), "design": design}


def _sampled(design: dict) -> set[str]:
    """The crops of the sample: the first ``n`` of each stratum, in the stable order ``stratum_of`` keeps them in."""
    seen: dict[str, int] = defaultdict(int)
    picked = set()
    for crop, k in design["stratum_of"].items():
        if seen[k] < design["strata"][k]["n"]:
            picked.add(crop)
            seen[k] += 1
    return picked


def _estimate(rows: list[dict], design: dict) -> dict[str, float]:
    """One stratified estimate. Per stratum, the answered crops stand for all N crops of that stratum."""
    answered: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        answered[r["stratum"]].append(r)
    totals: dict[str, float] = defaultdict(float)
    for k, items in answered.items():
        weight = design["strata"][k]["N"] / len(items)
        for r in items:
            readable = r["verdict"] in ("ok", "name")
            totals["crops"] += weight
            totals["readable"] += weight * readable
            totals["notplate"] += weight * (r["verdict"] == "notplate")
            totals["ok"] += weight * (r["verdict"] == "ok")
            totals["correct"] += weight * (readable and r["pred_plate"] == r["verified_plate"])
            totals["agree"] += weight * (readable and r["pred_plate"] == r["plate_hint"])
            confident = float(r["pred_prob"]) >= 0.9
            totals["confident"] += weight * confident
            totals["conf_readable"] += weight * (readable and confident)
            totals["conf_correct"] += weight * (readable and confident and r["pred_plate"] == r["verified_plate"])
    nan = float("nan")
    return {
        "accuracy": totals["correct"] / totals["readable"] if totals["readable"] else nan,
        "agreement": totals["agree"] / totals["readable"] if totals["readable"] else nan,
        "name_right": totals["ok"] / totals["readable"] if totals["readable"] else nan,
        "notplate": totals["notplate"] / totals["crops"] if totals["crops"] else nan,
        "readable_share": totals["readable"] / totals["crops"] if totals["crops"] else nan,
        "conf_accuracy": totals["conf_correct"] / totals["conf_readable"] if totals["conf_readable"] else nan,
        "conf_coverage": totals["confident"] / totals["crops"] if totals["crops"] else nan,
    }


def estimate_with_interval(rows: list[dict], design: dict, seed: int = 0) -> dict[str, tuple[float, float, float]]:
    """Stratified estimates with a 95% bootstrap interval (resampling inside each stratum): ``{name: (estimate, low, high)}``."""
    rng = random.Random(seed)
    point = _estimate(rows, design)
    by_stratum: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_stratum[r["stratum"]].append(r)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP):
        resample = [r for items in by_stratum.values() for r in rng.choices(items, k=len(items))]
        for name, value in _estimate(resample, design).items():
            if value == value:  # drop NaN
                draws[name].append(value)
    out = {}
    for name, value in point.items():
        d = sorted(draws[name])
        out[name] = (value, d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]) if len(d) > 100 else (value, float("nan"), float("nan"))
    return out


def _sampled_summary(result: dict) -> str:
    rows, design = result["rows"], result["design"]
    counts = Counter(r["verdict"] for r in rows)
    sample_total = sum(v["n"] for v in design["strata"].values())
    lines = [f"STRATIFIED sample: answered {len(rows)} of {sample_total} sampled crops (the test set has {result['total_crops']}): "
             + ", ".join(f"{v} {counts.get(v, 0)}" for v in VERDICTS)]
    for problem in result["problems"][:10]:
        lines.append(f"  problem: {problem}")
    lines.append("  strata (size N, sampled n, answered):")
    answered = Counter(r["stratum"] for r in rows)
    for k, v in design["strata"].items():
        lines.append(f"    {k} {v['what']:<32} N={v['N']:>4} n={v['n']:>3} answered={answered.get(k, 0)}")
    missing = [k for k, v in design["strata"].items() if v["N"] and not answered.get(k)]
    if missing:
        lines.append(f"  NOT ENOUGH: no answers yet in {', '.join(missing)}; the estimates below leave those crops out.")
    if not rows:
        return "\n".join(lines)

    est = estimate_with_interval(rows, design)

    def fmt(name: str) -> str:
        v, lo, hi = est[name]
        return f"{v:6.1%}   (95% CI {lo:.1%} to {hi:.1%})"

    lines.append("estimates for the whole test set:")
    lines.append(f"  RECOGNIZER exact, on readable plates      {fmt('accuracy')}")
    lines.append(f"  (agreement with the file name alone       {fmt('agreement')})")
    lines.append(f"  file name is the right plate              {fmt('name_right')}")
    lines.append(f"  crops that are not plates                 {fmt('notplate')}")
    lines.append(f"  crops with a readable plate               {fmt('readable_share')}")
    lines.append(f"  reads with p >= 0.9: share of all crops   {fmt('conf_coverage')}")
    lines.append(f"  reads with p >= 0.9: exact on readable    {fmt('conf_accuracy')}")
    return "\n".join(lines)


def summarize(result: dict) -> str:
    if result.get("design"):
        return _sampled_summary(result)
    rows = result["rows"]
    counts = Counter(r["verdict"] for r in rows)
    lines = [f"reviewed {len(rows)} of {result['total_crops']} crops: " + ", ".join(f"{v} {counts.get(v, 0)}" for v in VERDICTS)]
    for p in result["problems"][:10]:
        lines.append(f"  problem: {p}")
    if not rows:
        return "\n".join(lines)

    real = [r for r in rows if r["verdict"] in ("ok", "name")]
    if counts["ok"] + counts["name"]:
        lines.append(f"file name right when a plate is readable: {counts['ok']}/{len(real)} = {counts['ok'] / len(real):.1%}")
    not_plate = counts["notplate"]
    lines.append(f"crops that are not plates: {not_plate}/{len(rows)} = {not_plate / len(rows):.1%} (detector false positives on this set)")

    def exact(subset: list[dict]) -> tuple[int, int]:
        return sum(r["pred_plate"] == r["verified_plate"] for r in subset), len(subset)

    hit, n = exact(real)
    lines.append(f"RECOGNIZER on verified readable plates: {hit}/{n} = {hit / max(n, 1):.1%} exact"
                 f"   (agreement with the file name alone was {sum(r['pred_plate'] == r['plate_hint'] for r in real) / max(n, 1):.1%})")
    lines.append("  by confidence of the reading:")
    for name, lo, hi in (("p>=0.9", 0.9, 1.01), ("0.5<=p<0.9", 0.5, 0.9), ("p<0.5", 0.0, 0.5)):
        sub = [r for r in real if lo <= float(r["pred_prob"]) < hi]
        if sub:
            h, m = exact(sub)
            lines.append(f"    {name:>10}: {h}/{m} = {h / m:.1%}")
    by_camera: dict[str, list[dict]] = defaultdict(list)
    for r in real:
        by_camera[r["camera"].split(".")[-1]].append(r)
    lines.append("  by camera: " + ", ".join(f".{c}: {exact(v)[0]}/{len(v)}" for c, v in sorted(by_camera.items())))

    swaps = Counter((a, b) for r in real if len(r["pred_plate"]) == 7 and r["pred_plate"] != r["verified_plate"]
                    for a, b in zip(r["verified_plate"], r["pred_plate"]) if a != b)
    if swaps:
        lines.append("  most common confusions (true -> read): " + ", ".join(f"{a}->{b} {n}" for (a, b), n in swaps.most_common(8)))
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Human review of plate crops.")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the review page")
    b.add_argument("dataset", type=Path)
    b.add_argument("--split", default="test", choices=["train", "val", "test"])
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--sample", type=int, default=None, metavar="N",
                   help="review a stratified sample of N crops instead of all of them (the importer reports confidence intervals)")
    b.add_argument("--show-model", action="store_true", help="show the model's reading from the start (it is hidden by default)")
    i = sub.add_parser("import", help="read the exported answers and report")
    i.add_argument("dataset", type=Path)
    i.add_argument("--split", default="test", choices=["train", "val", "test"])
    i.add_argument("--answers", type=Path, default=None)
    args = p.parse_args()

    if args.command == "build":
        print(f"review page -> {build(args.dataset, args.split, args.seed, args.show_model, args.sample)}")
    else:
        print(summarize(import_answers(args.dataset, args.split, args.answers)))


_TEMPLATE = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#14161a; --card:#1d2026; --line:#2c3038; --text:#e8eaed; --dim:#9aa0a6; --ok:#34a853; --name:#fbbc04; --not:#ea4335; --unr:#8ab4f8; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.4 system-ui, "Segoe UI", sans-serif; }
  header { position:sticky; top:0; z-index:5; background:#101216; border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:10px 18px; align-items:center; }
  header h1 { font-size:16px; margin:0; }
  #progress { color:var(--dim); font-variant-numeric:tabular-nums; }
  #bar { height:4px; background:var(--line); flex-basis:100%; border-radius:2px; overflow:hidden; }
  #bar i { display:block; height:100%; width:0; background:var(--ok); transition:width .2s; }
  button, select { background:var(--card); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:5px 10px; font:inherit; cursor:pointer; }
  button:hover { border-color:#5f6368; }
  label { color:var(--dim); display:inline-flex; gap:6px; align-items:center; cursor:pointer; }
  .help { color:var(--dim); font-size:13px; }
  kbd { background:#2a2e36; border:1px solid #3c4048; border-bottom-width:2px; border-radius:4px; padding:0 5px; font:12px ui-monospace, Consolas, monospace; color:var(--text); }
  main { max-width:980px; margin:0 auto; padding:14px 16px 80px; }
  .card { display:grid; grid-template-columns:minmax(220px,300px) 1fr; gap:10px 18px; align-items:center; background:var(--card); border:1px solid var(--line); border-left:5px solid var(--line); border-radius:8px; padding:10px 12px; margin:8px 0; }
  .card.cur { outline:2px solid #8ab4f8; }
  .card.v-ok { border-left-color:var(--ok); } .card.v-name { border-left-color:var(--name); }
  .card.v-notplate { border-left-color:var(--not); } .card.v-unreadable { border-left-color:var(--unr); }
  .shot { display:flex; align-items:center; justify-content:center; background:#0b0c0f; border-radius:6px; min-height:84px; }
  .shot img { max-width:100%; max-height:110px; image-rendering:auto; }
  .hint { font:600 26px ui-monospace, Consolas, monospace; letter-spacing:.06em; }
  .meta { color:var(--dim); font-size:13px; margin-top:2px; }
  .meta a { color:#8ab4f8; }
  .model { color:#7ee787; font:15px ui-monospace, Consolas, monospace; margin-top:2px; }
  .actions { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; align-items:center; }
  .actions button.on.ok { background:var(--ok); border-color:var(--ok); color:#06210f; }
  .actions button.on.name { background:var(--name); border-color:var(--name); color:#2b2100; }
  .actions button.on.notplate { background:var(--not); border-color:var(--not); color:#fff; }
  .actions button.on.unreadable { background:var(--unr); border-color:var(--unr); color:#0a1f3d; }
  input.fix { width:9em; background:#0f1115; color:var(--text); border:1px solid var(--line); border-radius:6px; padding:5px 8px; font:16px ui-monospace, Consolas, monospace; text-transform:uppercase; }
  input.fix.bad { border-color:var(--not); }
  .fixmsg { font-size:13px; margin-top:6px; color:var(--not); }
  .fixmsg.ok { color:var(--ok); }
  .fixmsg:empty { display:none; }
  .hide { display:none !important; }
  @media (max-width:640px){ .card{ grid-template-columns:1fr; } }
  @media (max-height:760px), (max-width:760px){ header { position:static; } }  /* a tall sticky header would cover the cards */
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1>
  <span id="progress"></span>
  <select id="filter" title="Filtrar">
    <option value="all">Todos</option><option value="pending">Pendentes</option><option value="problem">Com problema</option>
  </select>
  <label><input type="checkbox" id="showmodel"> mostrar leitura do modelo</label>
  <button id="export">Exportar CSV</button>
  <button id="reset" title="Apaga as respostas deste navegador">Recomeçar</button>
  <div id="bar"><i></i></div>
  <div class="help">A placa que você <b>vê</b> é a do nome? &nbsp;
    <kbd>o</kbd>/<kbd>Enter</kbd> sim &nbsp; <kbd>n</kbd> outra placa (digite a que você vê) &nbsp;
    <kbd>x</kbd> o recorte não tem placa (mesmo que o nome esteja certo) &nbsp; <kbd>i</kbd> ilegível ou cortada &nbsp; <kbd>Backspace</kbd> desfazer &nbsp; <kbd>↑</kbd><kbd>↓</kbd> mover</div>
</header>
<main id="list"></main>
<script>
const SPLIT = __SPLIT__, LEGACY = __LEGACY__, DATA = __DATA__;
const KEY = "placaocr-review-by-crop-" + SPLIT;   // answers are stored per crop, so a bigger sample later keeps them
const K = i => DATA[i].crop.replace(/^\.\.\//, "");
const LABELS = { ok:"É esta", name:"Outra placa", notplate:"Recorte sem placa", unreadable:"Ilegível" };
let state = {};
try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) { state = {}; }
try {   // first version of this page: answers were stored by position in the full list
  const old = JSON.parse(localStorage.getItem(LEGACY.key) || "null");
  if (old) { Object.entries(old).forEach(([i, v]) => { const c = LEGACY.order[+i]; if (c && !state[c]) state[c] = v; }); }
} catch (e) {}
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} }

const list = document.getElementById("list");
const cards = [];
const drafts = {};   // what was typed in the 'placa certa' box and not saved yet, per crop: never lost by a repaint
let cur = 0;

DATA.forEach((d, i) => {
  const el = document.createElement("div");
  el.className = "card"; el.dataset.i = i;
  el.innerHTML =
    '<div class="shot"><img loading="lazy" alt=""></div>' +
    '<div><div class="hint"></div><div class="meta"></div><div class="model"></div>' +
    '<div class="actions">' +
      '<button data-v="ok" class="ok">É esta (o)</button>' +
      '<input class="fix" placeholder="placa certa" maxlength="8" spellcheck="false">' +
      '<button data-v="name" class="name">Outra placa (n)</button>' +
      '<button data-v="notplate" class="notplate" title="O recorte não mostra uma placa (chão, para-choque, parede...). Use mesmo que o nome esteja certo para o veículo.">Recorte sem placa (x)</button>' +
      '<button data-v="unreadable" class="unreadable" title="Há placa, mas ninguém consegue ler, ou só um pedaço dela aparece no recorte.">Ilegível / cortada (i)</button>' +
    '</div><div class="fixmsg"></div></div></div>';
  el.querySelector("img").src = d.crop;
  el.querySelector(".hint").textContent = d.hint;
  const m = el.querySelector(".meta");
  m.append("#" + (i + 1) + " · câmera ." + d.cam + " · ");
  const a = document.createElement("a"); a.href = d.frame; a.target = "_blank"; a.textContent = "ver quadro inteiro"; m.append(a);
  el.querySelector(".model").textContent = "modelo leu: " + (d.pred || "—") + "  (p=" + d.p.toFixed(2) + ")";
  el.addEventListener("click", ev => { if (!ev.target.closest("button,input,a")) setCur(i); });
  el.querySelectorAll("button[data-v]").forEach(b => b.addEventListener("click", () => {
    setCur(i);
    if (b.dataset.v === "name") { if (normalizePlate(cards[i].querySelector("input.fix").value)) commitName(i); else focusFix(i); }
    else { answer(i, b.dataset.v); }
  }));
  const fix = el.querySelector("input.fix");
  fix.addEventListener("keydown", ev => {
    if (ev.key === "Enter") { ev.preventDefault(); commitName(i); }
    else if (ev.key === "Escape") { fix.blur(); }
    ev.stopPropagation();
  });
  fix.addEventListener("input", () => { drafts[K(i)] = fix.value; fix.classList.remove("bad"); showMsg(i, ""); });
  fix.addEventListener("focus", () => { if (cur !== i) setCur(i); });   // typing in a card makes it the current one
  fix.addEventListener("blur", () => {   // leaving the field with a complete plate saves it
    const t = normalizePlate(fix.value), s = state[K(i)];
    if (t && validPlate(t) && !(s && s.v === "name" && s.plate === t)) commitName(i, false);
  });
  list.append(el); cards.push(el);
});

function validPlate(t) { return /^[A-Z]{3}[0-9]{4}$/.test(t) || /^[A-Z]{3}[0-9][A-Z][0-9]{2}$/.test(t); }
function normalizePlate(t) { return t.toUpperCase().replace(/[^A-Z0-9]/g, ""); }

function paint(i) {
  const s = state[K(i)], el = cards[i];
  el.className = "card" + (s ? " v-" + s.v : "") + (i === cur ? " cur" : "");
  el.querySelectorAll("button[data-v]").forEach(b => b.className = b.dataset.v + (s && s.v === b.dataset.v ? " on " + b.dataset.v : ""));
  const fix = el.querySelector("input.fix"), msg = el.querySelector(".fixmsg");
  if (s && s.v === "name") { fix.value = s.plate || ""; msg.className = "fixmsg ok"; msg.textContent = "✔ salvo: " + (s.plate || ""); }
  else { if (document.activeElement !== fix) fix.value = drafts[K(i)] || ""; if (msg.classList.contains("ok")) { msg.className = "fixmsg"; msg.textContent = ""; } }
}
function showMsg(i, text) { const m = cards[i].querySelector(".fixmsg"); m.className = "fixmsg"; m.textContent = text; }
function updateProgress() {
  const mine = DATA.map((_, i) => state[K(i)]).filter(Boolean), n = DATA.length, done = mine.length;
  const c = {}; mine.forEach(s => c[s.v] = (c[s.v] || 0) + 1);
  document.getElementById("progress").textContent =
    done + " / " + n + " revisados  (ok " + (c.ok || 0) + ", outra placa " + (c.name || 0) + ", sem placa " + (c.notplate || 0) + ", ilegível " + (c.unreadable || 0) + ")";
  document.querySelector("#bar i").style.width = (100 * done / n) + "%";
}
function applyFilter() {
  const f = document.getElementById("filter").value;
  cards.forEach((el, i) => {
    const s = state[K(i)];
    const show = f === "all" || (f === "pending" && !s) || (f === "problem" && s && s.v !== "ok");
    el.classList.toggle("hide", !show);
  });
}
function visible(i) { return !cards[i].classList.contains("hide"); }
function setCur(i, scroll) {
  const old = cur; cur = i; paint(old); paint(i);
  if (scroll) cards[i].scrollIntoView({ block: "center", behavior: "smooth" });
}
function move(delta) {
  let j = cur + delta;
  while (j >= 0 && j < cards.length && !visible(j)) j += delta;
  if (j >= 0 && j < cards.length) setCur(j, true);
}
function answer(i, v, plate, advance = true) {
  state[K(i)] = v === "name" ? { v, plate } : { v };
  if (v === "name") delete drafts[K(i)];
  save(); paint(i); updateProgress();
  if (document.getElementById("filter").value !== "all") applyFilter();
  if (advance) { if (cur !== i) setCur(i); move(1); }   // always advance from the card that was answered
}
function focusFix(i) { const f = cards[i].querySelector("input.fix"); f.focus(); f.select(); }
function commitName(i, advance = true) {
  const f = cards[i].querySelector("input.fix"), t = normalizePlate(f.value);
  if (!t) { f.classList.add("bad"); showMsg(i, "Digite a placa que você vê no recorte."); return false; }
  if (!validPlate(t)) {
    f.classList.add("bad");
    showMsg(i, "Placa incompleta: são 3 letras + 4 dígitos (ABC1234) ou 3 letras + dígito + letra + 2 dígitos (ABC1D23). Se não dá para ler tudo, use Ilegível.");
    return false;
  }
  answer(i, "name", t, advance);
  if (document.activeElement === f) f.blur();   // state is already saved, so the blur handler does nothing
  return true;
}
function clearAnswer(i) { delete state[K(i)]; save(); paint(i); updateProgress(); }

document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT" || ev.target.tagName === "SELECT" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const k = ev.key.toLowerCase();
  if (k === "o" || k === "enter" || k === " ") { ev.preventDefault(); answer(cur, "ok"); }
  else if (k === "x") answer(cur, "notplate");
  else if (k === "i") answer(cur, "unreadable");
  else if (k === "n") { ev.preventDefault(); focusFix(cur); }
  else if (k === "backspace") { ev.preventDefault(); clearAnswer(cur); }
  else if (k === "arrowdown" || k === "j") { ev.preventDefault(); move(1); }
  else if (k === "arrowup" || k === "k") { ev.preventDefault(); move(-1); }
});

document.getElementById("filter").addEventListener("change", applyFilter);
const showModel = document.getElementById("showmodel");
showModel.checked = __SHOW_MODEL__;
function applyModel() { document.querySelectorAll(".model").forEach(e => e.classList.toggle("hide", !showModel.checked)); }
showModel.addEventListener("change", applyModel);
document.getElementById("reset").addEventListener("click", () => {
  if (confirm("Apagar todas as respostas deste navegador?")) { state = {}; save(); cards.forEach((_, i) => paint(i)); updateProgress(); applyFilter(); }
});
document.getElementById("export").addEventListener("click", () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"';
  const lines = ["crop_path,plate_hint,verdict,plate_correct"];
  DATA.forEach((d, i) => {
    const s = state[K(i)]; if (!s) return;
    lines.push([q(K(i)), q(d.hint), q(s.v), q(s.plate || "")].join(","));
  });
  const blob = new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = SPLIT + "_answers.csv";
  document.body.append(a); a.click(); a.remove();
});

cards.forEach((_, i) => paint(i)); applyModel(); updateProgress(); applyFilter(); setCur(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
