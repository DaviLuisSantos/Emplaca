"""Human review of whole frames: where does the pipeline lose the plate, and could the detector have found it?

    python -m placa_train.frame_review build data/real data/real/yield_new.jsonl --sample 150
    (open data/real/review/frames_test.html, answer, "Exportar CSV", save as data/real/review/frames_test_answers.csv)
    python -m placa_train.frame_review import data/real

For every sampled frame the page shows the frame with the boxes the detector produced, and the plate of the event (the file name).
You answer one thing: is that plate visible in this frame, and is there a box on it?

  found       the plate is visible (you could read it, or clearly see it) and a box sits on it
  missed      the plate is visible, but no box sits on it
  tileonly    (two-run mode) the plate is visible and only an ORANGE box sits on it, not a green one
  notvisible  the plate is not in the frame, hidden, or too small/blurred for anyone to make out

Two-run mode (``build ... --extra-run``): green boxes are the ones of the main run (the fast, whole-frame pass), orange boxes are the
ones the extra run (the same detector looking at tiles) adds. One answer per frame then measures BOTH configurations: the main one
finds the plate when its box is green, the extra one when it is green or orange.

Crossing this with what the pipeline did (read the plate right or not) splits every frame into one of four outcomes:
not visible / visible but missed by the detector / found but misread / found and read right. That is where the next effort belongs.

The sample is stratified by what the pipeline did (yielded / boxes but no yield / no box) and by camera (the far camera apart), so
the doubtful strata are reviewed heavily and the easy ones lightly; the importer reweights each stratum to its size and gives every
number a 95% interval, resampling whole plates because frames of one plate are not independent.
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

from .pipeline_yield import READ, load_frames, read_run

FAR_CAMERA = ".11"  # the wide camera whose plates are tiny
VERDICTS = ("found", "tileonly", "missed", "notvisible")
SHARES = {"yield|near": 0.12, "box|near": 0.24, "nobox|near": 0.24, "yield|far": 0.04, "box|far": 0.10, "nobox|far": 0.26}
BOOTSTRAP = 2000


def outcome_of(frame: dict, plates: list[dict]) -> str:
    """What the pipeline did with this frame: it read the event's plate / it produced boxes but did not / it produced none."""
    if any(p.get("plate") == frame["plate_hint"] and (p.get("probability") or 0.0) >= READ for p in plates):
        return "yield"
    return "box" if plates else "nobox"


def stratum_of(frame: dict, plates: list[dict]) -> str:
    return f"{outcome_of(frame, plates)}|{'far' if frame['camera'].endswith(FAR_CAMERA) else 'near'}"


def _overlap(a: dict, b: dict) -> float:
    ax2, ay2, bx2, by2 = a["x"] + a["width"], a["y"] + a["height"], b["x"] + b["width"], b["y"] + b["height"]
    w, h = min(ax2, bx2) - max(a["x"], b["x"]), min(ay2, by2) - max(a["y"], b["y"])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (a["width"] * a["height"] + b["width"] * b["height"] - inter)


def extra_only(primary: list[dict], extra: list[dict]) -> list[dict]:
    """Boxes of the extra run that no primary box already covers (IoU > 0.5)."""
    return [e for e in extra if all(_overlap(e["box"], p["box"]) <= 0.5 for p in primary)]


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    quota = {k: min(sizes.get(k, 0), round(total * SHARES[k])) for k in SHARES}
    while sum(quota.values()) < min(total, sum(sizes.values())):
        room = [k for k in SHARES if quota[k] < sizes.get(k, 0)]
        quota[max(room, key=lambda k: SHARES[k])] += 1
    while sum(quota.values()) > total:
        quota[max(quota, key=lambda k: quota[k])] -= 1
    return quota


def build(dataset: Path, run_path: Path, sample: int = 150, split: str = "test", seed: int = 1, extra_run: Path | None = None) -> Path:
    frames, run = load_frames(dataset, split), read_run(run_path)
    extra = read_run(extra_run) if extra_run else None
    strata_run = extra if extra is not None else run  # with an extra run, the strata follow the richer configuration
    names = sorted((n for n in frames if n in run and (extra is None or n in extra)), key=lambda n: hashlib.sha256(f"{seed}:{n}".encode()).hexdigest())
    if not names:
        raise SystemExit("no frames to review: the run has none of the kept frames of the split")
    by_stratum: dict[str, list[str]] = {k: [] for k in SHARES}
    for n in names:
        by_stratum[stratum_of(frames[n], strata_run[n])].append(n)
    quota = allocate({k: len(v) for k, v in by_stratum.items()}, sample)
    picked = {n for k in SHARES for n in by_stratum[k][: quota[k]]}
    chosen = [n for n in names if n in picked]

    design = {"seed": seed, "sample": sample,
              "strata": {k: {"N": len(by_stratum[k]), "n": quota[k]} for k in SHARES},
              "stratum_of": {n: stratum_of(frames[n], strata_run[n]) for n in names},
              "plate_of": {n: frames[n]["plate"] for n in names},
              "extra": extra is not None,
              "yield": {n: [outcome_of(frames[n], run[n]) == "yield", None if extra is None else outcome_of(frames[n], extra[n]) == "yield"]
                        for n in names}}
    out_dir = dataset / "review"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"frames_{split}_sample.json").write_text(json.dumps(design, indent=1), encoding="utf-8")

    items = []
    for n in chosen:
        r = frames[n]
        items.append({"key": n, "src": f"../{r['image_path']}", "hint": r["plate_hint"], "cam": r["camera"].split(".")[-1],
                      "w": int(r["width"]), "h": int(r["height"]),
                      "boxes": [{"x": p["box"]["x"], "y": p["box"]["y"], "w": p["box"]["width"], "h": p["box"]["height"],
                                 "d": round(p.get("detection") or 0, 2), "read": p.get("plate") or "", "p": round(p.get("probability") or 0, 2),
                                 "k": kind}
                                for kind, plates in (("p", run[n]), ("x", extra_only(run[n], extra[n]) if extra is not None else []))
                                for p in plates]})
    page = _TEMPLATE.replace("__TITLE__", html.escape(f"Quadros — {split}")).replace("__SPLIT__", json.dumps(split)).replace("__DATA__", json.dumps(items)).replace("__TWO__", "true" if extra is not None else "false")
    out = out_dir / f"frames_{split}.html"
    out.write_text(page, encoding="utf-8")
    return out


# --- import & estimates ------------------------------------------------------------------------------------------------------------

def _sampled(design: dict) -> set[str]:
    seen: dict[str, int] = defaultdict(int)
    picked = set()
    for name, k in design["stratum_of"].items():
        if seen[k] < design["strata"][k]["n"]:
            picked.add(name)
            seen[k] += 1
    return picked


def import_answers(dataset: Path, split: str = "test", answers: Path | None = None) -> dict:
    answers = answers or dataset / "review" / f"frames_{split}_answers.csv"
    design = json.loads((dataset / "review" / f"frames_{split}_sample.json").read_text(encoding="utf-8"))
    sampled = _sampled(design)
    rows, problems = [], []
    with answers.open(encoding="utf-8", newline="") as f:
        for a in csv.DictReader(f):
            name, verdict = Path(a["frame"]).name, a["verdict"].strip().lower()
            if verdict not in VERDICTS:
                continue
            if name not in sampled:
                problems.append(f"{name}: not in the sample, ignored")
                continue
            rows.append({"frame": name, "verdict": verdict, "stratum": design["stratum_of"][name], "plate": design["plate_of"][name]})
    return {"rows": rows, "design": design, "problems": problems}


def _estimate(rows: list[dict], design: dict, group: str | None = None) -> dict[str, float]:
    """Shares of ALL frames of the group (or of everything) in each outcome, and the detector's recall on visible plates.
    Keys without a prefix are for the main run; with an extra run, ``extra_*`` are the same for main + extra boxes together."""
    answered: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if group is None or r["stratum"].endswith("|" + group):
            answered[r["stratum"]].append(r)
    two = bool(design.get("extra"))
    t: dict[str, float] = defaultdict(float)
    for k, items in answered.items():
        w = design["strata"][k]["N"] / len(items)
        for r in items:
            yp, ye = design.get("yield", {}).get(r["frame"], [k.startswith("yield|"), None])
            v = r["verdict"]
            visible = v != "notvisible"
            t["frames"] += w
            t["notvisible"] += w * (v == "notvisible")
            t["visible"] += w * visible
            # main run: its box is the green one
            t["found"] += w * (v == "found")
            t["missed"] += w * (v in ("missed", "tileonly"))
            t["found_misread"] += w * (v == "found" and not yp)
            t["found_right"] += w * (v == "found" and bool(yp))
            if two:  # main + extra: a green or an orange box
                t["e_found"] += w * (v in ("found", "tileonly"))
                t["e_missed"] += w * (v == "missed")
                t["e_found_misread"] += w * (v in ("found", "tileonly") and not ye)
                t["e_found_right"] += w * (v in ("found", "tileonly") and bool(ye))
    nan = float("nan")
    n = t["frames"]

    def share(key: str) -> float:
        return t[key] / n if n else nan

    out = {"notvisible": share("notvisible"), "missed": share("missed"), "found_misread": share("found_misread"),
           "found_right": share("found_right"), "visible": share("visible"),
           "recall": t["found"] / t["visible"] if t["visible"] else nan,
           "read_given_found": t["found_right"] / t["found"] if t["found"] else nan}
    if two:
        out.update({"extra_missed": share("e_missed"), "extra_found_misread": share("e_found_misread"),
                    "extra_found_right": share("e_found_right"),
                    "extra_recall": t["e_found"] / t["visible"] if t["visible"] else nan,
                    "extra_read_given_found": t["e_found_right"] / t["e_found"] if t["e_found"] else nan})
    return out


def estimate_with_interval(rows: list[dict], design: dict, group: str | None = None, seed: int = 0) -> dict[str, tuple[float, float, float]]:
    point = _estimate(rows, design, group)
    by_plate: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_plate[r["plate"]].append(r)
    plates, rng = list(by_plate), random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOTSTRAP):
        sample = [r for p in rng.choices(plates, k=len(plates)) for r in by_plate[p]]
        for name, v in _estimate(sample, design, group).items():
            if v == v:
                draws[name].append(v)
    out = {}
    for name, v in point.items():
        d = sorted(draws[name])
        out[name] = (v, d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1]) if len(d) > 100 else (v, float("nan"), float("nan"))
    return out


def summarize(result: dict) -> str:
    rows, design = result["rows"], result["design"]
    counts = Counter(r["verdict"] for r in rows)
    total = sum(v["n"] for v in design["strata"].values())
    lines = [f"answered {len(rows)} of {total} sampled frames ({sum(v['N'] for v in design['strata'].values())} frames in the test set): "
             + ", ".join(f"{v} {counts.get(v, 0)}" for v in VERDICTS)]
    lines += [f"  problem: {p}" for p in result["problems"][:8]]
    lines.append("  strata (size N, sampled n, answered):")
    answered = Counter(r["stratum"] for r in rows)
    for k, v in design["strata"].items():
        lines.append(f"    {k:<12} N={v['N']:>4} n={v['n']:>3} answered={answered.get(k, 0)}")
    if not rows:
        return "\n".join(lines)

    def fmt(est: dict, key: str) -> str:
        v, lo, hi = est[key]
        return f"{v:6.1%}  ({lo:.1%} to {hi:.1%})"

    for title, group in (("ALL CAMERAS", None), ("cameras other than " + FAR_CAMERA, "near"), ("far camera " + FAR_CAMERA, "far")):
        if group and not any(r["stratum"].endswith("|" + group) for r in rows):
            continue
        est = estimate_with_interval(rows, design, group)
        lines.append(f"\n{title}: where every frame ends up")
        lines.append(f"  plate not visible in the frame            {fmt(est, 'notvisible')}")
        lines.append(f"  visible, the detector MISSED it           {fmt(est, 'missed')}")
        lines.append(f"  visible, found, but misread               {fmt(est, 'found_misread')}")
        lines.append(f"  visible, found and read right             {fmt(est, 'found_right')}")
        lines.append(f"  detector recall on visible plates         {fmt(est, 'recall')}")
        lines.append(f"  recognizer, when the plate was found      {fmt(est, 'read_given_found')}")
        if "extra_recall" in est:
            lines.append(f"  --- with the extra boxes as well (whole frame + tiles):")
            lines.append(f"  visible, MISSED even so                   {fmt(est, 'extra_missed')}")
            lines.append(f"  visible, found, but misread               {fmt(est, 'extra_found_misread')}")
            lines.append(f"  visible, found and read right             {fmt(est, 'extra_found_right')}")
            lines.append(f"  detector recall on visible plates         {fmt(est, 'extra_recall')}")
            lines.append(f"  recognizer, when the plate was found      {fmt(est, 'extra_read_given_found')}")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description="Review whole frames: where does the pipeline lose the plate?")
    sub = p.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("dataset", type=Path)
    b.add_argument("run", type=Path, help="output of `emplaca read --json` over the kept frames of the split")
    b.add_argument("--sample", type=int, default=150)
    b.add_argument("--split", default="test")
    b.add_argument("--seed", type=int, default=1)
    b.add_argument("--extra-run", type=Path, default=None, help="a second run (e.g. with tiles): its extra boxes are drawn in orange")
    i = sub.add_parser("import")
    i.add_argument("dataset", type=Path)
    i.add_argument("--split", default="test")
    i.add_argument("--answers", type=Path, default=None)
    args = p.parse_args()
    if args.command == "build":
        print(f"review page -> {build(args.dataset, args.run, args.sample, args.split, args.seed, args.extra_run)}")
    else:
        print(summarize(import_answers(args.dataset, args.split, args.answers)))


_TEMPLATE = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#14161a; --card:#1d2026; --line:#2c3038; --text:#e8eaed; --dim:#9aa0a6; --ok:#34a853; --warn:#fbbc04; --bad:#ea4335; --blue:#8ab4f8; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.4 system-ui,"Segoe UI",sans-serif; }
  header { background:#101216; border-bottom:1px solid var(--line); padding:10px 16px; display:flex; flex-wrap:wrap; gap:8px 18px; align-items:center; }
  @media (min-height:800px) and (min-width:900px) { header { position:sticky; top:0; z-index:5; } }
  header h1 { font-size:16px; margin:0; } #progress { color:var(--dim); } .help { color:var(--dim); font-size:13px; flex-basis:100%; }
  #bar { height:4px; background:var(--line); flex-basis:100%; border-radius:2px; overflow:hidden; } #bar i { display:block; height:100%; width:0; background:var(--ok); }
  button, select { background:var(--card); color:var(--text); border:1px solid var(--line); border-radius:6px; padding:5px 10px; font:inherit; cursor:pointer; }
  label { color:var(--dim); display:inline-flex; gap:6px; align-items:center; cursor:pointer; }
  kbd { background:#2a2e36; border:1px solid #3c4048; border-bottom-width:2px; border-radius:4px; padding:0 5px; font:12px ui-monospace,Consolas,monospace; color:var(--text); }
  main { max-width:1180px; margin:0 auto; padding:14px 16px 80px; }
  .card { background:var(--card); border:1px solid var(--line); border-left:5px solid var(--line); border-radius:8px; padding:10px 12px; margin:14px 0; }
  .card.cur { outline:2px solid var(--blue); } .card.v-found { border-left-color:var(--ok); } .card.v-tileonly { border-left-color:#ff9f1a; } .card.v-missed { border-left-color:var(--bad); } .card.v-notvisible { border-left-color:#8a8f98; }
  .top { display:flex; flex-wrap:wrap; gap:6px 18px; align-items:baseline; margin-bottom:8px; }
  .hint { font:600 28px ui-monospace,Consolas,monospace; letter-spacing:.07em; } .meta { color:var(--dim); font-size:13px; } .meta a { color:var(--blue); }
  .frame { position:relative; line-height:0; background:#000; } .frame img { width:100%; height:auto; display:block; } .frame svg { position:absolute; inset:0; width:100%; height:100%; }
  .frame rect { fill:none; stroke:#34e06a; stroke-width:2; vector-effect:non-scaling-stroke; } .frame text { fill:#34e06a; font:600 11px ui-monospace,Consolas,monospace; }
  .frame rect.x { stroke:#ff9f1a; } .frame text.x { fill:#ff9f1a; }
  .actions { display:flex; flex-wrap:wrap; gap:8px; margin-top:10px; }
  .actions button.on.found { background:var(--ok); border-color:var(--ok); color:#06210f; } .actions button.on.missed { background:var(--bad); border-color:var(--bad); color:#fff; }
  .actions button.on.notvisible { background:#8a8f98; border-color:#8a8f98; color:#111; } .actions button.on.tileonly { background:#ff9f1a; border-color:#ff9f1a; color:#2b1600; }
  .hide { display:none !important; } .nobox { color:var(--warn); font-size:13px; }
</style>
</head>
<body>
<header>
  <h1>__TITLE__</h1><span id="progress"></span>
  <select id="filter"><option value="all">Todos</option><option value="pending">Pendentes</option></select>
  <label><input type="checkbox" id="showreads"> mostrar leituras</label>
  <button id="export">Exportar CSV</button><button id="reset">Recomeçar</button>
  <div id="bar"><i></i></div>
  <div class="help">A placa do evento (o nome grande) está visível neste quadro? <b style="color:#34e06a">Verde</b> = caixas do detector no quadro inteiro; <b style="color:#ff9f1a">laranja</b> = caixas que só a busca em tiles acrescenta.
    <kbd>f</kbd> visível, caixa <b>verde</b> nela &nbsp; <kbd>t</kbd> visível, só caixa <b>laranja</b> nela &nbsp; <kbd>m</kbd> visível, <b>sem</b> caixa nela &nbsp; <kbd>n</kbd> não visível / ilegível &nbsp;
    <kbd>Backspace</kbd> desfazer &nbsp; <kbd>↑</kbd><kbd>↓</kbd> mover. Dica: clique na imagem para abrir em tamanho real.</div>
</header>
<main id="list"></main>
<script>
const SPLIT = __SPLIT__, DATA = __DATA__, TWO = __TWO__, KEY = "placaocr-frames-" + SPLIT + (TWO ? "-two" : "");
let state = {}; try { state = JSON.parse(localStorage.getItem(KEY) || "{}"); } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(state)); } catch (e) {} };
const list = document.getElementById("list"), cards = []; let cur = 0;
DATA.forEach((d, i) => {
  const el = document.createElement("div"); el.className = "card";
  const boxes = d.boxes.map(b => '<rect class="' + b.k + '" x="' + b.x + '" y="' + b.y + '" width="' + b.w + '" height="' + b.h + '"/><text class="rd ' + b.k + '" x="' + b.x + '" y="' + Math.max(12, b.y - 4) + '">' + b.d.toFixed(2) + " " + (b.read || "-") + " p=" + b.p.toFixed(2) + "</text>").join("");
  el.innerHTML = '<div class="top"><span class="hint"></span><span class="meta"></span>' + (d.boxes.length ? "" : '<span class="nobox">o detector não desenhou nenhuma caixa</span>') + '</div>' +
    '<div class="frame"><img loading="lazy" alt=""><svg viewBox="0 0 ' + d.w + " " + d.h + '" preserveAspectRatio="none">' + boxes + "</svg></div>" +
    '<div class="actions"><button data-v="found" class="found">Visível, caixa VERDE nela (f)</button>' + (TWO ? '<button data-v="tileonly" class="tileonly">Visível, só caixa LARANJA nela (t)</button>' : "") + '<button data-v="missed" class="missed">Visível, SEM caixa nela (m)</button><button data-v="notvisible" class="notvisible">Não visível / ilegível (n)</button></div>';
  el.querySelector("img").src = d.src; el.querySelector(".hint").textContent = d.hint;
  const m = el.querySelector(".meta"); m.append("#" + (i + 1) + " · câmera ." + d.cam + " · ");
  const a = document.createElement("a"); a.href = d.src; a.target = "_blank"; a.textContent = "abrir em tamanho real"; m.append(a);
  el.addEventListener("click", ev => { if (!ev.target.closest("button,a")) setCur(i); });
  el.querySelectorAll("button").forEach(b => b.addEventListener("click", () => { setCur(i); answer(i, b.dataset.v); }));
  list.append(el); cards.push(el);
});
const K = i => DATA[i].key;
function paint(i) { const s = state[K(i)], el = cards[i]; el.className = "card" + (s ? " v-" + s : "") + (i === cur ? " cur" : "");
  el.querySelectorAll("button").forEach(b => b.className = b.dataset.v + (s === b.dataset.v ? " on " + b.dataset.v : "")); }
function progress() { const n = DATA.length, done = DATA.filter((_, i) => state[K(i)]).length, c = {}; DATA.forEach((_, i) => { const v = state[K(i)]; if (v) c[v] = (c[v] || 0) + 1; });
  document.getElementById("progress").textContent = done + " / " + n + " (verde " + (c.found || 0) + ", só laranja " + (c.tileonly || 0) + ", sem caixa " + (c.missed || 0) + ", não visível " + (c.notvisible || 0) + ")";
  document.querySelector("#bar i").style.width = (100 * done / n) + "%"; }
function applyFilter() { const f = document.getElementById("filter").value; cards.forEach((el, i) => el.classList.toggle("hide", f === "pending" && !!state[K(i)])); }
function setCur(i, scroll) { const o = cur; cur = i; paint(o); paint(i); if (scroll) cards[i].scrollIntoView({ block: "start", behavior: "smooth" }); }
function move(d) { let j = cur + d; while (j >= 0 && j < cards.length && cards[j].classList.contains("hide")) j += d; if (j >= 0 && j < cards.length) setCur(j, true); }
function answer(i, v) { state[K(i)] = v; save(); paint(i); progress(); applyFilter(); move(1); }
document.addEventListener("keydown", ev => { if (ev.target.tagName === "SELECT" || ev.ctrlKey || ev.metaKey || ev.altKey) return; const k = ev.key.toLowerCase();
  if (k === "f") answer(cur, "found"); else if (k === "t" && TWO) answer(cur, "tileonly"); else if (k === "m") answer(cur, "missed"); else if (k === "n") answer(cur, "notvisible");
  else if (k === "backspace") { ev.preventDefault(); delete state[K(cur)]; save(); paint(cur); progress(); }
  else if (k === "arrowdown" || k === "j") { ev.preventDefault(); move(1); } else if (k === "arrowup" || k === "k") { ev.preventDefault(); move(-1); } });
document.getElementById("filter").addEventListener("change", applyFilter);
const sr = document.getElementById("showreads"); const reads = () => document.querySelectorAll("text.rd").forEach(t => t.style.display = sr.checked ? "" : "none");
sr.addEventListener("change", reads); reads();
document.getElementById("reset").addEventListener("click", () => { if (confirm("Apagar as respostas deste navegador?")) { state = {}; save(); cards.forEach((_, i) => paint(i)); progress(); applyFilter(); } });
document.getElementById("export").addEventListener("click", () => {
  const q = s => '"' + String(s).replace(/"/g, '""') + '"', lines = ["frame,plate_hint,verdict"];
  DATA.forEach((d, i) => { const v = state[K(i)]; if (v) lines.push([q(d.key), q(d.hint), q(v)].join(",")); });
  const blob = new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }), a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "frames_" + SPLIT + "_answers.csv"; document.body.append(a); a.click(); a.remove(); });
cards.forEach((_, i) => paint(i)); progress(); applyFilter(); setCur(0);
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
