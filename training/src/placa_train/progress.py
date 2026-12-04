"""Training progress that anyone can watch without the process that wrote it: a JSON file and a self-refreshing HTML page.

The trainer calls :class:`ProgressReporter` as it goes. Every update rewrites, atomically,

  ``progress.json``    machine-readable state (status, step, loss, ETA, per-epoch metrics, heartbeat)
  ``dashboard.html``   open it in a browser: it reloads itself every few seconds, draws the curves, and turns red with a warning
                       when the heartbeat stops (the process died or the machine went to sleep)
  ``train.log``        one line per event, appended

Nothing here needs the trainer to be alive to be read: when the run ends (finished, interrupted, failed) the page stops
refreshing and keeps the final state.
"""

from __future__ import annotations

import html
import json
import os
import time
from pathlib import Path

REFRESH_SECONDS = 10
STALE_AFTER_SECONDS = 120  # no heartbeat for this long while "running": show the warning
MAX_CURVE_POINTS = 400
DEFAULT_COLUMNS = [("real_val", "Real val: exato vs nome"), ("real_val_near", "Real val (perto)"), ("synth_val", "Sintético fontes inéditas")]


class ProgressReporter:
    def __init__(self, out_dir: Path, run: str, total_steps: int, epochs: int, config: dict | None = None,
                 columns: list[tuple[str, str]] | None = None) -> None:
        """``columns``: (key, label) of the per-epoch metrics to show, the first being the one that picks the best epoch.
        Defaults to the recognizer's (real validation, near, synthetic with unseen fonts)."""
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.state: dict = {
            "run": run, "status": "running", "pid": os.getpid(), "message": "starting",
            "started_unix": time.time(), "updated_unix": time.time(),
            "step": 0, "total_steps": total_steps, "epoch": 0, "epochs": epochs,
            "loss": None, "samples_per_s": None, "eta_s": None,
            "history": [], "loss_curve": [], "final": None, "config": config or {},
            "columns": [list(c) for c in (columns or DEFAULT_COLUMNS)],
        }
        self._step_offset_time = time.perf_counter()
        self._step_offset = 0
        self._curve_every = 1

    # -- updates ----------------------------------------------------------------------------------------------------------
    def resume(self, step: int, history: list, loss_curve: list) -> None:
        """Continue a run that was interrupted: keep its history, restart the speed/ETA clock."""
        self.state.update(step=step, history=history, loss_curve=loss_curve, status="running", message=f"resumed at step {step}")
        self._step_offset_time, self._step_offset = time.perf_counter(), step
        self.log(f"resumed at step {step}")
        self.write()

    def step(self, step: int, loss: float, epoch: int, batch_size: int, message: str | None = None) -> None:
        elapsed = time.perf_counter() - self._step_offset_time
        done = step - self._step_offset
        rate = done * batch_size / elapsed if elapsed > 0 and done > 0 else None
        remaining = (self.state["total_steps"] - step) * (elapsed / done) if done > 0 else None
        self.state.update(step=step, loss=round(float(loss), 5), epoch=epoch, samples_per_s=round(rate, 1) if rate else None,
                          eta_s=round(remaining) if remaining is not None else None, status="running",
                          message=message or self.state["message"], updated_unix=time.time())
        curve = self.state["loss_curve"]
        curve.append([step, round(float(loss), 5)])
        if len(curve) > MAX_CURVE_POINTS:  # keep the file small on long runs: halve the density
            del curve[1::2]
        self.write()

    def epoch_done(self, entry: dict) -> None:
        self.state["history"].append(entry)
        self.state["updated_unix"] = time.time()
        self.log("epoch " + ", ".join(f"{k}={v}" for k, v in entry.items()))
        self.write()

    def note(self, message: str) -> None:
        self.state.update(message=message, updated_unix=time.time())
        self.log(message)
        self.write()

    def finish(self, status: str, message: str, final: dict | None = None) -> None:
        self.state.update(status=status, message=message, final=final, updated_unix=time.time(), eta_s=0 if status == "finished" else None)
        self.log(f"{status}: {message}")
        self.write()

    # -- output -----------------------------------------------------------------------------------------------------------
    def log(self, line: str) -> None:
        with (self.out_dir / "train.log").open("a", encoding="utf-8") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + line + "\n")

    def write(self) -> None:
        _atomic_write(self.out_dir / "progress.json", json.dumps(self.state, indent=1))
        _atomic_write(self.out_dir / "dashboard.html", render_dashboard(self.state))


def _atomic_write(path: Path, text: str) -> None:
    """Write-then-rename, so a browser (or anything else) never reads a half-written file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(5):  # Windows refuses the rename while a reader has the target open; retry briefly
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    tmp.replace(path)


def render_dashboard(state: dict) -> str:
    running = state["status"] == "running"
    refresh = f'<meta http-equiv="refresh" content="{REFRESH_SECONDS}">' if running else ""
    return (_PAGE.replace("__REFRESH__", refresh)
            .replace("__TITLE__", html.escape(f"{state['run']} — {state['status']}"))
            .replace("__STATE__", json.dumps(state).replace("</", "<\\/"))
            .replace("__STALE__", str(STALE_AFTER_SECONDS)))


_PAGE = r"""<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
__REFRESH__
<title>__TITLE__</title>
<style>
  :root { --bg:#14161a; --card:#1d2026; --line:#2c3038; --text:#e8eaed; --dim:#9aa0a6; --ok:#34a853; --warn:#fbbc04; --bad:#ea4335; --blue:#8ab4f8; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.45 system-ui,"Segoe UI",sans-serif; }
  main { max-width:960px; margin:0 auto; padding:18px 16px 60px; }
  h1 { font-size:20px; margin:0 0 4px; } .dim { color:var(--dim); }
  .badge { display:inline-block; padding:2px 10px; border-radius:99px; font-weight:600; font-size:13px; margin-left:8px; vertical-align:middle; }
  .running{background:#1b3a5c;color:var(--blue)} .finished{background:#1e4620;color:#7ee787} .interrupted{background:#4a3b00;color:var(--warn)} .failed,.stale{background:#4d1a17;color:#ff8f87}
  .bar { height:14px; background:var(--line); border-radius:7px; overflow:hidden; margin:14px 0 6px; } .bar i { display:block; height:100%; background:var(--blue); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; margin:14px 0; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px 12px; } .card b { display:block; font-size:20px; font-variant-numeric:tabular-nums; }
  .warn { background:#4d1a17; border:1px solid var(--bad); border-radius:8px; padding:10px 14px; margin:12px 0; display:none; }
  table { width:100%; border-collapse:collapse; margin-top:8px; font-variant-numeric:tabular-nums; } th,td { text-align:right; padding:5px 8px; border-bottom:1px solid var(--line); }
  th:first-child,td:first-child { text-align:left; } tr.best td { color:#7ee787; font-weight:600; }
  svg { width:100%; height:190px; background:var(--card); border:1px solid var(--line); border-radius:8px; } h2 { font-size:15px; margin:22px 0 4px; }
  pre { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:10px; overflow:auto; font-size:13px; }
</style>
</head>
<body><main>
<h1 id="title"></h1>
<div class="dim" id="sub"></div>
<div class="warn" id="warn"></div>
<div class="bar"><i id="fill"></i></div>
<div class="dim" id="pct"></div>
<div class="grid" id="cards"></div>
<h2>Perda de treino</h2><svg id="loss" viewBox="0 0 600 190" preserveAspectRatio="none"></svg>
<h2>Por época (validação)</h2><table id="hist"></table>
<div id="finalbox"></div>
<h2>Configuração</h2><pre id="cfg"></pre>
<script>
const S = __STATE__, STALE = __STALE__;
const fmt = s => { if (s == null) return "—"; s = Math.round(s); const h = Math.floor(s/3600), m = Math.floor(s%3600/60), x = s%60; return (h ? h+"h " : "") + (m || h ? m+"min " : "") + x+"s"; };
const pct = v => v == null ? "—" : (100*v).toFixed(1) + "%";
const ago = Date.now()/1000 - S.updated_unix;
const stale = S.status === "running" && ago > STALE;
document.getElementById("title").innerHTML = S.run + '<span class="badge ' + (stale ? "stale" : S.status) + '">' + (stale ? "PARECE PARADO" : {running:"rodando", finished:"concluído", interrupted:"interrompido", failed:"falhou"}[S.status]) + "</span>";
document.getElementById("sub").textContent = S.message + " · última atualização há " + fmt(ago) + " · pid " + S.pid;
if (stale) { const w = document.getElementById("warn"); w.style.display = "block";
  w.textContent = "Sem sinal de vida há " + fmt(ago) + ". O processo pode ter terminado, o computador pode ter entrado em suspensão ou o treino travou. Veja train.log nesta pasta; para continuar de onde parou, rode o mesmo comando com --resume."; }
const p = S.total_steps ? S.step / S.total_steps : 0;
document.getElementById("fill").style.width = (100*p) + "%";
document.getElementById("pct").textContent = "passo " + S.step + " de " + S.total_steps + " (" + (100*p).toFixed(1) + "%) · época " + S.epoch + " de " + S.epochs;
const last = S.history[S.history.length-1] || {};
const best = S.history.filter(h => h.best).slice(-1)[0] || {};
const COLS = S.columns || [["real_val","Real val: exato vs nome"],["real_val_near","Real val (perto)"],["synth_val","Sintético fontes inéditas"]];
const cards = [["Tempo restante", S.status === "running" ? fmt(S.eta_s) : "—"], ["Decorrido", fmt(S.updated_unix - S.started_unix)], ["Velocidade", S.samples_per_s ? S.samples_per_s + " amostras/s" : "—"],
  ["Perda atual", S.loss == null ? "—" : S.loss.toFixed(4)], [COLS[0][1] + " (agora)", pct(last[COLS[0][0]])], [COLS[0][1] + " (melhor)", pct(best[COLS[0][0]])]]
  .concat(COLS.slice(1).map(c => [c[1], pct(last[c[0]])]));
document.getElementById("cards").innerHTML = cards.map(c => '<div class="card"><span class="dim">' + c[0] + "</span><b>" + c[1] + "</b></div>").join("");
// loss curve
const c = S.loss_curve; const svg = document.getElementById("loss");
if (c.length > 1) {
  const xs = c.map(v => v[0]), ys = c.map(v => v[1]), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const X = v => 30 + 560 * (v - x0) / ((x1 - x0) || 1), Y = v => 175 - 160 * (v - y0) / ((y1 - y0) || 1);
  svg.innerHTML = '<polyline fill="none" stroke="#8ab4f8" stroke-width="2" points="' + c.map(v => X(v[0]).toFixed(1) + "," + Y(v[1]).toFixed(1)).join(" ") + '"/>' +
    '<text x="32" y="14" fill="#9aa0a6" font-size="11">' + y1.toFixed(3) + '</text><text x="32" y="186" fill="#9aa0a6" font-size="11">' + y0.toFixed(3) + "</text>";
}
// per-epoch table
const cols = [["epoch","Época"],["loss","Perda"]].concat(COLS).concat([["seconds","Tempo"]]);
document.getElementById("hist").innerHTML = "<tr>" + cols.map(c => "<th>" + c[1] + "</th>").join("") + "</tr>" +
  S.history.map(h => '<tr class="' + (h.best ? "best" : "") + '">' + cols.map(c => "<td>" + (c[0] === "epoch" ? h.epoch + (h.best ? " ★" : "") : c[0] === "loss" ? (h.loss == null ? "—" : h.loss.toFixed(4)) : c[0] === "seconds" ? fmt(h.seconds) : pct(h[c[0]])) + "</td>").join("") + "</tr>").join("");
if (S.final) {
  document.getElementById("finalbox").innerHTML = "<h2>Resultado final</h2><pre>" + S.final.report.replace(/&/g,"&amp;").replace(/</g,"&lt;") + "</pre>";
}
document.getElementById("cfg").textContent = JSON.stringify(S.config, null, 1);
</script>
</main></body></html>
"""
