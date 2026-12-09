"""`bgrl-dash status`: the landing view as text.

status_payload(core, run=None) gathers, in-process through the server's
own routes (server.DashCore.get, no HTTP):
  status   GET /api/status                 scope, store, run ids, notes
  cards    GET /api/view/runs/cards        the most recently active runs
  table    GET /api/view/runs/table        one row per run
  evals    GET /api/runs                   checkpoints + newest mini-eval Elo
                                           (as estimated then) per run
  health   GET /api/view/health/grid       subtitle + status per cell, for
           ?runs=<runs shown in full>      those runs (or the one run asked)
`--json` prints that dict; render_text() prints one block for each of
those runs, or for the one run asked for (cycle, last cycle vs
typical, checkpoints and mini-evals, anchor scores per N with trends,
instability, Elo, alarm episodes, health cells, GPU, warnings, since last
look) and one line per other run. Every number and word comes from the
payloads (views/runs.py, views/health.py); nothing is re-decided here.
Torch-free; CPU only.
"""

from __future__ import annotations

from typing import Any, Mapping

from bgrl.dash import fmt
from bgrl.dash.server import DashCore

_SHAPE = {"ok": "●", "warn": "▲", "bad": "■", "muted": "○"}      # the alarm light


def status_payload(core: DashCore, run: str | None = None) -> dict[str, Any]:
    """The status dict (what `status --json` prints). `run` narrows it to
    one run (HttpError not_found for a run outside the scope)."""
    q = f"?runs={run}" if run else ""
    if run:
        core.check_runs([run])
    out: dict[str, Any] = {"status": core.get("/api/status"), "run": run,
                           "cards": core.get("/api/view/runs/cards" + q),
                           "table": core.get("/api/view/runs/table" + q)}
    # checkpoints and the newest mini-eval per run (the /api/runs card)
    out["evals"] = {c["run_id"]: {"ckpts": c["ckpts"], "last_step": c["last_step"],
                                  "n_evals": c["strength"]["n_evals"],
                                  "latest_elo": c["strength"]["latest_elo"]}
                    for c in core.get("/api/runs")["runs"]
                    if c["run_id"] in {r["run"] for r in out["table"]["rows"]}}
    shown = [r["run"] for r in out["table"]["rows"]] if run else \
        [c["run"] for c in out["cards"]["cards"]]
    out["health"] = core.get("/api/view/health/grid?runs=" + ",".join(shown)) if shown \
        else None
    return out


# ---- text -------------------------------------------------------------------------
def _strength_lines(s: Mapping[str, Any]) -> list[str]:
    if s.get("kind") == "coop":
        c = s.get("coop")
        return [f"mean return {c['text']} {c['ci']}" if c else "no evaluation yet"]
    names = {"learner_vs_bots": "1 learner vs bots",
             "bot_vs_learners": f"{s.get('anchor') or 'bot'} vs learners"}
    out = []
    for r in s.get("rows") or []:
        bits = []
        for d in s.get("designs") or []:
            c = r["cells"].get(d)
            if c:
                bits.append(f"{names[d]} {c['text']}"
                            + (f" {c['ci']}" if c.get("ci") else "")
                            + (f" {c['arrow']}" if c.get("arrow") else ""))
        if bits:
            out.append(f"{r['label']:>8}: " + " · ".join(bits))
    if not out:
        out.append("no anchor scores yet (first mini-eval pending)")
    if s.get("pooled_over_n"):
        out.append("mini-eval pools table sizes (pooled over N)")
    if s.get("elo"):
        e = s["elo"]
        out.append(f"Elo {e['text']} {e['spread']} · run-local (refit @ c{e.get('cycle')}, "
                   f"step {e.get('step')})")
    if s.get("drawdown"):                      # the Runs card's amber flag
        out.append(s["drawdown"]["text"])
    if s.get("instability"):
        i = s["instability"]
        out.append(f"instability {i['text']} ({i['word']}; {i['series']})")
    return out


def _health_lines(health: Mapping[str, Any] | None, run: str) -> list[str]:
    out = []
    for cell in (health or {}).get("cells") or []:
        if cell.get("more"):
            continue
        for ln in cell["lines"]:
            if ln["run"] != run:
                continue
            st = (ln.get("status") or {}).get("word") or ""
            out.append(f"{cell['title']:<9} {ln['text']}" + (f"  [{st}]" if st and st != "ok"
                                                               else ""))
    return out


def _evals_line(e: Mapping[str, Any] | None) -> str | None:
    if not e:
        return None
    bits = [f"{e['ckpts']} checkpoint{'s' if e['ckpts'] != 1 else ''}"
            + (f" (latest step {e['last_step']})" if e.get("last_step") is not None else ""),
            f"{e['n_evals']} mini-eval{'s' if e['n_evals'] != 1 else ''}"]
    x = e.get("latest_elo")
    if x and x.get("elo") is not None:
        ci = (f" [{fmt.elo(x['lo'])}, {fmt.elo(x['hi'])}]"
              if x.get("lo") is not None and x.get("hi") is not None else "")
        bits.append(f"newest {x.get('entrant') or x.get('step')} Elo {fmt.elo(x['elo'])}{ci} "
                    f"as estimated at c{x.get('cycle')}")
    return " · ".join(bits)


def _block(c: Mapping[str, Any], health: Mapping[str, Any] | None,
           evals: Mapping[str, Any] | None = None) -> list[str]:
    head = (f"{_SHAPE.get(c['light']['cls'], '○')} {c['run']}  cycle {c['cycle']} · "
            f"step {c['step_text']} · games {c['games_text']} · {c['last_cycle']['text']}")
    lines = [head]
    ind = "    "
    ev = _evals_line(evals)
    if ev:
        lines.append(ind + f"evals     {ev}")
    lines += [ind + "strength  " + x if i == 0 else ind + "          " + x
              for i, x in enumerate(_strength_lines(c["strength"]))]
    a = c["alarms"]
    lines.append(ind + f"alarms    {a['text']}" + (f" · {', '.join(a['badges'])}"
                                                    if a.get("badges") else ""))
    lines += [ind + "            " + i["line"] for i in a.get("items") or []]
    h = _health_lines(health, c["run"])
    lines += [ind + ("health    " if i == 0 else "          ") + x for i, x in enumerate(h)]
    if c.get("gpu"):
        g = c["gpu"]
        lines.append(ind + f"gpu       {g['text']} · peak {g['peak_text']}"
                     + ("  SPILLING" if g.get("spill") else ""))
    for w in c.get("warnings") or []:
        lines.append(ind + f"warning   {w.get('text', w)}")
    lines.append(ind + f"since     {c['since']['text']}")
    return lines


def _line(r: Mapping[str, Any]) -> str:
    hd = r["headline"]
    strength = (f"{hd['label']} {hd['text']}" + (f" {hd['ci']}" if hd.get("ci") else "")
                + (f" {hd['arrow']}" if hd.get("arrow") else "")) if hd.get("label") else \
        "no strength yet"
    return (f"  {r['run']:<24} c{r['cycle'] if r['cycle'] is not None else '–':<5} "
            f"step {r['step_text']:<6} updated {r['last_update_text']:<14} {strength} · "
            f"alarms {r['alarms']['text']}")


def render_text(p: Mapping[str, Any]) -> str:
    st = p["status"]
    rows = p["table"]["rows"]
    # one run asked for: its full block
    cards = rows if p.get("run") else p["cards"]["cards"]
    shown = {c["run"] for c in cards}
    when = fmt.datetime(st["now"])
    out = [f"{st['game']} · {len(rows)} run{'s' if len(rows) != 1 else ''} under "
           f"{st['runs_root']} · {when}"]
    out += [f"note: {n.get('text', n) if isinstance(n, Mapping) else n}"
            for n in st.get("notes") or []]
    for c in cards:
        out.append("")
        out += _block(c, p.get("health"), (p.get("evals") or {}).get(c["run"]))
    others = [r for r in rows if r["run"] not in shown]
    if others:
        out.append("")
        out.append("other runs:" if cards else "runs:")
        out += [_line(r) for r in others]
    return "\n".join(out) + "\n"


__all__ = ["status_payload", "render_text"]
