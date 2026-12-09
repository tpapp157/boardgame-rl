"""Timing targets of the dashboard, marked slow:
  * fixture runs, served (refresher on): a warm 304 < 10 ms; a warm 200 of
    a 6-panel Health tab < 300 ms, both from the answer memo and rebuilt
    from the snapshots (memo cleared);
  * a synthetic 1,000-cycle run (250k dims rows): its SeriesIndex builds
    once, then a Health figure < 500 ms.
CPU only; timings are medians of a few repeats (a training job may share
the machine)."""

import http.client
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bgrl.dash import panels, series, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.tables import TABLES_VERSION, dims_str

pytestmark = pytest.mark.slow

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
CELLS = ("strength", "data", "learner", "value", "policy", "system")


def _get(app, path, etag=None):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=60)
    h = {"Host": f"127.0.0.1:{app.port}", "X-BGRL-Secret": app.secret}
    if etag:
        h["If-None-Match"] = etag
    t0 = time.perf_counter()
    c.request("GET", path, headers=h)
    r = c.getresponse()
    r.read()
    dt = time.perf_counter() - t0
    c.close()
    return r.status, r.getheader("ETag"), dt * 1000.0


def test_perf_fixture_304_and_health_tab(tmp_path):
    app = DashApp(RUNS, resolve_scope("hexrailway"),
                  store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                  clock=lambda: NOW)
    run = "hx_ts_mixaug"
    urls = [f"/api/figure/health/{c}?runs={run}&hl={run}" for c in CELLS]
    with app:
        tags = {u: _get(app, u)[1] for u in urls}          # warm: built once
        # warm 304: the tag is computed before the handler; nothing is built
        t304 = []
        for _ in range(5):
            for u in urls + ["/api/runs", "/api/view/runs/table"]:
                tag = tags.get(u) or _get(app, u)[1]
                tags[u] = tag
                st, _tag, ms = _get(app, u, tag)
                assert st == 304
                t304.append(ms)
        # warm 200 of the 6-panel tab: from the memo, and rebuilt from the
        # current snapshots (memo cleared, no collect)
        memo, built = [], []
        for _ in range(3):
            memo.append(sum(_get(app, u)[2] for u in urls))
            app.memo.clear()
            built.append(sum(_get(app, u)[2] for u in urls))
    m304 = statistics.median(t304)
    print(f"\nwarm 304 median {m304:.1f} ms (max {max(t304):.1f}); 6-panel Health tab: "
          f"memo {statistics.median(memo):.0f} ms, rebuilt {statistics.median(built):.0f} ms")
    assert m304 < 10.0
    assert statistics.median(memo) < 300.0
    assert statistics.median(built) < 300.0


def synthetic_view(n_cycles: int = 1000, rows_per_cycle: int = 250):
    """A RunView stand-in with a 1,000-cycle table set: 4 phases, 6
    families, 20 moves per phase, filler game_diag keys per family, so the
    dims table has n_cycles x rows_per_cycle rows."""
    rng = np.random.default_rng(0)
    phases = ["p0", "p1", "p2", "p3"]
    fams = [f"f{i}" for i in range(6)]
    cyc = list(range(n_cycles))
    step = [1000 * (c + 1) for c in cyc]
    cycles = {"cycle": cyc, "step": step, "step_round": step, "step_epoch": step,
              "ts_round": [1.0e9 + 60.0 * c for c in cyc], "ts_epoch": [None] * n_cycles,
              "round": cyc}
    for k in ("games", "minutes", "metrics.probe_kl_end", "ratio.p95", "sign_agreement",
              "kl_stop.kl_target", "resolved", "grad_norm.p99", "held_out.win.bss",
              "held_out.margin.ev"):
        cycles[k] = list(rng.uniform(0.1, 2.0, n_cycles))
    rows = []
    for c, s in zip(cyc, step):
        r = []
        for ph in phases:
            r.append((c, s, "epoch", "entropy_norm", dims_str([("phase", ph)]), rng.random()))
            for part in ("encode_ms", "apply_ms", "cells_ms"):
                r.append((c, s, "round", f"per_phase.{part}", dims_str([("phase", ph)]),
                          rng.random()))
            for a in range(20):
                r.append((c, s, "round", "action_mix", dims_str([("move", f"{ph}/a{a}")]),
                          rng.random()))
        for f in fams:
            r.append((c, s, "round", "per_family.resolved", dims_str([("family", f)]),
                      rng.random()))
            r.append((c, s, "round", "per_family.games", dims_str([("family", f)]), 100.0))
        i = 0
        while len(r) < rows_per_cycle:
            r.append((c, s, "round", f"game_diag.x{i % 24}",
                      dims_str([("family", fams[i % 6]), ("n", str(i // 144))]), rng.random()))
            i += 1
        rows += r
    cols = ("cycle", "step", "source", "key", "dims", "value")
    dims = {col: [row[i] for row in rows] for i, col in enumerate(cols)}
    keys = sorted({row[3] for row in rows})
    wide = [k for k in cycles if k not in ("cycle", "step", "step_round", "step_epoch",
                                           "ts_round", "ts_epoch", "round")]
    cat = {"key": wide + keys, "source": ["round"] * (len(wide) + len(keys)),
           "dims": [[] for _ in wide] + [["family"] if k.startswith(("per_family", "game_diag"))
                                         else ["phase"] for k in keys],
           "group": [""] * (len(wide) + len(keys)), "scale": [""] * (len(wide) + len(keys)),
           "help": [""] * (len(wide) + len(keys))}
    tables = {"version": TABLES_VERSION, "cycles": cycles, "dims": dims,
              "probe_kl": {}, "events": {}, "gpu": {}, "keys": cat}
    conf = {f"selfplay.specs.{i}.family": f for i, f in enumerate(fams)}
    conf.update({f"selfplay.specs.{i}.params.num_players": 3 + i % 3 for i in range(6)})
    meta = SimpleNamespace(run_id="synth", config=conf, fork_step=None, game=None,
                           parent_run=None)
    return SimpleNamespace(meta=meta, tables=tables, episodes=[], strength=None, decl=None,
                           live={}, version=1, series=None)


def test_perf_synthetic_1000_cycles():
    views.load_all()
    v = synthetic_view()
    assert len(v.tables["dims"]["key"]) == 250_000
    t0 = time.perf_counter()
    idx = series.index_of(v)                         # once per run version (the refresher)
    build_ms = (time.perf_counter() - t0) * 1000
    assert v.series is idx
    ctx = panels.PanelCtx(SimpleNamespace(settings={}), ["synth"], {"synth": v}, {"x": "step"},
                          base.run_styles(["synth"], ["synth"]))
    times = {}
    for cell in ("policy", "data", "learner", "more"):
        ts = []
        for _ in range(2):
            v.series = idx.__class__(v.tables)       # a fresh memo: each figure starts cold
            series.index_of(v)
            t0 = time.perf_counter()
            fig = panels.build("health", cell, ctx)
            ts.append((time.perf_counter() - t0) * 1000)
            assert fig["data"] and not fig["meta"].get("empty"), cell
        times[cell] = min(ts)
    print(f"\nsynthetic 1,000 cycles / 250k dims rows: index {build_ms:.0f} ms; Health "
          + ", ".join(f"{c} {t:.0f} ms" for c, t in times.items()))
    assert build_ms < 5000.0
    assert max(times.values()) < 500.0
