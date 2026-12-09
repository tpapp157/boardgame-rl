"""The dashboard reads both kinds of logged vs_prev. A rank score (N > 2,
0.5 = even) gets its own series, scale and labelled panels; it never enters
the 2-seat win-share series. An event without a kind is a 2-seat one."""

from pathlib import Path

import pytest

from bgrl.dash import panels, scales, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.strength import strength
from bgrl.runtime.report import CycleFold

from fixtures.dash.rank_events import RUN, upgraded_runs

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"


def _fold(*vps):
    f = CycleFold()
    f.feed([{"kind": "event", "name": "eval", "study": "mini", "cycle": c, "ratings": {},
             "latest": f"r/{1000 * (c + 1)}", "prev": f"r/{1000 * c}", "vs_prev": vp, "vs": {}}
            for c, vp in enumerate(vps)])
    return f


def _rank(score, **kw):
    return {"kind": "rank_score", "score": score, "score_lo": score - 0.1,
            "score_hi": score + 0.1, "n": 48, "elo": None, "lo": None, "hi": None,
            "bound": None, "n_groups": 16, "note": None, **kw}


def test_kinds_are_kept_apart():
    old = {"score": 0.6, "score_lo": 0.4, "score_hi": 0.8, "n": 32, "elo": 70.0}
    two = {**old, "kind": "head_to_head", "score": 0.7}
    s = strength("r", _fold(
        old,                                                          # no kind
        {**two, "by_n": {"2": two, "3": _rank(0.45)}},
        {**_rank(0.5), "by_n": {"3": _rank(0.55), "4": _rank(
            0.4, score_lo=None, score_hi=None, n_groups=2, note="n too small")}},
        None))
    assert [(p["cycle"], p["score"]) for p in s["vs_prev"]] == [(0, 0.6), (1, 0.7)]
    r = s["vs_prev_rank"]
    assert set(r) == {scales.vs_prev_rank(3), scales.vs_prev_rank(4)}
    three = r[scales.vs_prev_rank(3)]
    assert three["n"] == 3 and [(p["cycle"], p["score"]) for p in three["points"]] == [
        (1, 0.45), (2, 0.55)]
    assert three["points"][0]["step"] == 2000 and three["points"][0]["prev_step"] == 1000
    p4 = r[scales.vs_prev_rank(4)]["points"][0]
    assert p4["lo"] is None and p4["note"] == "n too small"
    # another unit than the fair share (1.0 = even): never one axis
    assert not scales.compatible(scales.vs_prev(3), scales.vs_prev_rank(3))


def _ctx(root, store, runs, **params):
    views.load_all()
    app = DashApp(root, resolve_scope("hexrailway"),
                  store=Store(root, "hexrailway", override=store), clock=lambda: 1795400000.0)
    return panels.PanelCtx(app, runs, {r: app.refresh(r) for r in runs}, params,
                           base.run_styles(runs, runs))


@pytest.mark.parametrize("x", ["step", "cycle"])
def test_rank_panels(tmp_path, x):
    root = upgraded_runs(RUNS, tmp_path / "runs")
    ctx = _ctx(root, tmp_path / "store", [RUN, "hx_v1_3p"], x=x)     # with and without rank scores
    f = panels.build("strength", "vs_prev", ctx)
    rank = [t for t in f["meta"]["titles"] if "rank score" in t]
    assert rank == [f"{n}p · rank score vs previous" for n in (3, 4, 5)]
    assert not [t for t in f["meta"]["titles"] if "2 seats" in t]
    # the fair-share panels from the ledgers are unchanged beside them
    before = panels.build("strength", "vs_prev", _ctx(RUNS, tmp_path / "s2", [RUN, "hx_v1_3p"],
                                                      x=x))
    assert f["meta"]["titles"][:3] == before["meta"]["titles"] and len(rank) == 3
    assert {scales.vs_prev_rank(n) for n in (3, 4, 5)} <= set(f["meta"]["scale"].values())
    assert all(tr["meta"]["no_smooth"] for tr in f["data"])
    s = views.PAYLOADS[("strength", "summary")](ctx)
    assert [r["vs_prev_rank"] for r in s["runs"]] == [["3p", "4p", "5p"], []]
