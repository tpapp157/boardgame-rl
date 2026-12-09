"""Compare: the verdict by comparability class (H2H / ANCHOR /
NONE), matched-budget alignment, the rows-per-step note, lineage, seed
groups as units, and the page payload on the fixture runs."""

import dataclasses
import shlex
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bgrl.dash import facets as F
from bgrl.dash import panels, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import compare as C
from bgrl.eval.cli import _parser
from bgrl.play.httpcore import HttpError

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
NOW = 1795400000.0


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    views.load_all()
    return DashApp(RUNS, resolve_scope("hexrailway"),
                   store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                   clock=lambda: NOW)


def _page(app, runs, **params):
    vs = app.refresh_many(runs)
    ctx = panels.PanelCtx(app, runs, vs, params, base.run_styles(runs, runs))
    return views.PAYLOADS[("compare", "page")](ctx)


def _ent(run, step, elo, half=20.0, comp=0):
    return {"id": f"{run}/{step}", "run": run, "step": step, "elo": elo, "lo": elo - half,
            "hi": elo + half, "component": comp}


def _pts(scores, steps):
    return [{"step": s, "score": v, "lo": v - 0.1, "hi": v + 0.1} for s, v in zip(steps, scores)]


def _series(anchor, n, design, pts):
    """An anchor series as dash.strength emits it: structured fields."""
    return {"anchor": anchor, "n": n, "design": design, "points": pts}


def test_compare_keeps_learner_vs_bots():
    """The 4-part learner_vs_bots id and an anchor id with a colon
    both reach the Compare verdict (fields, not id parsing)."""
    lvb = "anchor_score:bots:3p:learner_vs_bots"
    bvl = "anchor_score:bot:greedy1:3p:bot_vs_learners"
    mk = lambda off: {"anchors": {                                  # noqa: E731
        lvb: _series("bots", 3, "learner_vs_bots", _pts([0.2 + off, 0.3 + off], [1000, 2000])),
        bvl: _series("bot:greedy1", 3, "bot_vs_learners", _pts([0.9, 1.0 - off], [1000, 2000]))}}
    rows = C.anchor_block(mk(0.0), mk(0.1), [3])
    got = {r["sid"]: r for r in rows}
    assert set(got) == {lvb, bvl}
    assert got[lvb]["design"] == "learner among bots" and got[lvb]["anchor"] == "bots"
    assert got[bvl]["anchor"] == "bot:greedy1" and got[bvl]["n"] == "3p"
    # the real strength() output carries the fields too
    from bgrl.dash.strength import series_info
    assert series_info(lvb, mk(0)["anchors"][lvb]) == ("bots", "3", "learner_vs_bots")
    assert series_info(lvb, {"points": []}) is None             # nothing to parse from


# ---------------------------------------------------------------------------
def test_verdict_by_class():
    """H2H reads studies that rated both runs (or gives the command that
    makes one); ANCHOR reads shared anchor scores at the matched step; NONE
    says strength is not comparable."""
    # H2H with a study
    fit = {"ns": [3], "by_n": {"3": {"ratings": {"entrants": [
        _ent("a", 1000, 100.0), _ent("a", 2000, 180.0), _ent("a", 3000, 150.0),
        _ent("a", 4000, 160.0), _ent("b", 1000, 50.0), _ent("b", 2000, 90.0),
        {"id": "bot:x", "run": None, "step": None, "elo": 0.0, "lo": 0.0, "hi": 0.0,
         "component": 0}]}}}}
    ev = [{"id": "p:pool", "label": "pool", "state": "fresh", "fit": fit, "runs": ["a", "b"]}]
    comp = {"cls": F.H2H, "reason": "same module", "shared_ns": [3]}
    v = C.verdict(("a", "b"), comp, ev, {})
    (s,) = v["studies"]
    (blk,) = s["by_n"]
    assert blk["n"] == 3 and blk["best"]["a"] == "a/2000" and blk["best"]["b"] == "b/2000"
    assert blk["best"]["d"] == pytest.approx(90.0)
    se = 40 / 3.92
    assert blk["best"]["hi"] - blk["best"]["d"] == pytest.approx(1.96 * np.sqrt(2) * se)
    assert blk["best"]["sig"]                                     # 90 >> CI half 28
    assert blk["latest"]["a"] == ["a/2000", "a/3000", "a/4000"]
    assert blk["latest"]["d"] == pytest.approx(160.0 - 70.0)      # medians of the last 3
    assert "empty" not in v
    # H2H without one: the exact command, valid for bgrl-eval
    v = C.verdict(("a", "b"), comp, [], {})
    assert v["studies"] == [] and "no study has rated" in v["empty"]["why"]
    (cmd,) = v["commands"]
    got = []
    for line in cmd["lines"]:
        args = _parser().parse_args(shlex.split(line)[1:])
        assert args.cmd == "match"
        got.append(args.entrants)
    assert got == [["a/latest", "a/latest", "b/latest"], ["a/latest", "b/latest", "b/latest"]]
    assert v["cell"]["cls"] == "H2H" and v["cell"]["head"] is None
    # ANCHOR: the shared series at the matched step (the shorter run's last)
    strengths = {
        "a": {"anchors": {"anchor_score:bot:x:3p:bot_vs_learners":
                          _series("bot:x", 3, "bot_vs_learners",
                                  _pts([0.5, 0.7, 0.9, 1.1], [1000, 2000, 3000, 4000])),
                          "anchor_score:bot:y:4p:bot_vs_learners":
                          _series("bot:y", 4, "bot_vs_learners", _pts([0.5], [1000]))}},
        "b": {"anchors": {"anchor_score:bot:x:3p:bot_vs_learners":
                          _series("bot:x", 3, "bot_vs_learners",
                                  _pts([0.4, 0.6], [1500, 2500]))}}}
    comp = {"cls": F.ANCHOR, "reason": "another module", "shared_ns": [3]}
    v = C.verdict(("a", "b"), comp, ev, strengths)
    assert "studies" not in v                                     # ANCHOR never reads Elo
    (a,) = v["anchor"]
    assert a["anchor"] == "bot:x" and a["n"] == "3p" and a["matched"]
    assert a["at_step"] == 2500 and a["a"]["step"] == 2000 and a["b"]["step"] == 2500
    assert a["diff"]["d"] == pytest.approx(0.7 - 0.6)
    v = C.verdict(("a", "b"), comp, [], {"a": strengths["a"], "b": {"anchors": {}}})
    assert v["anchor"] == [] and "share no anchor score" in v["empty"]["why"]
    # NONE
    v = C.verdict(("a", "b"), {"cls": F.NONE, "reason": "game rules differ: game.x",
                               "shared_ns": []}, ev, strengths)
    assert v["text"] == "strength not comparable across rulesets"
    assert "anchor" not in v and "studies" not in v


def test_verdict_fixture_anchor_pair(app):
    """hx_v1_3p (module GAME) vs hx_ts_mixaug (GAME_V3, a fork at 130k):
    ANCHOR at 3 players; their step ranges do not meet, so the rows say so."""
    p = _page(app, ["hx_v1_3p", "hx_ts_mixaug"])
    (v,) = p["verdict"]
    assert v["cls"] == "ANCHOR" and v["shared_ns"] == [3]
    assert {a["anchor"] for a in v["anchor"]} == {"bot:clock", "bot:investor", "bot:random"}
    assert all(a["n"] == "3p" and not a["matched"] for a in v["anchor"])
    d = p["differs"]
    labels = [f["label"] for f in d["facets"]]
    assert labels[0] == "module" and "table sizes" in labels
    assert [lin["text"] for lin in d["lineage"]] == ["fresh start", "fork of hx_ts_3p/130000"]
    code = {c["part"]: c for c in d["code"]}
    assert not code["bgrl"]["differs"] and code["game"]["differs"]
    assert d["single_seed"]
    assert [m["cell"] for m in p["multiples"]] == list(C.MULTIPLES)
    with pytest.raises(HttpError):
        _page(app, ["hx_v1_3p"])
    with pytest.raises(HttpError):
        _page(app, ["hx_v1_3p", "hx_ts_mixaug"], b="parsecs")


def _view(steps, *, resolved=None, rows=None, games=None, minutes=None, parent=None):
    cyc = {"cycle": list(range(len(steps))), "step": list(steps)}
    if resolved is not None:
        cyc["resolved_frac"] = list(resolved)
    if rows is not None:
        cyc["counters.rows"] = list(rows)
    if games is not None:
        cyc["games"] = list(games)
    if minutes is not None:
        cyc["minutes"] = list(minutes)
    meta = SimpleNamespace(config={}, parent=parent, parent_run=None, fork_step=None,
                           module="m:G", doc="")
    return SimpleNamespace(tables={"cycles": cyc, "keys": {}}, meta=meta, episodes=[],
                           strength={})


def test_matched_steps_alignment():
    """The matched budget is the shorter run's last; each run's value is the
    median of its last 5 cycles at or before it; deltas against the first."""
    a = _view([1000 * i for i in range(1, 11)], resolved=[0.1 * i for i in range(1, 11)],
              games=[100] * 10, minutes=[30] * 10)
    b = _view([1000 * i for i in range(1, 7)], resolved=[0.5] * 6,
              games=[50] * 6, minutes=[60] * 6)
    ul = [{"id": "a", "label": "a", "runs": ["a"]}, {"id": "b", "label": "b", "runs": ["b"]}]
    m = C.matched_table({"a": a, "b": b}, ul, "step")
    assert m["at"] == 6000 and m["at_text"] == "step 6 000"
    row = next(r for r in m["rows"] if r["metric"] == "resolved %")
    ca, cb = row["cells"]
    assert ca["at_v"] == pytest.approx(0.4)                     # median of 0.2 .. 0.6
    assert ca["latest_v"] == pytest.approx(1.0) and cb["at_v"] == pytest.approx(0.5)
    assert cb["delta"] == "+10.0%" and ca["delta"] == ""
    # games: b ends at 6 x 50 = 300 games; a reaches 300 at its 3rd cycle
    m = C.matched_table({"a": a, "b": b}, ul, "games")
    assert m["at"] == 300 and m["at_text"] == "300 games"
    row = next(r for r in m["rows"] if r["metric"] == "resolved %")
    assert row["cells"][0]["at_v"] == pytest.approx(0.2)        # cycles at 100, 200, 300
    # hours
    m = C.matched_table({"a": a, "b": b}, ul, "hours")
    assert m["at"] == pytest.approx(5.0)                        # a: 10 x 0.5 h; b: 6 x 1 h
    # a run with nothing at or before the budget (a fork) reads '–' and is named
    late = _view([50000, 51000], resolved=[0.9, 0.9])
    m = C.matched_table({"a": a, "late": late},
                        [ul[0], {"id": "late", "label": "late", "runs": ["late"]}], "step")
    assert m["at"] == 10000
    row = next(r for r in m["rows"] if r["metric"] == "resolved %")
    assert row["cells"][1]["at"] == "–" and row["cells"][1]["latest_v"] == 0.9
    assert m["collapsed"] == {"late": "no cycle at or before the matched budget; latest "
                                      "values only"}
    # ... and a fork names the parent's prefix, once (one line, no dash columns)
    late.meta.parent_run, late.meta.fork_step = "a", 10000
    m = C.matched_table({"a": a, "late": late},
                        [ul[0], {"id": "late", "label": "late", "runs": ["late"]}], "step")
    assert m["collapsed"]["late"].startswith("fork: steps before 10")
    assert "are a's" in m["collapsed"]["late"]
    assert not any("late" in n for n in m["notes"])
    # value_at / budget_map directly
    bm = C.budget_map(a, "games")
    assert bm[0] == 100 and bm[9] == 1000
    assert C.value_at([(0, 0, 1.0), (5, 0, 9.0)], bm, 50) == (None, None)


def test_rows_per_step_note():
    a = _view([1000, 2000, 3000], resolved=[1, 1, 1], rows=[0, 100000, 100000])
    b = _view([1000, 2000, 3000], resolved=[1, 1, 1], rows=[0, 50000, 50000])
    c = _view([1000, 2000, 3000], resolved=[1, 1, 1], rows=[0, 104000, 104000])
    assert C.rows_per_step(a) == pytest.approx(100.0)
    ul = [{"id": r, "label": r, "runs": [r]} for r in ("a", "b", "c")]
    m = C.matched_table({"a": a, "b": b}, ul[:2])
    assert any("rows per learner step differ (a 100, b 50)" in n for n in m["notes"])
    m = C.matched_table({"a": a, "c": c}, [ul[0], ul[2]])        # within 10%: no note
    assert not any("rows per learner step" in n for n in m["notes"])


def test_lineage_and_seed_group_units(app):
    metas = app.metas()
    m = metas["hx_v1_3p"]
    seed_key = next(k for k in m.config if F._SEED.search(k)) if any(
        F._SEED.search(k) for k in m.config) else "seed"
    twin = dataclasses.replace(m, run_id="hx_v1_3p_s2",
                               config={**m.config, seed_key: 12345})
    kid = dataclasses.replace(metas["hx_ts_mixaug"], run_id="kid", parent="hx_v1_3p/8000",
                              fork_step=8000)
    group = {"hx_v1_3p": m, "hx_v1_3p_s2": twin, "kid": kid}
    us = C.units(group, "hexrailway")
    assert us[0]["group"] and us[0]["runs"] == ["hx_v1_3p", "hx_v1_3p_s2"] and us[0]["seeds"] == 2
    assert us[1] == {"id": "kid", "label": "kid", "runs": ["kid"], "seeds": 1, "group": False}
    lin = {x["run"]: x for x in C.lineage(group)}
    assert lin["kid"]["ancestor_in_comparison"] == "hx_v1_3p"
    assert "shares history with hx_v1_3p up to step" in lin["kid"]["text"]
    assert F.single_seed_note(group, "hexrailway") is None      # a replicate exists
