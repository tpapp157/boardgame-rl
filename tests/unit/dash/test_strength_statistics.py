"""The dashboard side of the strength statistics -- the studies
bootstrap clusters deals by default, the context-gap series, the drawdown
flag and recent trend on the Runs card / table, boundary-safe learner-among-
bots CIs and Compare differences that never use SE = 0."""

from pathlib import Path

import numpy as np
import pytest

from bgrl.dash import strength as S
from bgrl.dash import studies
from bgrl.dash.views import compare as C
from bgrl.dash.views import runs as R
from bgrl.eval import stats
from bgrl.eval.ledger import PoolSpec, read_pool

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
MINI = FIX / "ledgers" / "hx_tk_mini"


# ---- studies: cluster bootstrap by default -----------------------------
def test_studies_cluster_bootstrap_default():
    o = studies.options_of({})
    assert o["cluster_by"] == ["study", "cell", "game_in_cell"]
    assert studies.options_of({"cluster_by": []})["cluster_by"] == []   # opt out: games
    assert "deals" in studies.ci_method(o) and "games" in studies.ci_method({"n_boot": 9})
    rows, _ = read_pool(PoolSpec(roots=(str(MINI),), include=("hx_ts16_t*",),
                                 exclude=("hx_ts16_tall",)))
    deal = studies.analyse(rows, {"line": "x"}, options={"n_boot": 40})
    games = studies.analyse(rows, {"line": "x"}, options={"n_boot": 40, "cluster_by": []})
    assert deal["options"]["cluster_by"] == ["study", "cell", "game_in_cell"]
    assert "deals" in deal["ci_method"] and "resamples of games" in games["ci_method"]
    n = str(deal["ns"][0])
    ed = {e["id"]: e for e in deal["by_n"][n]["ratings"]["entrants"]}
    eg = {e["id"]: e for e in games["by_n"][n]["ratings"]["entrants"]}
    assert ed.keys() == eg.keys()
    for k in ed:                                   # same point estimates, CIs exist
        assert ed[k]["elo"] == pytest.approx(eg[k]["elo"])
    # a row without game_in_cell is its own deal: the clustered CI never
    # collapses to one cluster per cell
    bare = [{k: v for k, v in r.items() if k != "game_in_cell"} for r in rows]
    nb = studies.analyse(bare, {"line": "x"}, options={"n_boot": 40})
    widths = [e["hi"] - e["lo"] for e in nb["by_n"][n]["ratings"]["entrants"]
              if e.get("lo") is not None and e.get("hi") is not None]
    assert widths and max(widths) > 0


def test_studies_fit_key_includes_bootstrap_mode(tmp_path):
    root = tmp_path / "r"
    root.mkdir()
    pools = {"p": {"roots": [str(root)]}}
    t1 = next(iter(studies.pool_targets(tmp_path, pools)))
    t2 = next(iter(studies.pool_targets(tmp_path, {"p": {"roots": [str(root)],
                                                         "cluster_by": []}})))
    assert studies.fit_key(t1) != studies.fit_key(t2)   # a fit in the other mode reads as stale


# ---- context gap --------------------------------------------------------
def _pts(steps, scores, half, **kw):
    return [{"step": s, "cycle": i, "score": v, "lo": v - half, "hi": v + half, **kw}
            for i, (s, v) in enumerate(zip(steps, scores))]


def test_context_gap_series():
    steps = [2000, 4000, 6000, 8000]
    anchors = {
        "a": {"anchor": "bot:x", "n": 3, "design": "bot_vs_learners",
              "points": _pts(steps, [1.0, 1.2, 1.4, 1.5], 0.1, anchor="bot:x", n=3,
                             design="bot_vs_learners")},
        "b": {"anchor": "bot:y", "n": 3, "design": "bot_vs_learners",
              "points": _pts(steps, [0.2] * 4, 0.1, anchor="bot:y", n=3, design="bot_vs_learners")},
        "c": {"anchor": "bots", "n": 3, "design": "learner_vs_bots",
              "points": _pts([0] + steps[:3], [0.9, 0.8, 0.6, 0.4], 0.05, anchor="bots", n=3,
                             design="learner_vs_bots")},
    }
    g = S.context_gap(anchors, "bot:x")
    assert list(g) == ["3"]
    pts = g["3"]["points"]
    # matched by step: 2000, 4000, 6000 have both
    assert [p["step"] for p in pts] == [2000, 4000, 6000]
    assert [round(p["gap"], 6) for p in pts] == [0.2, 0.6, 1.0]     # growing gap
    for p in pts:
        assert p["lo"] < p["gap"] < p["hi"] and p["insufficient"] is None
    assert S.context_gap(anchors, "bot:y")["3"]["points"][0]["gap"] == pytest.approx(-0.6)
    # a learner-among-bots share pooled over N has no per-N partner
    mix = dict(anchors)
    mix["c"] = {**anchors["c"], "n": "mix",
                "points": [{**p, "n": "mix"} for p in anchors["c"]["points"]]}
    assert S.context_gap(mix, "bot:x") == {}


# ---- runs card / table: drawdown + recent trend ----------------------------
def _series(ys, se=0.01, *, design="learner_vs_bots", anchor="bots", n=3):
    pts = [{"cycle": i, "step": 2000 * i, "score": y, "lo": max(0.0, y - 1.96 * se),
            "hi": y + 1.96 * se, "n": n, "anchor": anchor, "design": design,
            "n_games": 1000} for i, y in enumerate(ys)]
    return {"anchor": anchor, "n": n, "design": design, "points": pts,
            **S._series_stats(pts)}


def test_runs_drawdown_flag_and_recent_trend():
    rise_fall = [0.0, 0.0, 0.017, 0.074, 0.075, 0.096, 0.086, 0.031, 0.01, 0.007]
    sid = "anchor_score:bots:3p:learner_vs_bots"
    a = _series(rise_fall)
    assert a["drawdown"]["flagged"] and "trend_all" in a and "from_x" in a["trend"]
    block = R.strength_block({"outcome": "ffa", "anchors": {sid: a}})
    dd = block["drawdown"]
    assert dd and dd["word"] == "down from peak" and dd["cls"] == "warn"
    # the peak window 8k-12k has median 0.086, held by the 12k checkpoint
    assert dd["text"].startswith("down from peak at 12k: 0.09") and dd["text"].endswith("0.01")
    assert dd["peak_step"] == 12000
    head = R.headline_cell(block)
    assert head["drawdown"] == dd
    # a flat series: no flag, and the card's arrow is the recent trend
    flat = _series([0.5 + 0.01 * ((-1) ** i) for i in range(12)])
    b = R.strength_block({"outcome": "ffa", "anchors": {sid: flat}})
    assert b["drawdown"] is None and R.headline_cell(b)["drawdown"] is None
    # rise then fall over a long run: whole-run up, recent down -> the card says down
    ys = list(np.linspace(0.1, 1.0, 40)) + list(np.linspace(1.0, 0.7, 20))
    long = _series(ys, se=0.005)
    assert long["trend_all"]["verdict"] == "up" and long["trend"]["verdict"] == "down"
    c = R.strength_block({"outcome": "ffa", "anchors": {sid: long}})["rows"][0]["cells"][
        "learner_vs_bots"]
    assert c["trend"] == "down" and c["trend_all"] == "up" and c["arrow"].endswith("down")


def test_learner_vs_bots_ci_boundary_safe():
    lo, hi = S._lvb_ci({"result_mean": 0.0, "result_ci": [0.0, 0.0], "games": 1114}, 3.0)
    assert lo == 0.0 and 0.0 < hi <= 3.0
    assert hi == pytest.approx(stats.wilson(0.0, 1114)[1] * 3)
    lo, hi = S._lvb_ci({"result_mean": 0.002, "result_ci": [-0.001, 0.005], "games": 1000}, 3.0)
    assert lo == 0.0 and hi == pytest.approx(0.015)              # clamped, not negative
    assert S._lvb_ci({"result_mean": 0.3}, 3.0) == (None, None)


def test_compare_anchor_difference_never_uses_zero_se():
    def run(score, lo, hi):
        return {"anchors": {"s": {"anchor": "bot:x", "n": 3, "design": "bot_vs_learners",
                                  "points": [{"step": 10000, "score": score, "lo": lo, "hi": hi,
                                              "anchor": "bot:x", "n": 3,
                                              "design": "bot_vs_learners"}]}}}
    out = C.anchor_block(run(0.188, 0.0, 0.376), run(0.0, 0.0, 0.0), [3])
    d = out[0]["diff"]
    assert d["lo"] is None and not d["sig"] and "insufficient: one arm at the boundary" in d["text"]
    ok = C.anchor_block(run(0.5, 0.4, 0.6), run(0.2, 0.15, 0.3), [3])[0]["diff"]
    assert ok["lo"] == pytest.approx(0.3 - np.hypot(0.1, 0.1))
    assert ok["sig"] and "[" in ok["text"]
