"""The Strength drill-down (views/strength.py) on the fixture
runs_root, store in a tmp dir. CPU only."""

from pathlib import Path

import pytest

from bgrl.dash.views import strength as S

from bgrl.dash import panels, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.play.httpcore import HttpError

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    views.load_all()
    yield DashApp(RUNS, resolve_scope("hexrailway"),
                  store=Store(RUNS, "hexrailway", override=tmp_path_factory.mktemp("store")),
                  clock=lambda: 1795400000.0)


def _ctx(app, runs, **params):
    vs = {r: app.refresh(r) for r in runs}
    return panels.PanelCtx(app, runs, vs, params, base.run_styles(runs, runs))


def test_strength_refit_vs_asof(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    refit = panels.build("strength", "elo", ctx)
    asof = panels.build("strength", "elo", _ctx(app, ["hx_ts_mixaug"], mode="asof"))
    assert refit["meta"]["mode"] == "refit" and asof["meta"]["mode"] == "asof"
    assert refit["meta"]["scale"]["y"] == "elo_mini:hx_ts_mixaug:refit@c90"
    assert asof["meta"]["scale"]["y"] == "elo_mini:hx_ts_mixaug:asof"
    t = refit["meta"]["titles"][0]
    assert "refit @ c90" in t and "pooled over N (3, 4, 5)" in t
    assert "as estimated at the time" in asof["meta"]["titles"][0]
    # the refit re-rates every checkpoint; as-of has one point per eval
    dots_r = next(tr for tr in refit["data"] if tr["meta"]["role"] == "dots")
    dots_a = next(tr for tr in asof["data"] if tr["meta"]["role"] == "dots")
    assert len(dots_r["x"]) > len(dots_a["x"])
    # an old checkpoint's as-of and refit values differ (the pool moved)
    common = set(dots_r["x"]) & set(dots_a["x"])
    assert common
    diff = [abs(dots_r["y"][dots_r["x"].index(s)] - dots_a["y"][dots_a["x"].index(s)])
            for s in common]
    assert max(diff) > 1.0
    # anchors as labelled horizontal lines on the refit
    labels = [a["text"] for a in refit["layout"]["annotations"]]
    assert any(lab.startswith("bot:clock") for lab in labels)
    assert any(s["type"] == "line" and s["xref"] == "paper" for s in refit["layout"]["shapes"])
    # the band's meaning is in the encoding key, not a legend
    assert any("checkpoint spread" in e["label"] for e in refit["meta"]["encoding"])
    assert not refit["layout"]["showlegend"]
    with pytest.raises(HttpError):
        panels.build("strength", "elo", _ctx(app, ["hx_ts_mixaug"], mode="nope"))


def test_strength_never_smoothed(app):
    ctx = _ctx(app, ["hx_ts_mixaug", "hx_v1_3p"])
    for name, params in (("elo", {}), ("elo", {"mode": "asof"}), ("anchors", {})):
        f = panels.build("strength", name, _ctx(app, ctx.runs, **params))
        assert f["data"], name
        assert all(tr["meta"]["no_smooth"] for tr in f["data"]), name
        assert not any(tr.get("mode") == "lines" and tr["meta"]["role"] == "dots"
                       for tr in f["data"])                     # dots are never joined
    # two runs -> one Elo sub-panel per run (their refits are different scales)
    f = panels.build("strength", "elo", ctx)
    assert set(f["meta"]["scale"].values()) == {"elo_mini:hx_ts_mixaug:refit@c90",
                                                "elo_mini:hx_v1_3p:refit@c10"}


def test_strength_anchor_panels_per_n(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    f = panels.build("strength", "anchors", ctx)
    scales = list(f["meta"]["scale"].values())
    # one panel per (anchor, N, design) that moves; the 4 series at their ceiling
    # are notes, not charts. A cycle scoring exactly 0 counts, so bot:clock 4p
    # and bot:investor 3p (6 of 8 at the ceiling) are drawn
    assert len(scales) == len(set(scales)) == 6
    # varying part first; the design string sits in the card header
    assert "3p · bot:clock" in f["meta"]["titles"]
    assert "bots vs learners" in f["meta"]["anchor_grid"]["header"]
    assert any(a["text"] == "fair share" for a in f["layout"]["annotations"])


def test_strength_summary_and_empty(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    s = views.PAYLOADS[("strength", "summary")](ctx)
    r = s["runs"][0]
    assert r["refit_cycle"] == 90 and r["pooled_over_n"] and r["panels"][:2] == ["elo", "anchors"]
    assert set(s["help"]) == {"refit", "asof", "dots", "context_gap"}
    # this run pools N for the learner among bots: no per-N context gap
    assert "context_gap" not in s["panels"]
    assert panels.build("strength", "context_gap", ctx)["meta"]["empty"]
    # the run's mini ledgers hold {newest: N-1, previous: 1} cells per N
    assert "vs_prev" in r["panels"] and set(r["vs_prev_n"]) == {"3p", "4p", "5p"}
    f = panels.build("strength", "vs_prev", ctx)
    assert not f["meta"].get("empty") and len(f["meta"]["titles"]) == 3
    assert f["meta"]["titles"][0].startswith("3p · newest vs previous checkpoint")
    assert panels.build("strength", "coop", ctx)["meta"]["empty"]


# ---- anchor grid, summary table, saturated series as notes -------------------------------
def test_anchor_grid_shape(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    g = S.anchor_grid(ctx)
    # rows = anchor (bot anchors vs learners first, learner among bots last),
    # cols = N; the pooled series is a "mixed N" row of its own
    assert [r["label"] for r in g["rows"]] == ["bot:clock", "bot:investor",
                                               "learner among bots · mixed N"]
    assert g["cols"] == ["3p", "4p", "5p"]
    f = panels.build("strength", "anchors", ctx)
    grid = f["meta"]["grid"]
    assert (grid["rows"], grid["cols"]) == (3, 3) and grid["shared_y"] == "groups"
    assert sum(grid["slots"]) == 6                                # empty slots stay empty
    assert f["meta"]["anchor_grid"]["cols"] == ["3p", "4p", "5p"]
    # one shared y per design: the bot-anchor panels match one axis
    ys = {k: v for k, v in f["layout"].items() if k.startswith("yaxis") and "domain" in v}
    matched = [v.get("matches") for v in ys.values() if v.get("matches")]
    assert matched and len(set(matched)) == 1


def test_saturated_as_note(app):
    ctx = _ctx(app, ["hx_ts_mixaug"])
    s = views.PAYLOADS[("strength", "summary")](ctx)
    notes = [n["text"] for n in s["saturated"]]
    assert len(notes) == 4 and all("at its ceiling" in t and "in every run" in t for t in notes)
    assert any(t.startswith("bot:random · 3p · bots vs learners") for t in notes)
    # the summary table still lists every series, saturated ones flagged
    rows = s["anchor_table"]
    assert len(rows) == 10 and sum(r["saturated"] for r in rows) == 4
    r0 = next(r for r in rows if not r["saturated"])
    cell = r0["runs"]["hx_ts_mixaug"]
    assert cell["text"] and set(cell) >= {"ci", "trend", "instability", "note"}
    assert all(c["trend"] in ("", "↑ up", "↓ down") for r in rows for c in r["runs"].values())
