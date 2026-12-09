"""What the pages show at a glance: the Health grid's one fact per cell and
the rolling-median Strength headline, the Runs landing (cards by last update,
one Strength column per quantity, plain-language notes, sparkline scale),
auto-refresh on by default, the Run page's event list (placed / unplaced).
Fixture runs_root, store in tmp. CPU only."""

import http.client
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bgrl.dash import panels, quality, views
from bgrl.dash.figures import base
from bgrl.dash.figures.series import rolling
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import health as H
from bgrl.dash.views import runs as R

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "fixtures" / "dash" / "runs"
STATIC = ROOT.parent / "bgrl" / "dash" / "static"
NOW = 1795400000.0
LATE = NOW + 3 * 86400        # three days on
RUN_IDS = ["hx_ts_mixaug", "hx_v1_3p"]


def _app(store_dir, clock=NOW):
    views.load_all()
    return DashApp(RUNS, resolve_scope("hexrailway"),
                   store=Store(RUNS, "hexrailway", override=store_dir), clock=lambda: clock)


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    with _app(tmp_path_factory.mktemp("store")) as a:
        yield a


def _call(app, path):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
    c.request("GET", path, headers={"Host": f"127.0.0.1:{app.port}", "X-BGRL-Secret": app.secret})
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, json.loads(raw) if raw else None


def _ctx(app, runs):
    vs = {r: app.refresh(r) for r in runs}
    return panels.PanelCtx(app, runs, vs, {}, base.run_styles(runs, runs))


def _refit(elos):
    """A refit table as dash.strength builds it: own checkpoints by step with
    the trailing median / IQR of window 5."""
    own = [{"step": 2000 * (i + 1), "elo": e, "lo": e - 20, "hi": e + 20} for i, e in enumerate(elos)]
    med, q1, q3 = rolling([p["elo"] for p in own], 5)
    for p, m, a, b in zip(own, med, q1, q3):
        p["median"], p["q25"], p["q75"] = float(m), float(a), float(b)
    return {"cycle": 40, "checkpoints": own, "trend": {"verdict": "flat"}}


# ---- Health grid -----------------------------------------------------------------
def test_health_strength_headline_median():
    """The Strength headline is the rolling median of the last 5 checkpoints
    with its IQR, never the newest checkpoint's Elo."""
    elos = [300.0, 420.0, 487.0, 554.0, 528.0, 600.0, 510.0, 540.0, 700.0]
    s = {"refit": _refit(elos)}
    hd = H.elo_headline(s)
    last5 = elos[-5:]
    assert hd["median"] == pytest.approx(float(np.median(last5)))
    assert hd["n"] == 5
    assert hd["text"] == (f"median {hd['median']:+.0f} (IQR {hd['q25']:+.0f}–{hd['q75']:+.0f}, "
                          f"last 5)")
    assert re.fullmatch(r"median [+-]\d+ \(IQR [+-]\d+–[+-]\d+, last 5\)", hd["text"])
    # the subtitle leads with it; the newest checkpoint (+700) is never the headline
    v = SimpleNamespace(strength=s, episodes=[])
    line = H._sum_strength(v)
    assert line.startswith(hd["text"]) and "newest" not in line and "+700" not in line
    # the matrix cell's one fact is the same headline when Strength is OK
    assert H.area_fact("strength", v, {"level": "ok", "word": "ok"}, line) == hd["text"]
    # fewer than 5 rated checkpoints: "last n"
    assert H.elo_headline({"refit": _refit([100.0, 200.0, 250.0])})["text"].endswith("last 3)")
    assert H.elo_headline({}) is None
    assert H._sum_strength(SimpleNamespace(strength={}, episodes=[])) == "no mini-eval yet"


def test_health_strength_headline_fixture(app):
    g = views.PAYLOADS[("health", "grid")](_ctx(app, RUN_IDS))
    st = next(c for c in g["cells"] if c["id"] == "strength")
    for ln in st["lines"]:
        assert ln["text"].startswith("median ") and "IQR" in ln["text"]
        assert "newest" not in ln["text"]


def test_health_cell_one_fact(app):
    """Each matrix cell holds ONE fact: not OK -> the worst sub-metric
    against its threshold; OK -> the first current value. The full line is
    the cell's detail (hover) and the area subtitle."""
    g = views.PAYLOADS[("health", "grid")](_ctx(app, RUN_IDS))
    m = g["matrix"]
    for row in m["rows"]:
        for cid, c in row["cells"].items():
            # one fact: never the " · "-joined list of the subtitle
            assert c["reason"] and " · " not in c["reason"], (cid, c["reason"])
            assert len(c["reason"]) <= 60, c["reason"]
    learner = m["rows"][0]["cells"]["learner"]
    # chronic probe KL at ~10x: the worst sub-metric, its value and its limit
    assert learner["level"] == "warn"
    assert re.match(r"probe_kl_max [\d.]+ \(limit [\d.]+\)", learner["reason"]), learner["reason"]
    assert "standing violation" in learner["detail"]                # the rest is in the hover
    assert m["rows"][0]["cells"]["system"]["reason"].endswith("games/min")
    # the Run page strip says the same
    p = views.PAYLOADS[("run", "page")](_ctx(app, RUN_IDS[:1]))
    hs = {c["area"]: c for c in p["health"]}
    assert hs["learner"]["reason"] == learner["reason"]


def test_episode_fact_floor_and_missing():
    e = SimpleNamespace(alarm="entropy_min", state="NEW", current_value=0.04, worst_value=0.03,
                        threshold=0.1, op="<")
    assert H.episode_fact(e) == "entropy_min 0.04 (floor 0.1)"
    e2 = SimpleNamespace(alarm="stage_fail", state="NEW", current_value=None, worst_value=None,
                         threshold=None, op="")
    assert H.episode_fact(e2) == "stage_fail (new)"


# ---- Runs landing -------------------------------------------------------------------
def test_recent_cards_payload(tmp_path):
    for name, clock in (("now", NOW), ("late", LATE)):
        with _app(tmp_path / name, clock=clock) as a:
            st, c = _call(a, "/api/view/runs/cards")
        up = [r["last_update"] for r in c["cards"]]
        assert st == 200 and {r["run"] for r in c["cards"]} == set(RUN_IDS)
        assert up == sorted(up, reverse=True) and len(up) <= R.CARD_RUNS


def test_runs_strength_columns_notes_spark(tmp_path):
    with _app(tmp_path / "store", clock=LATE) as a:
        st, t = _call(a, "/api/view/runs/table")
    assert st == 200
    # one column per quantity; N is a per-cell cue, not a column
    assert [c["id"] for c in t["strength_cols"]] == ["learner_vs_bots"]
    assert {r["headline"]["col"] for r in t["rows"]} == {"learner_vs_bots"}
    assert {r["headline"]["n_label"] for r in t["rows"]} == {"3p", "pooled N"}
    cols = R.strength_columns([
        {"design": "learner_vs_bots"}, {"design": "bot_vs_learners", "anchor": "bot:x"},
        {"design": "learner_vs_bots"}, {"design": None}])
    assert [c["text"] for c in cols] == ["Fair share · 1 learner vs bots",
                                         "Fair share · bot:x vs learners"]
    assert R.strength_columns([])[0]["text"] == "Strength"
    # the sparkline's scale: end value and min / max
    for r in t["rows"]:
        sr = r["headline"]["spark_range"]
        ys = [y for y in r["headline"]["spark"] if y is not None]
        assert sr["min"] == f"{min(ys):.2f}" and sr["max"] == f"{max(ys):.2f}"
        assert sr["end"] == f"{ys[-1]:.2f}"
    assert R.spark_range([1.0]) is None
    # the warning every run has: one plain-language note, technical text behind
    assert not any("one bucket" in c for c in t["caption"])
    assert len(t["notes"]) == 1
    n = t["notes"][0]
    assert n["plain"] == quality.PLAIN["degenerate_split"] and "one bucket" in n["text"]
    assert n["fix"] and all(not r["own_warnings"] for r in t["rows"])


def test_quality_warnings_plain():
    w = {"code": "eval_families", "text": "technical"}
    assert quality.plain_of(w) == quality.PLAIN["eval_families"]
    assert quality.plain_of({"code": "x", "text": "raw"}) == "raw"
    cfg = {"eval.families": ["3p"], "selfplay.specs.0.family": "4p"}
    assert quality.warnings(None, cfg)[0]["plain"] == quality.PLAIN["eval_families"]


# ---- auto-refresh --------------------------------------------------------------------
def test_autorefresh_on_by_default():
    """On unless the link says ar=0 (the user's choice, kept in the hash and
    not in localStorage)."""
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    assert 'return state.ar !== "0"' in js and "autorefresh" not in js
    assert "bgrl-dash:autopoll" not in js


# ---- Run page events --------------------------------------------------------------------
def test_run_segments_placed_or_unplaced(app):
    p = views.PAYLOADS[("run", "page")](_ctx(app, ["hx_ts_mixaug"]))
    seg = p["segments"]
    # a stage_fail with a cycle but no step sits at the cycle's step
    sf = [s for s in seg if s["kind"] == "stage_fail" and s["cycle"] is not None]
    assert sf and all(s["by_cycle"] and not s["unplaced"] and s["step"] for s in sf)
    # with neither: unplaced, never "c- · step -"
    loose = [s for s in seg if s["cycle"] is None]
    assert loose and all(s["unplaced"] for s in loose)
    assert all(not s["unplaced"] for s in seg if s["kind"] in ("fork", "config_change"))
