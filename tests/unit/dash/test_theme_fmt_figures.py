"""Theme tokens and palette floors, number formats, and the figure
builders (scale rule, highlight limit, fork prefix, no-smooth flags, lane,
multiples, LTTB) with JSON goldens under tests/fixtures/dash/figures/.
Regenerate the goldens deliberately: BGRL_UPDATE_GOLDEN=1 pytest <this file>."""

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pytest

from bgrl.dash import fmt, theme
from bgrl.dash.figures import base, lane, multiples, series
from bgrl.dash.figures.downsample import lttb

GOLD = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "figures"


def _golden(name: str, fig: dict) -> None:
    got = json.loads(json.dumps(fig, sort_keys=True))
    p = GOLD / f"{name}.json"
    if os.environ.get("BGRL_UPDATE_GOLDEN") == "1":
        GOLD.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(got, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    assert p.is_file(), f"missing golden {p}: run with BGRL_UPDATE_GOLDEN=1"
    assert got == json.loads(p.read_text(encoding="utf-8")), f"{name} differs from its golden"


# ---- theme ------------------------------------------------------------------------
def test_theme_css_and_template():
    t = theme.tokens("light")
    css = theme.css("light")
    for k, v in t.items():
        name = k.replace("_", "-")
        if isinstance(v, list):
            assert f"--{name}-1: {v[0]};" in css
        else:
            assert f"--{name}:" in css
    tpl = theme.plotly_template("light")
    json.dumps(tpl)                                         # JSON-serialisable
    assert tpl["layout"]["colorway"] == t["runs"]
    assert tpl["layout"]["xaxis"]["zeroline"] is False
    # every token a figure builder reads exists (grep the builder sources)
    src = "".join((Path(base.__file__).parent / f).read_text()
                  for f in ("base.py", "series.py", "lane.py", "multiples.py"))
    used = set(re.findall(r'(?<![A-Za-z_])t\["([a-z_0-9]+)"\]', src))
    assert used and used <= set(t), used - set(t)
    # there is no dark token set: asking for it is an error, and check_tokens
    # names every light key that a set lacks
    assert theme.MODES == ("light",)
    with pytest.raises(ValueError, match="no token set"):
        theme.tokens("dark")
    assert theme.check_tokens({}) == sorted(t)


def test_run_palette_floors():
    t = theme.tokens("light")
    rep = theme.palette_report(t["runs"], t["surface"])
    assert rep["normal_min"] >= 15.0, rep          # every pair (lines cross)
    assert rep["cvd_min"] >= 8.0, rep              # simulated deutan / protan
    # run colours never reuse a status / alarm hue
    for c in t["runs"]:
        for s in ("ok", "warn", "serious", "bad"):
            assert theme.delta_e(c, t[s]) >= 15.0, (c, s)
    assert theme.delta_e("#ffffff", "#ffffff") == 0
    assert theme.contrast("#000000", "#ffffff") == pytest.approx(21.0)


# ---- fmt --------------------------------------------------------------------------
def test_fmt_cases():
    T = fmt.THIN
    assert fmt.elo(123.4) == "+123" and fmt.elo(-45.6) == "-46" and fmt.elo(0.2) == "0"
    assert fmt.elo(800, "lower") == ">+800" and fmt.elo(None) == fmt.MISSING
    assert fmt.prob(0.4523) == "45.2%" and fmt.prob(float("nan")) == fmt.MISSING
    assert fmt.ms(8.44) == "8.4 ms" and fmt.ms(1234.4) == f"1{T}234 ms"
    assert fmt.mb(1234.6) == f"1{T}235 MB"
    assert fmt.count(98765) == f"98{T}765" and fmt.count(1_234_567) == "1.2M"
    assert fmt.step(130000) == "130k" and fmt.step(2000) == f"2{T}000"
    assert fmt.step(1_250_000) == "1.2M" and fmt.step(220_000) == "220k"
    assert fmt.num(0.012345) == "0.0123" and fmt.num(0) == "0" and fmt.num(12345.6) == \
        f"12{T}346"
    assert fmt.dur(45) == "45 s" and fmt.dur(720) == "12 min" and fmt.dur(11100) == \
        "3 h 05 min"
    assert fmt.ci(0.1, 0.25, fmt.prob) == "[10.0%, 25.0%]" and fmt.ci(None, 1) == ""
    assert fmt.by_kind("elo") is fmt.elo and fmt.by_kind("unknown") is fmt.num
    h = fmt.hover(["Elo", "cycle"])
    assert h == ("<b>%{fullData.name}</b><br>Elo: %{customdata[0]}<br>"
                 "cycle: %{customdata[1]}<extra></extra>")
    assert fmt.count(True) == fmt.MISSING


# ---- figures ----------------------------------------------------------------------
RUNS = ["hx_ts_3p", "hx_ts_mixaug", "hx_tk_all", "hx_v1_3p", "hx_v2_3p", "hx_nf_3p"]


def test_run_styles_highlight_and_stable_colours():
    st = base.run_styles(RUNS, highlight=RUNS, slots={"hx_ts_mixaug": 2})
    hl = [r for r in RUNS if st[r].highlighted]
    assert hl == RUNS[:4]                                    # at most 4
    assert st["hx_v2_3p"].colour == theme.LIGHT["context"] and st["hx_v2_3p"].width == 1
    assert st["hx_ts_mixaug"].slot == 2                      # persisted slot wins
    assert len({st[r].colour for r in hl}) == 4
    # colour follows the run, not its rank: dropping a run repaints nobody
    st2 = base.run_styles(RUNS, highlight=["hx_ts_mixaug", "hx_tk_all"],
                          slots={r: st[r].slot for r in hl})
    assert st2["hx_ts_mixaug"].colour == st["hx_ts_mixaug"].colour
    assert st2["hx_tk_all"].colour == st["hx_tk_all"].colour
    # a slot clash falls back to the lowest free slot
    st3 = base.run_styles(RUNS, highlight=["hx_ts_3p", "hx_tk_all"],
                          slots={"hx_ts_3p": 1, "hx_tk_all": 1})
    assert (st3["hx_ts_3p"].slot, st3["hx_tk_all"].slot) == (1, 0)


def test_scale_mismatch_raises():
    fig = base.figure(y_title="Elo", scale="elo_mini:hx_ts_mixaug:refit@c109")
    st = base.run_styles(["a"], ["a"])["a"]
    series.line(fig, style=st, x=[0, 1], y=[0, 1], scale="elo_mini:hx_ts_mixaug:refit@c109")
    with pytest.raises(base.ScaleMismatch, match="refusing"):
        series.line(fig, style=st, x=[0, 1], y=[0, 1], scale="anchor_score:bot:investor:3p")
    series.line(fig, style=st, x=[0, 1], y=[1, 2])           # unscaled helper series: allowed
    assert fig["meta"]["scale"] == {"y": "elo_mini:hx_ts_mixaug:refit@c109"}
    assert fig["meta"]["x"] == "step"                        # the default
    assert fig["layout"]["xaxis"]["title"]["text"] == "training step"
    with pytest.raises(base.ConfigError):
        base.figure(x="parsecs")


def _strength_fig():
    st = base.run_styles(["hx_ts_mixaug", "hx_ts_3p"], ["hx_ts_mixaug"],
                         slots={"hx_ts_mixaug": 0})
    fig = base.figure(title="Strength (refit)", y_title="Elo vs bot:random",
                      scale="elo_mini:refit", uirevision="strength")
    x = [130000, 132000, 134000, 136000, 138000, 140000, 142000]
    y = [210.0, 236.0, 198.0, 251.0, 244.0, float("nan"), 262.0]
    lo = [v - 20 for v in y]
    hi = [v + 22 for v in y]
    cd = [[fmt.elo(v), fmt.ci(a, b, fmt.elo), f"{c}"] for v, a, b, c in
          zip(y, lo, hi, range(65, 72))]
    series.dots_ci(fig, style=st["hx_ts_mixaug"], x=x, y=y, lo=lo, hi=hi,
                   scale="elo_mini:refit", hover_rows=["Elo", "95% CI", "cycle"],
                   customdata=cd)
    series.rolling_band(fig, style=st["hx_ts_mixaug"], x=x, y=y, window=5,
                        scale="elo_mini:refit")
    series.line(fig, style=st["hx_ts_3p"], x=[120000, 125000, 130000], y=[150, 190, 205],
                scale="elo_mini:refit")
    return base.finalize(fig, st)


def test_figure_goldens():
    fig = _strength_fig()
    roles = [tr["meta"]["role"] for tr in fig["data"]]
    assert roles == ["dots", "band", "band", "median", "series"]
    assert all(tr["meta"]["no_smooth"] for tr in fig["data"][:4])
    assert fig["data"][0]["error_y"]["array"][0] == pytest.approx(22)
    assert fig["data"][0]["y"][5] is None                    # NaN -> null, not a lie
    assert fig["layout"]["showlegend"] is False              # runs never in a legend
    assert [e["mark"] for e in fig["meta"]["encoding"]] == ["dot", "line", "band"]
    labels = [a["text"] for a in fig["layout"]["annotations"]]
    assert labels == ["hx_ts_mixaug"]                        # highlighted runs only
    assert fig["layout"]["annotations"][0]["font"]["color"] == theme.LIGHT["text2"]
    _golden("strength_dots_band", fig)

    # threshold band: tint above the threshold up to the data, plus a hairline
    st = base.run_styles(["r"], ["r"])["r"]
    f2 = base.figure(y_title="probe KL", scale="kl", uirevision="kl")
    series.line(f2, style=st, x=[0, 2000, 4000, 6000], y=[0.05, 0.4, 0.9, 0.3], scale="kl")
    series.threshold_band(f2, threshold=0.1, op=">", tier="soft", label="probe_kl_max 0.1")
    series.episode_tints(f2, [{"x0": 2000, "x1": 4000, "tier": "soft"}])
    rect = f2["layout"]["shapes"][0]                         # only where out of bounds
    assert rect["y0"] == 0.1 and rect["y1"] > 0.9 and rect["layer"] == "below"
    assert (rect["xref"], rect["x0"], rect["x1"]) == ("x", 1000.0, 7000.0)
    with pytest.raises(base.ConfigError):
        series.threshold_band(f2, threshold=1, op="!=")
    _golden("threshold_band", base.finalize(f2))

    # event lane + guides
    evs = [{"run": "hx_ts_mixaug", "kind": "fork", "x": 130000,
            "lines": ["from hx_ts_3p/130000"]},
           {"run": "hx_ts_mixaug", "kind": "config_change", "x": 172000,
            "diff": [{"path": "learner.ratio_tol", "old": 0.02, "new": 0.05,
                      "class": "FREE", "compatible": True}]},
           {"run": "hx_ts_mixaug", "kind": "resume", "x": 140000},
           {"run": "hx_ts_3p", "kind": "stage_fail", "x": 100000},
           {"run": "hx_ts_3p", "kind": "config_change", "x": 90000, "lines": ["x"]},
           {"run": "other", "kind": "resume", "x": 1}]
    lf = lane.event_lane(evs, ["hx_ts_mixaug", "hx_ts_3p"], uirevision="lane")
    names = [tr["name"] for tr in lf["data"]]
    assert names == ["resume", "config change", "fork", "stage failed"]
    cc = next(tr for tr in lf["data"] if tr["name"] == "config change")
    assert any("learner.ratio_tol" in t for t in cc["text"])
    sf = next(tr for tr in lf["data"] if tr["name"] == "stage failed")
    assert sf["marker"]["color"] == theme.LIGHT["bad"]
    styles = base.run_styles(["hx_ts_mixaug", "hx_ts_3p"], ["hx_ts_mixaug"])
    g = lane.guides(evs, styles)
    assert [s["x0"] for s in g] == [130000, 172000]           # highlighted run only
    _golden("event_lane", lf)

    # multiples: two scales, two panels, one shared x
    f3 = base.figure(y_title="entropy", scale="entropy_norm")
    series.line(f3, style=st, x=[0, 1, 2], y=[0.9, 0.8, 0.7], scale="entropy_norm")
    m = multiples.combine([_strength_fig(), f3], titles=["Elo", "entropy"],
                          uirevision="mult")
    assert m["meta"]["scale"] == {"y": "elo_mini:refit", "y2": "entropy_norm"}
    assert {tr["yaxis"] for tr in m["data"]} == {"y", "y2"}
    assert m["layout"]["yaxis"]["domain"][0] > m["layout"]["yaxis2"]["domain"][1]
    assert m["layout"]["xaxis2"]["anchor"] == "y2" and m["layout"]["xaxis2"]["matches"] == "x"
    assert m["layout"]["xaxis"]["showticklabels"] is False       # ticks at the bottom only
    assert m["layout"]["hovermode"] == "x unified" and m["layout"]["showlegend"] is False
    _golden("multiples", m)
    with pytest.raises(base.ConfigError):
        multiples.combine([base.figure(x="cycle"), base.figure()])


def test_fork_prefix_in_parent_colour():
    st = base.run_styles(["child", "parent"], ["child", "parent"],
                         slots={"child": 0, "parent": 1})
    fig = base.figure()
    series.line(fig, style=st["child"], x=[0, 1, 2, 3, 4], y=[1, 2, 3, 4, 5], fork_x=2,
                parent_colour=st["parent"].colour)
    pre, own = fig["data"]
    assert pre["meta"]["role"] == "prefix" and pre["opacity"] == 0.4
    assert pre["line"]["color"] == st["parent"].colour and pre["showlegend"] is False
    assert pre["x"] == [0.0, 1.0, 2.0] and own["x"] == [2.0, 3.0, 4.0]


def test_lttb_preserves_extrema():
    rng = np.random.default_rng(0)
    n = 20000
    x = np.arange(n, dtype=float)
    y = np.sin(x / 900.0) + 0.05 * rng.standard_normal(n)
    y[7777], y[15000] = 9.0, -9.0                            # spikes must survive
    y[100] = np.nan
    idx = lttb(x, y, 2000)
    assert len(idx) == 2000 and idx[0] == 0 and idx[-1] == n - 1
    assert np.all(np.diff(idx) > 0) and 100 not in set(idx.tolist())
    assert 7777 in set(idx.tolist()) and 15000 in set(idx.tolist())
    assert np.array_equal(lttb(x[:50], y[:50], 2000), np.arange(50))
    # a long line is downsampled with its customdata kept aligned
    fig = base.figure()
    st = base.run_styles(["r"], ["r"])["r"]
    cd = [[str(i)] for i in range(n)]
    tr = series.line(fig, style=st, x=x, y=y, customdata=cd, gl=True)
    assert len(tr["x"]) == 2000 and tr["type"] == "scattergl"
    assert all(c[0] == str(int(xx)) for c, xx in zip(tr["customdata"], tr["x"]))
    for _ in range(base.GL_MAX):
        series.line(fig, style=st, x=x[:10], y=y[:10], gl=True)
    assert fig["data"][-1]["type"] == "scatter"              # WebGL budget spent
    assert math.isfinite(tr["y"][0])
