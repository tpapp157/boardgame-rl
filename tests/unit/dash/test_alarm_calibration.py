"""Calibration of alarms and verdicts: family-wise gating, escalation and
chronic grades, fork ancestry, rollback candidates, GPU spill. CPU only."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bgrl.dash import cycling as C
from bgrl.dash import episodes as E
from bgrl.dash import gating as G
from bgrl.dash.views import health as H
from bgrl.dash.views import pick as P
from bgrl.eval import stats
from bgrl.runtime.report import CycleFold, read_events

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"


# ---- Strength cell family gating -------------------------------------------------------
def _series(anchor, n, design, *, down=False, z=-0.5, slope=0.0, games=64, k=12):
    pts = [{"anchor": anchor, "n": n, "design": design, "score": 1.0, "n_games": games,
            "step": 2000 * i, "cycle": i} for i in range(k)]
    if down:          # a recent trend whose CI just excludes 0 (p ~ 0.02): noise-sized
        trend = {"slope": -1.0, "lo": -1.9, "hi": -0.05, "verdict": "down"}
    else:
        trend = {"slope": slope, "lo": slope - 1.0, "hi": slope + 1.0, "verdict": "flat"}
    return {"anchor": anchor, "n": n, "design": design, "points": pts, "trend": trend,
            "drawdown": {"flagged": False, "z": z, "peak_x": 0}, "ceiling": n / (n - 1)}


def _family(primary_down=False, noisy_down=1):
    a = {"lvb:3": _series("bots", 3, "learner_vs_bots", games=900,
                          down=primary_down),
         "lvb:5": _series("bots", 5, "learner_vs_bots", games=100)}
    i = 0
    for bot in ("bot:clock", "bot:investor"):
        for n in (3, 4, 5, 6):
            a[f"{bot}:{n}"] = _series(bot, n, "bot_vs_learners", down=i < noisy_down)
            i += 1
    return {"refit": {"trend": {"verdict": "flat"}, "checkpoints": []}, "anchors": a}


def test_strength_cell_family_gating():
    s = _family()
    g = G.strength_verdict(s)
    assert g["n"] == 10 and g["k"] == 1 and g["expected"] == 0.25
    assert g["primary"]["sid"] == "lvb:3"                    # learner among bots, most games
    v = SimpleNamespace(strength=s, episodes=[])
    st = H.area_status("strength", v)
    assert st["level"] == "ok"                               # 1 of 10 noisy downs: not amber
    assert g["word"] == "1 of 10 series down (expected by chance: 0.25)"
    assert g["bits"][:2] == ["Elo flat", "bot:clock 3p down"]
    # the primary series down -> amber, named
    s2 = _family(primary_down=True, noisy_down=0)
    st2 = H.area_status("strength", SimpleNamespace(strength=s2, episodes=[]))
    assert st2["level"] == "warn" and "learner among bots 3p" in st2["word"]
    # a family member far beyond noise (BH q < 0.05) -> amber too
    s3 = _family(noisy_down=0)
    s3["anchors"]["bot:clock:4"]["drawdown"] = {"flagged": True, "z": -6.0, "peak_x": 0}
    g3 = G.strength_verdict(s3)
    assert g3["level"] == "warn" and "bot:clock 4p" in g3["word"] and "q <" in g3["word"]
    # no eval -> muted
    assert G.strength_verdict({})["level"] == "muted"


def test_strength_primary_without_lvb():
    s = _family()
    for k in [k for k in s["anchors"] if k.startswith("lvb")]:
        del s["anchors"][k]
    # the strongest bot = lowest latest score / ceiling
    s["anchors"]["bot:investor:4"]["points"][-1]["score"] = 0.2
    assert G.primary_series(s["anchors"]).startswith("bot:investor:")


# ---- Cycling q-values --------------------------------------------------------------------
def test_cycling_bh_qvalues():
    q = stats.bh_qvalues([0.01, 0.04, None, 0.03, 0.005, float("nan")])
    # m = 4: sorted 0.005, 0.01, 0.03, 0.04 -> 0.02, 0.02, 0.04, 0.04
    assert q[2] is None and q[5] is None
    assert np.allclose([q[4], q[0], q[3], q[1]], [0.02, 0.02, 0.04, 0.04])
    assert stats.bh_qvalues([]) == [] and stats.bh_qvalues([0.9])[0] == 0.9
    # one row 'oscillating' by its own CI among 20 noise rows: not a finding after BH
    rows = [{"id": f"s{i}", "p": 0.5, "lag1": 0.0, "lag1_lo": -0.3, "lag1_hi": 0.3,
             "verdict": "noise-like"} for i in range(20)]
    rows.append({"id": "osc", "p": 0.03, "lag1": -0.35, "lag1_lo": -0.6, "lag1_hi": -0.05,
                 "verdict": "oscillating"})
    C.family_verdicts(rows)
    osc = rows[-1]
    assert osc["verdict"] == "noise-like" and osc["verdict_raw"] == "oscillating"
    assert osc["q"] > 0.1 and "family adjustment" in osc["fdr_note"]
    # a strong oscillation survives
    rows[-1].update(p=0.001, verdict="oscillating")
    C.family_verdicts(rows)
    assert rows[-1]["verdict"] == "oscillating" and rows[-1]["q"] < 0.1
    # the permutation null: an alternating series is significant, white noise not
    alt = [(-1) ** i + 0.1 * np.sin(i) for i in range(45)]
    r = stats.lag1_perm_null(alt, 999, seed=1)
    assert r["lag1"] < -0.8 and r["p"] < 0.01 and r["p_neg"] < 0.01
    assert stats.lag1_perm_null([1, 2, 3], 99)["p"] is None
    # payload rows carry the q column
    st = C.cycling_stats({"cycles": {"cycle": list(range(45)), "step": list(range(45)),
                                     "game_diag.x": alt}}, None, n_boot=100)
    row = st["ranking"][0]
    assert row["verdict"] == "oscillating" and row["q"] is not None and row["p_method"] == "perm"
    from bgrl.dash.views.cycling import q_fields
    f = q_fields(row)
    assert f["f_q"] and "Benjamini-Hochberg" in f["q_title"]


@pytest.mark.slow
def test_lag1_null_simulation():
    """n = 45, true lag-1 = 0: the block bootstrap's 95% CI coverage vs the
    permutation null's 5% rejection rate. The permutation null is the
    default exactly when the bootstrap under-covers by > 3 points (measured:
    90.4% coverage / 5.1% rejection at 1,000 reps)."""
    rng = np.random.default_rng(2026)
    reps, n = 1000, 45
    cover = rej = 0
    for i in range(reps):
        y = rng.standard_normal(n)
        lo, hi = C.lag1_ci(y, seed=i)
        cover += lo is not None and lo <= 0.0 <= hi
        rej += stats.lag1_perm_null(y, 499, seed=i)["p"] < 0.05
    coverage, size = cover / reps, rej / reps
    assert 0.01 <= size <= 0.09                              # the null holds its level
    assert (C.P_METHOD == "perm") == (coverage < 0.92)       # the default fits the rule


# ---- escalation persistence ----------------------------------------------------------------
def _seq(vals, name="probe_kl_max", th=0.1):
    return {c: ([{"alarm": name, "value": v, "threshold": th, "op": ">"}] if v is not None else [])
            for c, v in enumerate(vals)}


def test_escalation_persistence():
    base = [0.30, 0.32, 0.31, 0.29, 0.30, 0.31, 0.30, 0.32, 0.31, 0.30]
    (ep,) = E.episodes("r", _seq(base + [0.95]))             # a single spike
    assert not ep.escalated and ep.escalations == 0
    (ep,) = E.episodes("r", _seq(base + [0.95, 0.31, 0.32]))  # and gone again
    assert not ep.escalated
    (ep,) = E.episodes("r", _seq(base + [0.95, 0.31, 0.97]))  # 2 of the last 3
    assert ep.escalated and ep.state == "NEW" and ep.escalations == 1
    # 2 SD would escalate here; the limit of 3 robust SD does not
    vals = [0.30, 0.34, 0.27, 0.31, 0.33, 0.28, 0.30, 0.32, 0.29, 0.31, 0.345, 0.35]
    (ep,) = E.episodes("r", _seq(vals))
    assert not ep.escalated
    # the run total is in the light / payload
    eps = E.episodes("r", _seq(base + [0.95, 0.31, 0.97]))
    assert E.status_light(eps)["escalations"] == 1


# ---- chronic graded by magnitude --------------------------------------------------------
def test_chronic_magnitude_grade():
    (ep,) = E.episodes("r", _seq([0.12] * 12))               # 1.2x: muted chronic
    assert ep.state == "CHRONIC" and ep.grade == ""
    v = SimpleNamespace(episodes=[ep])
    assert H.cell_status(v, ("probe_kl",))["level"] == "muted"
    (ep,) = E.episodes("r", _seq([0.12] * 6 + [0.45] + [0.12] * 5))   # worst 4.5x
    assert ep.state == "CHRONIC" and ep.grade == "standing"
    st = H.cell_status(SimpleNamespace(episodes=[ep]), ("probe_kl",))
    assert st["level"] == "warn" and st["word"].startswith("standing violation, not noise")
    (ep,) = E.episodes("r", _seq([0.35] * 12))               # current 3.5x
    assert ep.grade == "standing"
    assert "(1 standing)" in E.status_light([ep])["text"]


# ---- fork ancestry --------------------------------------------------------------------------
def _parent_fold():
    """The fork's parent: cycles 0..70, step 2000 per cycle, probe_kl_max and
    ratio_p95_max chronic from c3 on."""
    evs = []
    for c in range(71):
        evs.append({"kind": "epoch", "cycle": c, "round": c, "step": 2000 * (c + 1),
                    "ts": float(c)})
        if c >= 3:
            evs.append({"kind": "event", "name": "alarm", "cycle": c, "alarm": "probe_kl_max",
                        "value": 0.8, "threshold": 0.1, "op": ">", "ts": c + 0.5})
            evs.append({"kind": "event", "name": "alarm", "cycle": c, "alarm": "ratio_p95_max",
                        "value": 1.7, "threshold": 1.5, "op": ">", "ts": c + 0.6})
    f = CycleFold()
    f.feed(evs)
    return f


def _mixaug_fold():
    f = CycleFold()
    f.feed(read_events(FIX / "metrics" / "hx_ts_mixaug_trim.jsonl"))
    return f


def test_fork_inherits_episodes():
    child = _mixaug_fold()
    first = min(child.state())
    assert first == 65                                       # the fixture's fork starts at c65
    by, inh, starts = E.with_ancestry(child, _parent_fold(), 130000)
    assert inh == set(range(65)) and min(by) == 0 and starts[first] == "fork"
    eps = {e.alarm: e for e in E.episodes("hx_ts_mixaug", by, inherited=inh,
                                          parent="hx_ts_3p", segments=starts)}
    pk = eps["probe_kl_max"]
    assert pk.onset_cycle != 65 and pk.onset_cycle == 3      # not "since c65"
    assert pk.inherited and pk.onset_note == "inherited from hx_ts_3p"
    # without the parent: the onset is labelled as a segment start
    by0, inh0, st0 = E.with_ancestry(child, None, 130000)
    (pk0,) = [e for e in E.episodes("x", by0, inherited=inh0, segments=st0)
              if e.alarm == "probe_kl_max"]
    assert pk0.onset_cycle == 65 and pk0.segment_start and not pk0.inherited
    assert pk0.onset_note == "at segment start: fork"
    # resume / config change cycles are segment starts too
    assert {"resume", "config change"} <= set(E.segment_starts(child).values())


# ---- rollback candidates -------------------------------------------------------------------
def test_rollback_not_fork_point():
    child = _mixaug_fold()
    by0, inh0, st0 = E.with_ancestry(child, None, 130000)
    eps = E.episodes("hx_ts_mixaug", by0, inherited=inh0, segments=st0)
    index = {2000 * (c + 1): {"cycle": c, "present": True} for c in range(60, 110)}
    rows = []                                    # no fitted scale rows needed
    # onset at the fork's first cycle (c65): suppressed, so 130k is not offered
    rb = P.rollback(rows, index, eps)
    assert all(r["step"] != 130000 for r in rb)
    assert any("c65" in t and "segment start" in t for t in
               filter(None, map(P.onset_suppressed, eps)))
    # a flagged drawdown ranks first, at its peak checkpoint
    anchors = {"lvb:mix": {**_series("bots", 3, "learner_vs_bots"),
                           "drawdown": {"flagged": True, "z": -3.4, "peak_x": 208000,
                                        "peak": 1.98, "now": 1.2}}}
    rb = P.rollback(rows, index, eps, anchors)
    assert rb[0]["step"] == 208000 and rb[0]["kind"] == "drawdown"
    assert "drawdown" in rb[0]["reasons"][0] and all(r["step"] != 130000 for r in rb)
    # with the parent seeded the onset is inherited: also no candidate
    by, inh, starts = E.with_ancestry(child, _parent_fold(), 130000)
    eps2 = E.episodes("hx_ts_mixaug", by, inherited=inh, parent="hx_ts_3p", segments=starts)
    assert all(r["step"] != 130000 for r in P.rollback(rows, index, eps2))
    # an onset in the middle of a segment still gives one
    mid = E.episodes("r", {c: ([{"alarm": "probe_kl_max", "value": 0.5, "threshold": 0.1,
                                 "op": ">"}] if c >= 80 else []) for c in range(60, 90)},
                     segments={60: "run start"})
    rb3 = P.rollback(rows, index, mid)
    assert rb3 and rb3[0]["step"] == 2000 * 80 and rb3[0]["kind"] == "onset"


# ---- GPU spill per pid ---------------------------------------------------------------------
def _gpu_fold(adapter, own):
    f = CycleFold()
    f.feed([{"kind": "event", "name": "gpu", "cycle": c, "shared_mb": adapter[c],
             "shared_max_mb": adapter[c], "ts": float(c),
             "shared_by_pid": ({"101": own[c] / 2, "102": own[c] / 2}
                               if own is not None else {})}
            for c in range(len(adapter))])
    return f


def test_gpu_spill_per_pid():
    adapter = [180.0, 180.0, 180.0, 180.0, 900.0]            # another process spills
    own = [5.0, 5.0, 5.0, 5.0, 6.0]
    f = _gpu_fold(adapter, own)
    assert E.gpu_per_pid(f)
    by = E.alarms_by_cycle(f, gpu_baseline_mb=E.gpu_baseline(f))
    assert not by[4]                                         # not this run's spill
    f2 = _gpu_fold(adapter, [5.0, 5.0, 5.0, 5.0, 400.0])     # the run's own processes spill
    by2 = E.alarms_by_cycle(f2, gpu_baseline_mb=E.gpu_baseline(f2))
    (a,) = by2[4]
    assert a["alarm"] == "gpu_spill" and a["where"] == E.GPU_WHERE_PID
    # no per-pid data: adapter-wide, and labelled so
    f3 = _gpu_fold(adapter, None)
    assert not E.gpu_per_pid(f3)
    (a3,) = E.alarms_by_cycle(f3, gpu_baseline_mb=E.gpu_baseline(f3))[4]
    assert a3["where"] == "adapter-wide (other processes count)"
    (ep,) = E.episodes("r", E.alarms_by_cycle(f3, gpu_baseline_mb=E.gpu_baseline(f3)))
    from bgrl.dash.views.runs import alarm_line
    assert "adapter-wide (other processes count)" in alarm_line(ep)


# ---- Run-page synthesis ---------------------------------------------------------------------
def test_run_synthesis_rule():
    s = {"anchors": {"lvb:3": {**_series("bots", 3, "learner_vs_bots"), "instability": 4.7}}}
    (ep,) = E.episodes("r", _seq([0.8] * 12), kl_stop_off=True)
    out = G.synthesis(s, [ep], 3.2)
    assert out and out["text"].startswith("large per-cycle policy moves AND strength oscillation")
    assert "kl_stop off" in out["text"] and any("instability 4.7" in i for i in out["inputs"])
    assert G.synthesis(s, [], 2.0) is None                    # probe KL within 3x
    s["anchors"]["lvb:3"]["instability"] = 2.5
    assert G.synthesis(s, [ep], 9.0) is None                  # strength not oscillating
    # chronic probe KL (worst > 3x) is enough even when the latest is low
    s["anchors"]["lvb:3"]["instability"] = 5.0
    assert G.synthesis(s, [ep], 1.0) is not None
