"""Key normalisation, fan-out dimensions, tables, the key catalogue
and scale ids. Golden key set: tests/fixtures/dash/keyset_hx.json (a new
logger field shows up as a diff; regenerate deliberately with
BGRL_UPDATE_GOLDEN=1)."""

import json
import os
from pathlib import Path

import pytest

from bgrl.dash import keys as K
from bgrl.dash import scales as S
from bgrl.dash import tables as T
from bgrl.runtime.report import CycleFold, read_events

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"


def _fold(name):
    f = CycleFold()
    f.feed(read_events(FIX / "metrics" / f"{name}_trim.jsonl"))
    return f


def _tables(name):
    f = _fold(name)
    tb = T.TableBuilder()
    tb.update(f)
    return f, tb, tb.tables(f)


def test_keyset_golden():
    _, _, t = _tables("hx_ts_mixaug")
    got = T.keyset(t)
    p = FIX / "keyset_hx.json"
    if os.environ.get("BGRL_UPDATE_GOLDEN") == "1":
        p.write_text(json.dumps(got, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    want = json.loads(p.read_text(encoding="utf-8"))
    added, removed = sorted(set(got) - set(want)), sorted(set(want) - set(got))
    assert not added and not removed, f"new keys {added}; gone {removed}"
    assert got == want
    # fan-outs are dimensions, not keys
    assert got["per_family.games"] == ["family"]
    assert got["metrics.entropy"] == ["head", "phase"]
    assert got["game_diag.first_seat_win"] == ["family", "players"]
    assert "per_family.3p.games" not in got and not any(".3p" in k for k in got)
    assert not any(k.startswith(("perf.actor", "shutdown", "probe_kl")) for k in got)
    # every catalogue entry has a group and a scale
    cat = t["keys"]
    assert all(g in K.GROUPS for g in cat["group"]) and all(cat["scale"])
    assert K.group_of("game_diag.turns") == "Game" and K.group_of("ratio.p95") == "Learner"
    assert K.group_of("steps_logged") == "Self-play"
    assert "Near 1 is healthy" in K.help_of("ratio.p95")       # what it is + how to read it


def test_templating_bounded():
    """Per-opponent / per-actor ids do not create keys: the key count stays
    the same however many checkpoints the seating met."""
    base = {"kind": "round", "games": 10,
            "per_other_agent": {"bot:clock": {"games": 3, "result_mean": 0.4}},
            "perf": {"actor": {"actor-0": {"crashes": 0}}}}
    k1 = {k for k, _, _ in K.normalise(base)}
    many = dict(base)
    many["per_other_agent"] = {f"run/{s}": {"games": 1, "result_mean": 0.5}
                               for s in range(0, 200000, 2000)}
    many["perf"] = {"actor": {f"actor-{i}": {"crashes": 0} for i in range(64)}}
    trip = K.normalise(many)
    assert {k for k, _, _ in trip} == k1
    agents = {dict(d)["agent"] for k, d, _ in trip if k == "per_other_agent.games"}
    assert len(agents) == 100                         # ids kept as dimension values
    # bools become 0/1; strings and null dropped; denied subtrees skipped
    t = K.normalise({"kind": "epoch", "plan": {"widened_window": True, "notes": ["x"]},
                     "kl_stop": {"fired": None, "mode": "off"}, "shutdown": {"crashes": 1}})
    assert t == [("plan.widened_window", (), 1.0)]
    # allow overrides a deny
    t = K.normalise({"shutdown": {"crashes": 2}}, allow=("shutdown",))
    assert t == [("shutdown.crashes", (), 2.0)]


def test_tables_shape_and_incremental():
    f, tb, t = _tables("hx_v1_3p")
    cyc = t["cycles"]
    assert cyc["cycle"] == f.cycles()
    n = len(cyc["cycle"])
    assert all(len(v) == n for v in cyc.values())
    i1 = cyc["cycle"].index(1)
    assert cyc["games"][i1] is None and cyc["ratio.p95"][i1] is not None  # rolled-back round
    assert cyc["step"][0] == cyc["step_epoch"][0]
    d = t["dims"]
    assert len({len(v) for v in d.values()}) == 1
    ev = t["events"]
    assert "rollback" in ev["name"]
    rb = ev["name"].index("rollback")
    assert ev["step"][rb] == 4000 and "to cycle 1" in ev["detail"][rb]
    assert set(t["gpu"]["cycle"]) <= set(f.cycles())
    # incremental == full
    g = CycleFold()
    evs = read_events(FIX / "metrics" / "hx_v1_3p_trim.jsonl")
    g.feed(evs[:30])
    tb2 = T.TableBuilder()
    tb2.update(g)
    tb2.update(g, g.feed(evs[30:]))
    assert tb2.tables(g) == t


def test_probe_kl_long_table():
    f, _, t = _tables("hx_ts_mixaug")
    p = t["probe_kl"]
    assert len({len(v) for v in p.values()}) == 1
    c = f.cycles()[-1]
    ep = f.state()[c]["epochs"][-1]
    rows = [i for i, cc in enumerate(p["cycle"]) if cc == c]
    means = [p["value"][i] for i in rows if p["phase"][i] is None and p["head"][i] is None]
    assert len(means) == len(ep["probe_kl"])
    assert means[-1] == pytest.approx(ep["probe_kl"][-1]["mean"])
    ph = {p["phase"][i] for i in rows if p["phase"][i] is not None}
    assert ph == set(ep["probe_kl"][0]["by_phase"])
    both = [i for i in rows if p["phase"][i] and p["head"][i]]
    assert both                                       # by_phase_head rows
    assert all(p["step"][i] == ep["step"] for i in rows)


def test_splits_long_table(tmp_path):
    _, _, t = _tables("hx_ts_mixaug")
    # the fixture's only split is players=None: one bucket, so degenerate
    assert T.degenerate_splits(t) == ["players"]
    # a split that names a spec key and has real values is not
    f = CycleFold()
    f.feed([{"kind": "round", "clocks": {"cycle": 0, "step": 0}, "round": 0, "games": 9,
             "game_diag": {"all": {"turns": 30},
                           "by_split": {"num_players": {"3": {"turns": 28},
                                                        "4": {"turns": 33}}}}}])
    tb = T.TableBuilder()
    tb.update(f)
    t2 = tb.tables(f)
    assert T.degenerate_splits(t2) == []
    assert T.keyset(t2)["game_diag.turns"] == ["num_players"]
    ds = [T.parse_dims(x) for x in t2["dims"]["dims"]]
    assert {"num_players": "3"} in ds and {"num_players": "4"} in ds
    assert t2["cycles"]["game_diag.turns"] == [30.0]           # 'all' is the cycle value


def test_scale_compat():
    a = S.elo_mini("hx_ts_mixaug", 109)
    assert a == "elo_mini:hx_ts_mixaug:refit@c109"
    assert not S.compatible(a, S.elo_mini("hx_ts_mixaug", 108))      # another refit
    assert not S.compatible(a, S.elo_mini("hx_ts_mixaug", asof=True))
    s3 = S.anchor_score("bot:investor", 3, "learner_vs_bots")
    assert s3 == "anchor_score:bot:investor:3p:learner_vs_bots"
    assert not S.compatible(s3, S.anchor_score("bot:investor", 3, "bot_vs_learners"))
    assert not S.compatible(s3, S.anchor_score("bot:investor", 4, "learner_vs_bots"))
    assert S.compatible(s3, s3) and S.compatible(None, s3)
    with pytest.raises(ValueError):
        S.anchor_score("bot:x", 3, "mixed")
    with pytest.raises(ValueError):
        S.elo_mini("r")
    assert S.family(s3) == "anchor_score"
    assert K.scale_of("resolved_frac") == S.PROB and K.scale_of("games") == S.COUNT
    assert K.scale_of("per_phase.apply_ms") == S.MS and K.scale_of("minutes") == \
        "key:minutes"
    assert K.scale_of("grad_norm.median") == "key:grad_norm.median"
    from bgrl.core.dashdecl import LabelDecl
    assert K.scale_of("game_diag.first_seat_win",
                      {"game_diag.first_seat_*": LabelDecl(kind="per_seat_share")}) == \
        "per_seat_share"
    assert K.scale_of("game_diag.winner_money",
                      {"game_diag.*money*": {"kind": "game_units", "unit": "money"}}) == \
        "game_units:money"
