"""A run's strength from its logs: refit vs as-of Elo, anchor
scores per (anchor, N, design), trends, instability, coop dispatch."""

from pathlib import Path

from bgrl.dash import scales
from bgrl.dash.collect import Collector
from bgrl.dash.meta import run_meta
from bgrl.dash.store import Store
from bgrl.dash.strength import StrengthCache, step_of, strength, study_anchor_scores
from bgrl.runtime.report import CycleFold

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"


def _run(run, tmp_path):
    m = run_meta(RUNS / run)
    col = Collector(Store(RUNS, "x", override=tmp_path / "store"), persist=False)
    cs = col.collect_run(m)
    cache = StrengthCache(tmp_path / "store" / "strength.json")
    cache.update(m.path, m.run_id, cs.ledgers)
    return m, col.state(m.run_id).fold, cache


def test_strength_fixture_run(tmp_path):
    m, fold, cache = _run("hx_ts_mixaug", tmp_path)
    s = strength(m.run_id, fold, config=m.config, studies=cache.studies)
    assert s["ns"] == [3, 4, 5] and s["pooled_over_n"]
    # refit: every checkpoint re-rated by the last event, own steps sorted
    ref = s["refit"]
    last = fold.cycles()[-1]
    assert ref["scale"] == scales.elo_mini("hx_ts_mixaug", last)
    steps = [p["step"] for p in ref["checkpoints"]]
    assert steps == sorted(steps) and steps[0] == 130000
    assert {p["entrant"] for p in ref["others"]} >= {"bot:random", "bot:investor"}
    assert all("median" in p for p in ref["checkpoints"])
    # as-of: each event's newest checkpoint; an old checkpoint differs from refit
    asof = {p["step"]: p["elo"] for p in s["asof"]}
    refit = {p["step"]: p["elo"] for p in ref["checkpoints"]}
    old = min(asof)
    assert old in refit and abs(asof[old] - refit[old]) > 1.0
    assert s["asof_scale"] == "elo_mini:hx_ts_mixaug:asof"
    # both designs present: bots vs learner copies per N (mini ledgers), and
    # one learner among bots (round events; pooled over the 3-5p mixture)
    designs = {sid.rsplit(":", 1)[1] for sid in s["anchors"]}
    assert designs == {"bot_vs_learners", "learner_vs_bots"}
    bvl = [sid for sid in s["anchors"] if sid.endswith("bot_vs_learners")]
    assert any(":3p:" in sid for sid in bvl)
    lvb = s["anchors"]["anchor_score:bots:mixp:learner_vs_bots"]
    # mixed N: scaled by the same cycle's mirror share (E[1/N]), so 1.0 is fair
    p = lvb["points"][0]
    assert p["scaled"] is True and p["fair_from"] == "mirror"
    assert 0.5 < p["score"] < 3.0
    assert lvb["trend"]["verdict"] in ("up", "down", "flat", "unknown")
    assert lvb["instability"] is not None and lvb["instability"] > 1
    for sid in bvl:
        p = s["anchors"][sid]["points"][0]
        assert p["design"] == "bot_vs_learners" and p["anchor"].startswith("bot:")
        assert 0 <= p["score"] and p["n_games"] > 0
    # the cache persisted and reloads
    again = StrengthCache(tmp_path / "store" / "strength.json")
    assert again.studies == cache.studies
    assert not again.update(m.path, m.run_id, [])


def test_single_n_run_scales_learner_vs_bots(tmp_path):
    m, fold, cache = _run("hx_v1_3p", tmp_path)
    s = strength(m.run_id, fold, config=m.config, studies=cache.studies)
    assert s["ns"] == [3] and not s["pooled_over_n"]
    lvb = s["anchors"]["anchor_score:bots:3p:learner_vs_bots"]["points"]
    r = fold.state()[lvb[0]["cycle"]]["round"]["per_entry"]["vs_bots"]
    assert lvb[0]["score"] == r["result_mean"] * 3 and lvb[0]["scaled"]


def test_two_seat_vs_prev(tmp_path):
    m, fold, cache = _run("lt_v4", tmp_path)
    s = strength(m.run_id, fold, config=m.config, studies=cache.studies)
    assert s["vs_prev"] and all(0 <= p["score"] <= 1 for p in s["vs_prev"])


def test_coop_dispatch():
    f = CycleFold()
    evs = []
    for c, mean in enumerate([0.2, 0.35, 0.5, 0.6]):
        latest = f"co/{1000 * (c + 1)}"
        evs.append({"kind": "event", "name": "eval", "study": "mini", "cycle": c,
                    "latest": latest, "ratings": {}, "primary": "score",
                    "scores": {latest: {"mean": mean, "lo": mean - 0.1, "hi": mean + 0.1,
                                        "n": 40}},
                    "vs_prev": None, "vs": {}, "ts": float(c)})
    f.feed(evs)
    s = strength("co", f, outcome="coop", primary="score")
    assert [p["mean"] for p in s["coop"]] == [0.2, 0.35, 0.5, 0.6]
    assert [p["step"] for p in s["coop"]] == [1000, 2000, 3000, 4000]
    assert s["coop_scale"] == "coop_mean:score" and s["asof"] == []


def test_study_anchor_scores_and_step_of():
    assert step_of("r/12000") == 12000 and step_of("r/12000", "other") is None
    assert step_of("bot:random") is None
    rows = []
    for g in range(40):
        rows.append({"num_players": 3, "cell": 0, "game_in_cell": g, "finished": True,
                     "composition": {"r/2000": 2, "bot:b": 1},
                     "slots": [{"seat": 0, "entrant": "r/2000"}, {"seat": 1, "entrant": "r/2000"},
                               {"seat": 2, "entrant": "bot:b"}],
                     "returns": {"win": [1.0, 0.0, 0.0] if g % 2 else [0.0, 0.0, 1.0]}})
        rows.append({"num_players": 3, "cell": 1, "game_in_cell": g, "finished": True,
                     "composition": {"r/2000": 2, "r/1000": 1},
                     "slots": [{"seat": 0, "entrant": "r/2000"}, {"seat": 1, "entrant": "r/2000"},
                               {"seat": 2, "entrant": "r/1000"}],
                     "returns": {"win": [1.0, 0.0, 0.0]}})
    out = study_anchor_scores(rows, "r")
    # the bot anchor, and the previous checkpoint as its own design
    assert [o["design"] for o in out] == ["bot_vs_learners", "learners_vs_prev"]
    p = out[1]
    assert (p["anchor"], p["prev"], p["prev_step"]) == ("prev", "r/1000", 1000)
    assert abs(p["score"] - 1.5) < 1e-9                    # the copies win every game: N/(N-1)
    a = out[0]
    assert (a["anchor"], a["n"], a["latest"], a["step"]) == ("bot:b", 3, "r/2000", 2000)
    # learners win half the games: each copy 1/4 per game -> x3 = 0.75
    assert abs(a["score"] - 0.75) < 1e-9
    assert study_anchor_scores([], "r") == []
