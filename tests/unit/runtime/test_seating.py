"""Seating unit tests: pool selectors, PFSP, validation, manifest, pairing
helpers (runtime/seating.py, selfplay.PairBuffer). No processes."""

import json
import math

import numpy as np
import pytest

from bgrl.core.config import RunClocks, apply_overrides
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.mixture import OtherSource, SeatingEntry
from bgrl.runtime import seating as S
from bgrl.runtime.config import RunConfig
from bgrl.runtime.mixture import SpecMixture
from bgrl.runtime.selfplay import PairBuffer, make_token

GOOF = load_game("bgrl.games.goofspiel:GOOFSPIEL")
SCHEMA = "h-ours"


def fake_ckpts(root, run, steps, schema=SCHEMA):
    """archive/<step>/meta.json + latest.json + state.json (resolve reads JSON only)."""
    rp = root / run
    for s in steps:
        d = rp / "archive" / f"{s:08d}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "meta.json").write_text(json.dumps({"clocks": {"step": s}}))
    (rp / "latest.json").write_text(json.dumps({"step": max(steps)}))
    (rp / "state.json").write_text(json.dumps({"schema_hash": schema}))
    return rp


def entry(name, others, **kw):
    return SeatingEntry(name=name, learner_slots=kw.pop("learner_slots", 1),
                        others=tuple(OtherSource(**o) for o in others), **kw)


def rround(plan, root, learner="me/9", run="me", rng_seed=0, metrics_path=None, cap=8):
    return S.resolve_round(plan, round_=3, run_id=run, runs_root=root, learner=learner,
                           schema_hash=SCHEMA, primary="win", max_resident=cap,
                           rng=np.random.default_rng(rng_seed), clocks=RunClocks(),
                           metrics_path=metrics_path)


# ---- PFSP ---------------------------------------------------------------------
def _row(a, b, ret_a, *, finished=True, dup=None):
    return {"v": 1, "slots": [{"seat": 0, "entrant": a}, {"seat": 1, "entrant": b}],
            "returns": {"win": [ret_a, 1 - ret_a]}, "finished": finished, "duplicate_of": dup}


def test_pfsp_weights(tmp_path):
    """Fixture ledger: the learner scores 0.2 vs me/2 and 0.0 vs me/4; me/6
    is unseen (p = 0.5). 'hard' (1-p)^2 gives me/2 weight 0.64 relative to
    the member it never beats."""
    rp = fake_ckpts(tmp_path, "me", [0, 2, 4, 6, 9])
    rows = ([_row("me/9", "me/2", 1.0)] + [_row("me/2", "me/9", 1.0)] * 4   # 1 of 5
            + [_row("me/9", "me/4", 0.0)] * 3
            + [_row("me/9", "me/6", 1.0, finished=False), _row("me/9", "me/6", 1.0, dup=0)]
            + [_row("me/5", "me/4", 1.0)])                   # older learner ckpt: ignored
    led = rp / "eval" / "mini"
    led.mkdir(parents=True)
    (led / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n{torn")
    lr = S.ledger_rows(rp)
    assert S.pfsp_p(lr, "me", "me/2", "win") == pytest.approx(0.2)
    assert S.pfsp_p(lr, "me", "me/4", "win") == 0.0
    assert S.pfsp_p(lr, "me", "me/6", "win") is None          # unfinished + duplicate
    e = entry("league", [{"pool": {"select": "recent", "n": 3, "pfsp": "hard"}}])
    plan = S.parse_seating([e], GOOF, max_resident=8)
    rs = rround(plan, tmp_path)
    (ms,) = rs.members.values()
    w = {m.agent: m.w for m in ms}
    assert set(w) == {"me/2", "me/4", "me/6"}
    assert w["me/2"] / w["me/4"] == pytest.approx(0.64)
    assert w["me/6"] == pytest.approx(0.25)
    assert {m.agent: m.pfsp_p for m in ms}["me/6"] is None
    for mode, p, want in (("var", 0.2, 0.16), ("linear", 0.2, 0.8), ("hard", None, 0.25),
                          (None, 0.9, 1.0)):
        assert S.pfsp_weight(mode, p) == pytest.approx(want)


def test_pfsp_all_zero_falls_back_to_uniform(tmp_path):
    rp = fake_ckpts(tmp_path, "me", [1, 9])
    (rp / "eval" / "s").mkdir(parents=True)
    (rp / "eval" / "s" / "results.jsonl").write_text(json.dumps(_row("me/9", "me/1", 1.0)))
    e = entry("l", [{"pool": {"select": "recent", "n": 1, "pfsp": "hard", "study": "s"}}])
    rs = rround(S.parse_seating([e], GOOF, max_resident=8), tmp_path)
    (ms,) = rs.members.values()
    assert [(m.agent, m.w, m.pfsp_p) for m in ms] == [("me/1", 1.0, 1.0)]


# ---- selectors ----------------------------------------------------------------
def test_recent_spread_exclude_learner_and_empty_fallback(tmp_path):
    fake_ckpts(tmp_path, "me", [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
    es = [entry("a", [{"pool": {"select": "recent", "n": 3}}]),
          entry("b", [{"pool": {"select": "spread", "n": 3}}])]
    plan = S.parse_seating(es, GOOF, max_resident=8)
    rs = rround(plan, tmp_path, learner="me/100")
    rec, spr = (rs.members[S.pool_key(e.others[0].pool)] for e in es)
    assert [m.agent for m in rec] == ["me/70", "me/80", "me/90"]
    assert [m.agent for m in spr] == ["me/0", "me/40", "me/90"]    # 45: tie -> lower step
    assert {m.source for m in rec} == {"pool:recent"}
    assert set(rs.models) == {"me/0", "me/40", "me/70", "me/80", "me/90"}
    # a fresh run: no other checkpoint -> the learner itself
    fake_ckpts(tmp_path, "new", [0])
    rs0 = rround(plan, tmp_path, learner="new/0", run="new")
    for ms in rs0.members.values():
        assert [(m.agent, m.source) for m in ms][0][0] == "new/0"
        assert ms[0].source.endswith(":empty")
    assert rs0.models == {}


def test_band_from_latest_ratings(tmp_path):
    rp = fake_ckpts(tmp_path, "me", [1, 2, 3, 9])
    ev_old = {"kind": "eval", "study": "mini", "ratings": {"me/1": {"elo": 0}}}
    ev = {"kind": "event", "name": "eval", "study": "mini",         # as eval.mini logs it
          "ratings": {"me/1": {"elo": -500}, "me/2": {"elo": 10}, "me/3": {"elo": 40},
                      "me/9": {"elo": 30}, "bot:random": {"elo": 20},
                      "external:x": {"elo": 25}, "gone/5": {"elo": 15}}}
    other = {"kind": "eval", "study": "ladder", "ratings": {"me/1": {"elo": 30}}}
    mp_ = rp / "logs" / "metrics.jsonl"
    mp_.parent.mkdir()
    mp_.write_text("\n".join(json.dumps(x) for x in (ev_old, ev, other)) + "\n")
    e = entry("b", [{"pool": {"select": "band", "n": 5, "elo_lo": 0, "elo_hi": 50}}])
    rs = rround(S.parse_seating([e], GOOF, max_resident=8), tmp_path, metrics_path=mp_)
    (ms,) = rs.members.values()
    # learner, external, unresolvable and out-of-band ids excluded
    assert sorted(m.agent for m in ms) == ["bot:random", "me/2", "me/3"]
    assert set(rs.models) == {"me/2", "me/3"}
    e2 = entry("b", [{"pool": {"select": "band", "n": 1, "elo_lo": 0, "elo_hi": 50}}])
    picks = {next(iter(rround(S.parse_seating([e2], GOOF, max_resident=8), tmp_path,
                              metrics_path=mp_, rng_seed=s).members.values()))[0].agent
             for s in range(30)}
    assert picks == {"bot:random", "me/2", "me/3"}


def test_other_run_schema_checked(tmp_path):
    fake_ckpts(tmp_path, "me", [9])
    fake_ckpts(tmp_path, "theirs", [5], schema="h-other")
    fake_ckpts(tmp_path, "twin", [7])
    plan = S.parse_seating([entry("x", [{"agent": "theirs/latest"}])], GOOF, max_resident=8)
    with pytest.raises(ConfigError, match="schema_hash"):
        rround(plan, tmp_path)
    plan = S.parse_seating([entry("x", [{"pool": {"select": "recent", "n": 1,
                                                  "run": "theirs"}}])], GOOF, max_resident=8)
    with pytest.raises(ConfigError, match="schema_hash"):
        rround(plan, tmp_path)
    plan = S.parse_seating([entry("x", [{"agent": "twin/latest"}, {"agent": "me/latest"}])],
                           GOOF, max_resident=8)
    rs = rround(plan, tmp_path)
    assert [o.agent for o in rs.entries[0].others] == ["twin/7", "me/9"]
    assert set(rs.models) == {"twin/7"}                   # me/9 is the learner


# ---- validation ---------------------------------------------------------------
@pytest.mark.parametrize("agent,match", [
    ("external:human", "external"),
    ("bot:nope", "unknown bot"), ("justaname", "neither"), ("run/abc", "neither")])
def test_bad_agent_ids(agent, match):
    with pytest.raises(ConfigError, match=match):
        S.parse_seating([entry("x", [{"agent": agent}])], GOOF, max_resident=8)


@pytest.mark.parametrize("pool,match", [
    ({"select": "best", "n": 2}, "select"), ({"select": "recent", "n": 0}, "n must"),
    ({"select": "recent", "n": 2, "pfsp": "easy"}, "pfsp"),
    ({"select": "recent", "n": 2, "wat": 1}, "unknown pool keys"),
    ({"select": "band", "n": 2}, "elo_lo"), ({"select": "recent", "n": 2, "elo_lo": 1}, "band"),
    ({"select": "band", "n": 2, "elo_lo": 5, "elo_hi": 1}, "elo_lo")])
def test_bad_pools(pool, match):
    with pytest.raises(ConfigError, match=match):
        S.parse_seating([entry("x", [{"pool": pool}])], GOOF, max_resident=8)


def test_residency_bound():
    es = [entry("a", [{"pool": {"select": "recent", "n": 4}}, {"agent": "r/1"},
                      {"agent": "bot:random"}]),
          entry("b", [{"pool": {"select": "recent", "n": 4}}, {"agent": "r/2"}])]
    plan = S.parse_seating(es, GOOF, max_resident=7)      # 1 + 2 fixed + 4 (shared pool)
    assert plan.bound == 7 and plan.fixed_ckpts == ("r/1", "r/2")
    with pytest.raises(ConfigError, match="resident"):
        S.parse_seating(es, GOOF, max_resident=6)


def test_paired_mirror_refused():
    with pytest.raises(ConfigError, match="paired"):
        S.parse_seating([SeatingEntry(name="m", paired=True)], GOOF, max_resident=8)


def test_weights_and_manifest(tmp_path):
    fake_ckpts(tmp_path, "me", [3, 9])
    es = [SeatingEntry(name="mirror", weight=3.0),
          entry("league", [{"agent": "bot:random", "w": 1.0},
                           {"pool": {"select": "recent", "n": 2}, "w": 3.0}])]
    rs = rround(S.parse_seating(es, GOOF, max_resident=8), tmp_path)
    assert rs.weights == {"mirror": 0.75, "league": 0.25}
    (line,) = rs.manifest_lines({"cycle": 2})
    assert line["round"] == 3 and line["entry"] == "league" and line["weight"] == 0.25
    assert line["members"] == [
        {"agent": "bot:random", "w": 0.25, "source": "fixed", "pfsp_p": None},
        {"agent": "me/3", "w": 0.75, "source": "pool:recent", "pfsp_p": None}]
    p = tmp_path / "pool_manifest.jsonl"
    assert rs.write_manifest(p, {"cycle": 2}) == 1 and rs.write_manifest(p, {}) == 1
    assert len(p.read_text().splitlines()) == 2
    assert S.mirror_round("x/0").weights == {"mirror": 1.0}


# ---- per game -----------------------------------------------------------------
def test_seat_plan_rotation():
    p = S.SeatPlan(entry="e", agents=("L", "a", "L", "b"), learner_seats=(0, 2), paired=True)
    assert p.rotated(1).agents == ("b", "L", "a", "L") and p.rotated(1).learner_seats == (1, 3)
    assert p.rotated(4) == p
    s = p.seating()
    assert s["roles"] == {0: "learner", 1: "other", 2: "learner", 3: "other"}
    assert s["log_seats"] == s["learner_seats"] == [0, 2]


def test_mirror_default():
    """No seating config -> every game all-learner, all seats logged."""
    cfg = apply_overrides(RunConfig(), [])
    assert cfg.selfplay.seating == ()
    plan = S.parse_seating(cfg.selfplay.seating, GOOF, max_resident=8)
    assert plan.is_mirror and plan.weights_at(RunClocks()) == {"mirror": 1.0}
    mix = SpecMixture.from_config((), GOOF)
    sampler = S.OpponentSampler(S.mirror_round("me/0"), RunClocks())
    for i in range(50):
        for smp in (None, sampler):
            t = make_token(GOOF, mix, cfg, None, RunClocks(), "me", 0, i, "me/0", smp)
            n = t["spec"]["num_players"]
            s = t["seating"]
            assert s["entry"] == "mirror" and s["agents"] == ["me/0"] * n
            assert s["learner_seats"] == s["log_seats"] == list(range(n))
            assert set(s["roles"].values()) == {"learner"} and t["pair_id"] is None


def test_pair_buffer():
    pb = PairBuffer()
    toks = [{"game_idx": g, "pair_id": 10 if g < 13 else 20} for g in (10, 11, 12, 20, 21)]
    toks.append({"game_idx": 5, "pair_id": None})
    pb.register(toks)

    def rec(g, pid):
        return {"meta": {"game_idx": g, "pair_id": pid}}
    assert len(pb.record(rec(5, None))) == 1                 # unpaired: straight through
    assert pb.record(rec(10, 10)) == [] and pb.record(rec(12, 10)) == []
    out = pb.record(rec(11, 10))
    assert [r["meta"]["game_idx"] for r in out] == [10, 12, 11]
    assert not any(r["meta"]["pair_incomplete"] for r in out)
    assert pb.record(rec(21, 20)) == []
    out = pb.crash(20)
    assert [r["meta"]["pair_incomplete"] for r in out] == [True]
    assert pb.flush() == [] and pb.counts == {"groups": 2, "complete": 1, "incomplete": 1}
    pb.register([{"game_idx": 30, "pair_id": 30}, {"game_idx": 31, "pair_id": 30}])
    pb.record(rec(30, 30))
    (r,) = pb.flush()
    assert r["meta"]["pair_incomplete"] is True and math.isfinite(pb.counts["groups"])
