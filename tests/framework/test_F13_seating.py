"""F13 seating: seating entry and other-source frequencies, learner_slots
distributions, fill modes, family / player-count filters, paired groups,
external and residency refusals -- through the self-play stage's own token
builder; also log_others, slow-bot routing and per-bot timing."""

import json
import multiprocessing as mp
from collections import Counter

import numpy as np
import pytest

from bgrl.core import metrics
from bgrl.core.config import RunClocks, apply_overrides
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.records import ShardReader
from bgrl.runtime import selfplay
from bgrl.runtime.config import RunConfig, fresh_config, init_run_dir
from bgrl.runtime.mixture import SpecMixture
from bgrl.runtime.rundir import RunDir
from bgrl.runtime.seating import OpponentSampler, parse_seating, resolve_round
from bgrl.runtime.selfplay import make_tokens

GOOF_REF = "bgrl.games.goofspiel:GOOFSPIEL"
GOOF = load_game(GOOF_REF)
CHI2_001 = {1: 10.83, 2: 13.82, 3: 16.27, 4: 18.47}
LEARNER = "f13/0"


def chi2(obs: dict, probs: dict) -> tuple[float, int]:
    n = sum(obs.values())
    keys = sorted(probs)
    o = np.array([obs.get(k, 0) for k in keys], np.float64)
    e = np.array([probs[k] * n for k in keys], np.float64)
    assert set(obs) <= set(probs), (obs, probs)
    return float(((o - e) ** 2 / e).sum()), len(keys) - 1


def cfg_of(specs, seating, extra=()):
    return apply_overrides(RunConfig(), [f"selfplay.specs={json.dumps(specs)}",
                                         f"selfplay.seating={json.dumps(seating)}", *extra])


def tokens(cfg, n, tmp_path, clocks=RunClocks()):
    """n token GROUPS (paired entries give several tokens per group)."""
    plan = parse_seating(cfg.selfplay.seating, GOOF, max_resident=8)
    (tmp_path / "f13").mkdir(exist_ok=True)
    rs = resolve_round(plan, round_=0, run_id="f13", runs_root=tmp_path, learner=LEARNER,
                       schema_hash="h", primary="win", max_resident=8, clocks=clocks,
                       rng=np.random.default_rng(0))
    sampler = OpponentSampler(rs, clocks)
    mix = SpecMixture.from_config(cfg.selfplay.specs, GOOF)
    out, idx = [], 0
    for _ in range(n):
        g = make_tokens(GOOF, mix, cfg, None, clocks, "f13", 0, idx, LEARNER, sampler)
        out.append(g)
        idx += len(g)
    return out, rs


FOUR = [{"family": "four", "gen": "default", "params": {"num_players": 4}}]


def test_entry_and_source_frequencies(tmp_path):
    seating = [{"name": "mirror", "weight": 2},
               {"name": "bots", "weight": 1, "learner_slots": 1,
                "others": [{"agent": "bot:random", "w": 1}, {"agent": "bot:match", "w": 3}]},
               {"name": "half", "weight": 1, "learner_slots": 2,
                "others": [{"agent": "bot:random"}]}]
    groups, rs = tokens(cfg_of(FOUR, seating), 20_000, tmp_path)
    toks = [g[0] for g in groups]
    ent = Counter(t["seating"]["entry"] for t in toks)
    c, df = chi2(ent, rs.weights)
    assert rs.weights == {"mirror": 0.5, "bots": 0.25, "half": 0.25}
    assert c < CHI2_001[df], (ent, rs.weights)
    src = Counter(a for t in toks if t["seating"]["entry"] == "bots"
                  for s, a in enumerate(t["seating"]["agents"])
                  if s not in t["seating"]["learner_seats"])
    c, df = chi2(src, {"bot:random": 0.25, "bot:match": 0.75})
    assert c < CHI2_001[df], src
    for t in toks:
        s = t["seating"]
        k = len(s["learner_seats"])
        assert k == {"mirror": 4, "bots": 1, "half": 2}[s["entry"]]
        assert [a == LEARNER for a in s["agents"]] == [i in s["learner_seats"] for i in range(4)]
        assert {i for i, r in s["roles"].items() if r == "learner"} == set(s["learner_seats"])
    # learner seats are placed at random: every seat holds the learner in 'bots' games
    seats = Counter(t["seating"]["learner_seats"][0] for t in toks
                    if t["seating"]["entry"] == "bots")
    c, df = chi2(seats, {i: 0.25 for i in range(4)})
    assert c < CHI2_001[df], seats


def test_learner_slots_distributions_and_fill_modes(tmp_path):
    seating = [{"name": "dist", "learner_slots": {"1": 0.25, "2": 0.25, "3": 0.5},
                "others": [{"agent": "bot:random"}, {"agent": "bot:match"}],
                "fill": "independent"}]
    groups, _ = tokens(cfg_of(FOUR, seating), 8000, tmp_path)
    ks = Counter(len(g[0]["seating"]["learner_seats"]) for g in groups)
    c, df = chi2(ks, {1: 0.25, 2: 0.25, 3: 0.5})
    assert c < CHI2_001[df], ks
    # independent fill: some games seat both bots
    mixed = sum(len({a for a in g[0]["seating"]["agents"] if a != LEARNER}) == 2 for g in groups)
    assert mixed > 500

    shared = [dict(seating[0], fill="shared")]
    groups, _ = tokens(cfg_of(FOUR, shared), 4000, tmp_path)
    kinds = Counter()
    for g in groups:
        others = {a for a in g[0]["seating"]["agents"] if a != LEARNER}
        assert len(others) == 1               # one draw fills every other seat
        kinds[others.pop()] += 1
    c, df = chi2(kinds, {"bot:random": 0.5, "bot:match": 0.5})
    assert c < CHI2_001[df], kinds

    for ls, want in (("all_but_one", 3), (7, 3), (1, 1)):
        s = [{"name": "x", "learner_slots": ls, "others": [{"agent": "bot:random"}]}]
        groups, _ = tokens(cfg_of(FOUR, s), 50, tmp_path)
        assert {len(g[0]["seating"]["learner_seats"]) for g in groups} == {want}


def test_family_and_player_count_filters(tmp_path):
    specs = [{"family": "two", "gen": "small", "weight": 1},
             {"family": "three", "gen": "default", "params": {"num_players": 3}, "weight": 1},
             {"family": "four", "gen": "default", "params": {"num_players": 4}, "weight": 1}]
    seating = [{"name": "fam", "weight": 1, "families": ["two"], "learner_slots": 1,
                "others": [{"agent": "bot:random"}]},
               {"name": "np", "weight": 1, "num_players": [4], "learner_slots": 1,
                "others": [{"agent": "bot:match"}]}]
    groups, _ = tokens(cfg_of(specs, seating), 3000, tmp_path)
    by = Counter((g[0]["family"], g[0]["seating"]["entry"]) for g in groups)
    assert set(by) == {("two", "fam"), ("three", "mirror"), ("four", "np")}, by
    for g in groups:
        t = g[0]
        if t["seating"]["entry"] == "np":
            assert len(t["seating"]["agents"]) == 4 and "bot:match" in t["seating"]["agents"]


def test_paired_groups_share_spec_seed_and_rotate(tmp_path):
    specs = [{"family": "three", "gen": "default", "params": {"num_players": [2, 4]}}]
    seating = [{"name": "mirror", "weight": 1},
               {"name": "duo", "weight": 1, "learner_slots": 1, "paired": True,
                "others": [{"agent": "bot:random"}, {"agent": "bot:match"}]}]
    groups, _ = tokens(cfg_of(specs, seating), 400, tmp_path)
    n_paired = 0
    idx = 0
    for g in groups:
        assert [t["game_idx"] for t in g] == list(range(idx, idx + len(g)))
        idx += len(g)
        t0 = g[0]
        if t0["seating"]["entry"] == "mirror":
            assert len(g) == 1 and t0["pair_id"] is None
            continue
        n_paired += 1
        n = t0["spec"]["num_players"]
        assert len(g) == n
        assert {json.dumps(t["spec"], sort_keys=True) for t in g} == {json.dumps(t0["spec"],
                                                                      sort_keys=True)}
        assert all(t["seeds_key"] == t0["seeds_key"] for t in g)
        assert [t["pair_pos"] for t in g] == list(range(n))
        assert {t["pair_id"] for t in g} == {t0["game_idx"]}
        assert [t.get("action_salt") for t in g] == [None] + list(range(1, n))
        # the learner slot visits every seat once; the table rotates as a whole
        assert sorted(t["seating"]["learner_seats"][0] for t in g) == list(range(n))
        a0 = t0["seating"]["agents"]
        for j, t in enumerate(g):
            assert t["seating"]["agents"] == [a0[(s - j) % n] for s in range(n)]
    assert n_paired > 100


def _run(tmp_path, seating, extra=()):
    stub = ["selfplay.server_entry=support.stub_server:serve", "selfplay.cold_start=false",
            "selfplay.actors=2", "selfplay.k=4", "selfplay.target_rows=60",
            "selfplay.min_games=20", "selfplay.perf_interval_s=0.5",
            f"selfplay.seating={json.dumps(seating)}"]
    cfg = fresh_config(GOOF, stub + list(extra))
    rd = RunDir("sp", tmp_path)
    init_run_dir(rd, GOOF_REF, cfg)
    return rd


@pytest.fixture
def _metrics_reset():
    yield
    metrics.configure(None)


def test_external_in_seating_is_config_error(tmp_path, _metrics_reset):
    """Refused by the stage before any spawn (exit 2)."""
    rd = _run(tmp_path, [{"name": "x", "learner_slots": 1, "others": [{"agent": "external:human"}]}])
    with pytest.raises(ConfigError, match="external"):
        selfplay.run_round(rd, 0)
    assert selfplay.main(["--run-dir", str(rd.path), "--round", "0"]) == 2
    assert not mp.active_children() and not rd.partial_path(0).exists()


def test_residency_over_bound_is_config_error(tmp_path, _metrics_reset):
    seating = [{"name": "league", "learner_slots": 1,
                "others": [{"pool": {"select": "recent", "n": 3}}, {"agent": "sp/latest"}]}]
    rd = _run(tmp_path, seating, ["selfplay.server.max_resident_models=4"])
    with pytest.raises(ConfigError, match="resident"):
        selfplay.run_round(rd, 0)
    assert not mp.active_children() and not rd.partial_path(0).exists()


@pytest.mark.slow
def test_seating_round_on_stub_server(tmp_path, _metrics_reset):
    """A real round: mirror + a paired league entry (bot + pool). Records
    carry their entry and pair fields; every group is complete; the manifest
    and the per-entry / per-other-agent summary are written."""
    seating = [{"name": "mirror", "weight": 1},
               {"name": "league", "weight": 2, "learner_slots": 1, "paired": True,
                "others": [{"agent": "bot:random", "w": 1},
                           {"pool": {"select": "recent", "n": 2}, "w": 1}]}]
    rd = _run(tmp_path, seating)
    res = selfplay.run_round(rd, 0)
    assert res.exit_code == 0, res.reason
    recs = ShardReader(rd.shard_path(0)).read_all()
    s = json.loads(rd.summary_path(0).read_text())
    assert s["seating"] == pytest.approx({"mirror": 1 / 3, "league": 2 / 3})
    assert "league" in s["per_entry"] and set(s["per_entry"]) <= {"mirror", "league"}
    assert sum(v["games"] for v in s["per_entry"].values()) == len(recs)
    assert "bot:random" in s["per_other_agent"]
    assert s["per_entry"]["league"]["margin_mean"] is not None
    groups: dict = {}
    for r in recs:
        m = r["meta"]
        if m["seating_entry"] == "league":
            assert m["pair_id"] is not None and m["pair_incomplete"] is False
            groups.setdefault(m["pair_id"], []).append(m)
            assert set(m["learner_seats"]) == {int(k) for k, v in m["roles"].items()
                                               if v == "learner"}
        else:
            assert m["pair_id"] is None and "pair_incomplete" not in m
    assert groups and s["pairs"]["incomplete"] == 0
    assert s["pairs"]["complete"] == len(groups) == s["pairs"]["groups"]
    for ms in groups.values():
        assert len(ms) == ms[0]["num_players"]
        assert sorted(m["learner_seats"][0] for m in ms) == list(range(len(ms)))
    (line,) = [json.loads(x) for x in rd.pool_manifest.read_text().splitlines()]
    assert line["entry"] == "league" and line["round"] == 0
    # no checkpoint yet: the pool falls back to the learner itself
    assert {m["source"] for m in line["members"]} == {"fixed", "pool:recent:empty"}
    assert not mp.active_children()


# ---------------------------------------------------------------------------
# log_others, slow-bot actor routing, per-bot timing
# ---------------------------------------------------------------------------
BOTS = [{"name": "mirror", "weight": 1},
        {"name": "vs", "weight": 1, "learner_slots": 1, "others": [{"agent": "bot:match"}]}]


@pytest.mark.parametrize("mode", ["none", "value", "value+policy"])
def test_log_others_token_log_seats_and_roles(tmp_path, mode):
    seating = [{"name": "vs", "learner_slots": 1, "others": [{"agent": "bot:random"}]}]
    cfg = cfg_of(FOUR, seating, [f"selfplay.play.log_others={mode}"])
    groups, _ = tokens(cfg, 50, tmp_path)
    for (t,) in groups:
        s = t["seating"]
        assert s["log_seats"] == (s["learner_seats"] if mode == "none" else [0, 1, 2, 3])
        assert {i for i, r in s["roles"].items() if r == "other"} == \
            set(range(4)) - set(s["learner_seats"])


def _fake_gm(**bots):
    from types import SimpleNamespace
    return SimpleNamespace(name="fake", bots=bots)


def test_mu_kind_and_value_policy_refusal(caplog):
    from bgrl.core.agents import bot, make_agent
    from bgrl.runtime.seating import check_log_others, mu_kind

    def first(state, rng):
        return 0
    det = bot(name="det", policy=lambda s: {0: 1.0})
    det.deterministic = True
    gm = _fake_gm(plain=first, pol=bot(name="pol", policy=lambda s: {0: .5, 1: .5}), det=det)
    assert mu_kind(make_agent(gm, "bot:plain")) == "none"
    assert mu_kind(make_agent(gm, "bot:pol")) == "exact"
    assert mu_kind(make_agent(gm, "bot:det")) == "one_hot"
    assert mu_kind(make_agent(gm, "bot:random")) == "exact"
    assert mu_kind(make_agent(GOOF, "bot:greedy1")) == "none"
    assert mu_kind(make_agent(GOOF, "f13/0")) == "exact"            # NN agents supply mu
    for mode in ("none", "value"):
        assert check_log_others(gm, ["bot:plain", "bot:det"], mode) == []
    with pytest.raises(ConfigError, match="bot:plain supplies none"):
        check_log_others(gm, ["bot:pol", "bot:plain"], "value+policy")
    with caplog.at_level("WARNING"):
        warns = check_log_others(gm, ["bot:det", "bot:pol", "run/7"], "value+policy")
    assert len(warns) == 1 and "bot:det" in warns[0] and "one-hot" in caplog.text


def test_value_policy_mu_less_bot_refused_before_spawn(tmp_path, _metrics_reset):
    rd = _run(tmp_path, BOTS, ["selfplay.play.log_others=value+policy"])
    with pytest.raises(ConfigError, match="value\\+policy"):
        selfplay.run_round(rd, 0)
    assert selfplay.main(["--run-dir", str(rd.path), "--round", "0"]) == 2
    assert not mp.active_children() and not rd.partial_path(0).exists()


def test_bot_routing_groups():
    from bgrl.core.agents import bot
    from bgrl.runtime.seating import bot_routing

    def first(state, rng):
        return 0
    gm = _fake_gm(fast=first, plan=bot(first, name="plan", cost="slow"), idle=first)
    seating = cfg_of(FOUR, [{"name": "a", "learner_slots": 1,
                             "others": [{"agent": "bot:fast"}, {"agent": "bot:plan"}]},
                            {"name": "b", "learner_slots": 1,
                             "others": [{"agent": "bot:random"}]}]).selfplay.seating
    plan = parse_seating(seating, gm, max_resident=8)
    r = bot_routing(plan, gm, {})
    assert r.groups == {"bot:plan": "slow:plan"} and r.sizes == {"slow:plan": 1}
    r = bot_routing(plan, gm, {"bot:fast": 2, "idle": 3})   # idle: in no entry, skipped
    assert r.groups == {"bot:fast": "slow:fast", "bot:plan": "slow:plan"}
    assert r.sizes == {"slow:fast": 2, "slow:plan": 1}
    assert r.route({"agents": ["L", "bot:random"]}) == "default"
    assert r.route({"agents": ["L", "bot:plan", "bot:fast"]}) == "slow:plan"
    with pytest.raises(ConfigError, match="unknown bot"):
        bot_routing(plan, gm, {"bot:nope": 1})
    with pytest.raises(ConfigError, match="bot_actors"):
        apply_overrides(RunConfig(), ['selfplay.bot_actors={"bot:fast": 0}'])


def test_bot_budget_overruns():
    stats = {"default": {"match": {"calls": 10, "mean_ms": 3.0, "p99_ms": 80.0},
                         "random": {"calls": 10, "mean_ms": .01, "p99_ms": .02}},
             "slow:plan": {"plan": {"calls": 5, "mean_ms": 900.0, "p99_ms": 2000.0}}}
    (o,) = selfplay.bot_budget_overruns(stats, 50.0)
    assert o["bot"] == "bot:match" and o["group"] == "default" and o["budget_ms"] == 50.0
    assert selfplay.bot_budget_overruns(stats, 100.0) == []


@pytest.mark.slow
def test_log_others_value_and_slow_bot_routing_round(tmp_path, _metrics_reset):
    """A real round on the stub server: log_others='value' logs the bot's
    seats as role 'other' with behavior_prob NaN (bot:match has no policy)
    and those rows never fill the quota; games seating bot:match run ONLY
    on the dedicated 'slow:match' actor (actor id 2, after the 2 shared
    ones); per-bot timing is reported per group and the budget warning
    fires for a bot on the shared actors."""
    from bgrl.learn.sampling import usable_rows
    from bgrl.runtime.config import load_run_config
    seating = [{"name": "mirror", "weight": 1},
               {"name": "vs", "weight": 1, "learner_slots": 1,
                "others": [{"agent": "bot:match"}]},
               {"name": "rnd", "weight": 1, "learner_slots": 1,
                "others": [{"agent": "bot:random"}]}]
    rd = _run(tmp_path, seating, ["selfplay.play.log_others=value",
                                  'selfplay.bot_actors={"bot:match": 1}', "selfplay.slow_K=2",
                                  "selfplay.bot_inline_budget_ms=1e-9",
                                  "learner.unsampled_value_rows=true"])
    res = selfplay.run_round(rd, 0)
    assert res.exit_code == 0, res.reason
    recs = ShardReader(rd.shard_path(0)).read_all()
    s = json.loads(rd.summary_path(0).read_text())
    assert s["actor_groups"] == {"default": {"actors": 2, "k": 4},
                                 "slow:match": {"actors": 1, "k": 2}}
    by_entry = Counter(r["meta"]["seating_entry"] for r in recs)
    assert by_entry["vs"] > 0 and by_entry["rnd"] > 0 and by_entry["mirror"] > 0
    lopts = load_run_config(rd.config_json).learner.as_options("value")
    learner_q = other = 0
    for r in recs:
        m = r["meta"]
        st = r["steps"]
        role = np.asarray(st["role"])
        player = np.asarray(st["player"])
        mu = np.asarray(st["behavior_prob"], np.float64)
        n = m["num_players"]
        assert m["log_seats"] == list(range(n))
        if m["seating_entry"] == "vs":
            assert m["actor_group"] == "slow:match" and m["actor_id"] == 2
            bot_seats = [i for i, a in enumerate(m["seat_agents"]) if a == "bot:match"]
            oth = role == 1
            assert oth.any() and set(player[oth]) <= set(bot_seats)
            assert np.isnan(mu[oth]).all()
            assert np.isfinite(mu[role == 0]).all()
        else:
            assert m["actor_group"] == "default" and m["actor_id"] in (0, 1)
        u = usable_rows(r, lopts)
        if m["finished"] and not m["truncated"]:
            learner_q += u["learner"]
        other += u["other"]
    # other-seat rows are counted apart and never fill the quota
    assert s["rows_usable"] == learner_q and s["rows_other"] == other > 0
    assert set(s["perf"]["bots_by_group"]) == {"default", "slow:match"}
    assert set(s["perf"]["bots_by_group"]["slow:match"]) == {"match"}
    assert "match" not in s["perf"]["bots_by_group"]["default"]
    assert [o["bot"] for o in s["bot_budget"]] == ["bot:random"]
    evs = [json.loads(x) for x in rd.metrics_path.read_text().splitlines()]
    assert any(e.get("name") == "bot_budget" and e.get("bot") == "bot:random" for e in evs)
    assert not mp.active_children()
