"""Supervisor with the CPU stub server (spawned processes; slow)."""

import multiprocessing as mp
import time

import pytest

from bgrl.core import wire_ipc as w
from bgrl.core.errors import InfraError, SchemaError
from bgrl.core.gamelog import from_crash_dump, read_crash_dump
from bgrl.runtime.actor import ActorConfig
from bgrl.runtime.rundir import RunDir
from bgrl.runtime.supervisor import (ActorGroup, Crash, Record, Supervisor, SupervisorConfig,
                                     exit_code)

pytestmark = pytest.mark.slow

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
CRASH = "fixtures.crashgoof:CRASHGOOF"
STUB = "support.stub_server:serve"


def token(i, spec=None):
    seating = {"entry": "mirror", "agents": ["m/0", "m/0"], "learner_seats": [0, 1],
               "log_seats": [0, 1], "roles": {0: "learner", 1: "learner"}}
    return w.make_token(game_idx=i, round=0, seating=seating, seeds_key=[7, 0, i],
                        family="small", gen="small",
                        spec=spec or {"num_players": 2, "n_cards": 4})


def make_sup(tmp_path, game=GOOF, server_cfg=None, p=2, k=4, **kw):
    rd = RunDir("r1", tmp_path).create()
    cfg = ActorConfig(k=k, bootstrap_model="m/0", poll_s=0.05, perf_interval_s=0.5)
    return Supervisor(SupervisorConfig(**kw), game, {"entry": STUB, "cfg": server_cfg or {}},
                      {"default": ActorGroup(p, cfg)}, rd), rd


def collect(sup, n, budget_s=60):
    recs, crashes = [], []
    t0 = time.monotonic()
    while len(recs) + len(crashes) < n:
        assert time.monotonic() - t0 < budget_s, "round hung"
        for ev in sup.poll(0.25):
            if isinstance(ev, Record):
                recs.append(ev.record)
            elif isinstance(ev, Crash):
                crashes.append(ev.dump)
    return recs, crashes


def test_clean_round(tmp_path):
    sup, rd = make_sup(tmp_path)
    sup.start()
    try:
        sup.submit([token(i) for i in range(40)])
        recs, crashes = collect(sup, 40)
    finally:
        rep = sup.stop("done")
    assert sorted(r["meta"]["game_idx"] for r in recs) == list(range(40)) and not crashes
    assert rep.failures == [] and set(rep.exits.values()) == {0} and rep.terminated == []
    assert rep.crashes == 0 and exit_code(rep) == 0
    assert not mp.active_children()


def test_server_death(tmp_path):
    sup, _ = make_sup(tmp_path, server_cfg={"die_after": 3})
    sup.start()
    t0 = time.monotonic()
    with pytest.raises(InfraError, match="server died"):
        sup.submit([token(i) for i in range(40)])
        collect(sup, 40)
    rep = sup.stop("server died")
    assert time.monotonic() - t0 < 30
    assert "bgrl-server" in rep.failures
    assert exit_code(rep, InfraError("x")) == 3
    assert not mp.active_children()


def test_actor_segfault(tmp_path):
    sup, _ = make_sup(tmp_path, game=CRASH, p=2, k=1)
    sup.start()
    try:
        with pytest.raises(InfraError, match="exit 9") as ei:
            sup.submit([token(i) for i in range(4)]
                       + [token(9, {"num_players": 2, "n_cards": 4, "exit_at_start": 1})])
            collect(sup, 5)
        assert ei.value.context["exitcode"] == 9
    finally:
        rep = sup.stop("actor died")
    assert any(code == 9 for code in rep.exits.values())
    assert not mp.active_children()


def test_schema_refusal_before_spawn(tmp_path):
    sup, _ = make_sup(tmp_path)
    sup.expect_schema_hash = "0" * 64
    with pytest.raises(SchemaError, match="schema_hash"):
        sup.start()
    assert sup.server is None and not sup.actors and not mp.active_children()
    assert exit_code(None, SchemaError("x")) == 2


def test_crashdump_loads_as_gamelog(tmp_path):
    sup, rd = make_sup(tmp_path, game=CRASH)
    sup.start()
    try:
        sup.submit([token(i, {"num_players": 2, "n_cards": 4, **({"crash_at": 2} if i == 3
                                                                  else {})})
                    for i in range(6)])
        recs, crashes = collect(sup, 6)
    finally:
        rep = sup.stop("done")
    assert len(recs) == 5 and len(crashes) == 1 and rep.abandoned == 1
    assert exit_code(rep) == 4 and exit_code(rep, max_abandoned=1) == 0
    path = crashes[0]["crash_dump"]
    assert path and path.startswith(str(rd.crash_dir))
    log = from_crash_dump(read_crash_dump(path))
    assert log.game == CRASH and len(log.plies) == 3        # incl. the failing move
