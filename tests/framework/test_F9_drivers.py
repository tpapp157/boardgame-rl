"""F9: driver invariance. The same 30 Goofspiel work tokens played

  * in-process by core.play.run_sync,
  * by one actor at K=1 and at K=8 (actor loop in a thread, Pipes to a
    server thread),
  * by P=3 spawned actors behind a spawned server (Supervisor; slow),

all with the deterministic fixed-seed numpy model of support.det_model,
give byte-identical wire records after sorting by game_idx.
"""

import multiprocessing as mp
import threading
import time

import numpy as np
import pytest

from bgrl.core import wire_ipc as w
from bgrl.core.game import load_game
from bgrl.core.play import run_sync
from bgrl.core.records import from_wire, to_wire
from bgrl.runtime.actor import Actor, ActorConfig, actor_main
from bgrl.runtime.rundir import RunDir
from bgrl.runtime.supervisor import (ActorGroup, Crash, Record, Supervisor, SupervisorConfig,
                                     exit_code)
from support import stub_server
from support.det_model import forward_for, stream_kinds

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
N_TOKENS = 30


def seating(i, n):
    """Mixed tables: self-play mirrors, a second model id, a bot seat."""
    if i % 3 == 0:
        agents = ["m/0"] * n
        learner, logs = list(range(n)), list(range(n))
    elif i % 3 == 1:
        agents = ["m/0"] + ["m/1"] * (n - 1)
        learner, logs = [0], [0, n - 1]
    else:
        agents = ["bot:random"] + ["m/0"] * (n - 1)
        learner, logs = list(range(1, n)), list(range(1, n))
    roles = {s: ("learner" if s in learner else "other") for s in range(n)}
    return {"entry": f"e{i % 3}", "agents": agents, "learner_seats": learner,
            "log_seats": logs, "roles": roles}


def tokens():
    out = []
    for i in range(N_TOKENS):
        n = 2 + i % 2
        spec = {"num_players": n, "n_cards": 4 + i % 3}
        tok = w.make_token(game_idx=i, round=3, seating=seating(i, n), seeds_key=[11, 3, i],
                           family="mix", gen="default", spec=spec,
                           opening_plies=1 if i % 5 == 0 else 0)
        out.append(tok)
    return out


def _chunk(tag, payload):
    return tag + len(payload).to_bytes(8, "little") + payload


def canon(x):
    """Canonical bytes of a wire record: dict keys sorted, every value
    tagged with its type (arrays: dtype, shape, raw bytes). Not pickle:
    pickle's memo makes equal structures serialise differently."""
    if isinstance(x, dict):
        return _chunk(b"D", b"".join(canon(str(k)) + canon(v) for k, v in
                                     sorted(x.items(), key=lambda kv: str(kv[0]))))
    if isinstance(x, (list, tuple)):
        return _chunk(b"L", b"".join(canon(v) for v in x))
    if isinstance(x, np.ndarray):
        head = f"{x.dtype.str}{x.shape}".encode()
        return _chunk(b"A", _chunk(b"h", head) + np.ascontiguousarray(x).tobytes())
    if isinstance(x, np.generic):
        return _chunk(b"S", x.dtype.str.encode() + x.tobytes())
    return _chunk(b"P", f"{type(x).__name__}:{x!r}".encode())


def by_idx(records):
    recs = sorted(records, key=lambda r: r["meta"]["game_idx"])
    assert [r["meta"]["game_idx"] for r in recs] == list(range(N_TOKENS))
    for r in recs:
        from_wire(r)
    return recs


def first_diff(a, b, path):
    """Where two records first differ (assertion message)."""
    if isinstance(a, dict) and isinstance(b, dict):
        if sorted(map(str, a)) != sorted(map(str, b)):
            return f"{path}: keys {sorted(map(str, a))} != {sorted(map(str, b))}"
        for k in a:
            d = first_diff(a[k], b[k], f"{path}/{k}")
            if d:
                return d
        return None
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if canon(a) == canon(b) else f"{path}: {a!r:.200} != {b!r:.200}"


def assert_same(records, reference):
    got = by_idx(records)
    for g in got:                     # which actor ran a game is not game content
        g["meta"].pop("actor_id", None)
        g["meta"].pop("actor_group", None)
    assert len(got) == len(reference)
    for i, (g, r) in enumerate(zip(got, reference)):
        assert canon(g) == canon(r), first_diff(g, r, f"game {i}")


def actor_cfg(k):
    return ActorConfig(k=k, bootstrap_model="m/0", perf_interval_s=60.0, poll_s=0.02)


# ---- drivers ------------------------------------------------------------------------
def via_run_sync():
    """The actor's own game construction (token -> spec, seats, seeds,
    PlayConfig), driven by run_sync; meta completed as Actor._ship does."""
    gm = load_game(GOOF)
    act = Actor(0, GOOF, None, None, threading.Event(), actor_cfg(1))
    toks = tokens()
    act.queue.extend(toks)
    gens = []
    while (g := act._next_game()) is not None:
        gens.append(g)
    assert len(gens) == N_TOKENS
    out = []
    for tok, record in zip(toks, run_sync(gens, forward_for(gm))):
        record["meta"].update(gen=tok["gen"], pair_id=tok["pair_id"], pair_pos=tok["pair_pos"],
                              roles={str(k): v for k, v in tok["seating"]["roles"].items()},
                              round=int(tok["round"]))
        out.append(to_wire(record))
    return out


def server_cfg():
    return {"det_streams": [list(s) for s in stream_kinds(load_game(GOOF))]}


def via_actor_thread(k):
    kill = threading.Event()
    srv_a, srv_b = mp.Pipe(duplex=True)
    sup_a, sup_b = mp.Pipe(duplex=True)
    ctrl_a, ctrl_b = mp.Pipe(duplex=True)
    srv = threading.Thread(target=stub_server.serve, args=(server_cfg(), {0: srv_b}, ctrl_b, kill),
                           daemon=True)
    srv.start()
    res = {}
    act = threading.Thread(target=lambda: res.setdefault(
        "code", actor_main(0, GOOF, srv_a, sup_a, kill, actor_cfg(k))), daemon=True)
    act.start()
    sup_b.send(w.work(tokens()))
    sup_b.send(w.stop())
    recs, perf = [], None
    try:
        while True:
            assert sup_b.poll(60), "actor hung"
            m = sup_b.recv()
            if m[0] == "rec":
                recs += m[1]
            elif m[0] == "perf":
                perf = m[1]
            assert m[0] != "crash", m
            if m[0] == "bye":
                break
        act.join(10)
    finally:
        kill.set()
        srv.join(10)
    assert res["code"] == 0
    assert perf["counts"]["max_in_flight"] == k
    return recs


def via_supervisor(tmp_path, p, k):
    rd = RunDir("f9", tmp_path).create()
    sup = Supervisor(SupervisorConfig(), GOOF,
                     {"entry": "support.stub_server:serve", "cfg": server_cfg()},
                     {"default": ActorGroup(p, actor_cfg(k))}, rd)
    recs, actors = [], set()
    sup.start()
    try:
        sup.submit(tokens())
        t0 = time.monotonic()
        while len(recs) < N_TOKENS:
            assert time.monotonic() - t0 < 120, "round hung"
            for ev in sup.poll(0.25):
                assert not isinstance(ev, Crash), ev
                if isinstance(ev, Record):
                    recs.append(ev.record)
                    actors.add(ev.actor)
    finally:
        rep = sup.stop("done")
    assert exit_code(rep) == 0 and rep.failures == []
    assert len(actors) == p                       # every actor played some games
    return recs


# ---- tests ------------------------------------------------------------------------
@pytest.fixture(scope="module")
def reference():
    return by_idx(via_run_sync())


def test_reference_is_not_trivial(reference):
    assert_same(via_run_sync(), reference)                     # run_sync repeats itself
    assert len({r["meta"]["num_players"] for r in reference}) == 2
    assert len({r["moves"] for r in reference}) == N_TOKENS    # distinct games
    assert all(r["meta"]["finished"] for r in reference)
    mu = np.concatenate([r["steps"]["behavior_prob"] for r in reference])
    assert len(np.unique(np.round(mu, 4))) > 20                # not a uniform forward


@pytest.mark.parametrize("k", [1, 8])
def test_one_actor_matches_run_sync(reference, k):
    assert_same(via_actor_thread(k), reference)


@pytest.mark.slow
def test_three_actors_match_run_sync(reference, tmp_path):
    assert_same(via_supervisor(tmp_path, 3, 4), reference)
