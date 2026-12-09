"""Actor loop against a fake (uniform) server over real Pipes."""

import multiprocessing as mp
import threading

import numpy as np

from bgrl.core import wire_ipc as w
from bgrl.core.records import from_wire
from bgrl.runtime.actor import ActorConfig, actor_main, actor_process_main

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
CRASH = "fixtures.crashgoof:CRASHGOOF"
STREAMS = {"win": 0.5, "margin": 0.0}


def fake_server(conn, kill):
    """Uniform priors over each item's legal cells; stops at EOF / kill."""
    try:
        while not kill.is_set():
            if not conn.poll(0.05):
                continue
            msg = conn.recv()
            assert w.validate(msg, deep=True) == "req"
            items = []
            for rid, _model, packed in msg[3]:
                _enc, legal, n = w.unpack_enc(packed)
                assert n is not None                        # every actor item has it
                total = sum(int(np.asarray(m).sum()) for m in legal.values())
                pri = {h: np.asarray(m, bool).reshape(-1).astype(np.float32) / max(total, 1)
                       for h, m in legal.items()}
                items.append((rid, w.make_out(pri, STREAMS)))
            items.reverse()                                  # any order is allowed
            conn.send(w.rep(msg[2], items))
    except (EOFError, OSError):
        pass


def token(i, spec=None, gen="small"):
    seating = {"entry": "mirror", "agents": ["m/0", "m/0"], "learner_seats": [0, 1],
               "log_seats": [0, 1], "roles": {0: "learner", 1: "learner"}}
    return w.make_token(game_idx=i, round=4, seating=seating, seeds_key=[99, 4, i],
                        family="small", gen=gen, spec=spec)


def run_actor(game, tokens, k, tmp_path=None, chunks=1):
    """Actor in a thread; returns every supervisor-side message until 'bye'."""
    kill = threading.Event()
    srv_a, srv_b = mp.Pipe(duplex=True)
    sup_a, sup_b = mp.Pipe(duplex=True)
    cfg = ActorConfig(k=k, bootstrap_model="m/0", perf_interval_s=0.05, poll_s=0.02,
                      crash_dir=None if tmp_path is None else str(tmp_path))
    srv = threading.Thread(target=fake_server, args=(srv_b, kill), daemon=True)
    srv.start()
    res = {}
    act = threading.Thread(target=lambda: res.setdefault(
        "code", actor_main(0, game, srv_a, sup_a, kill, cfg)), daemon=True)
    act.start()
    step = -(-len(tokens) // chunks)
    for j in range(0, len(tokens), step):
        sup_b.send(w.work(tokens[j:j + step]))
    sup_b.send(w.stop())
    msgs = []
    while True:
        assert sup_b.poll(30), "actor hung"
        m = sup_b.recv()
        w.validate(m)
        msgs.append(m)
        if m[0] == "bye":
            break
    act.join(10)
    kill.set()
    srv.join(5)
    return res["code"], msgs


def records(msgs):
    return [r for m in msgs if m[0] == "rec" for r in m[1]]


def test_actor_finishes_tokens():
    code, msgs = run_actor(GOOF, [token(i) for i in range(50)], k=8)
    assert code == 0 and msgs[-1] == ("bye", 0, "stopped")
    recs = records(msgs)
    assert sorted(r["meta"]["game_idx"] for r in recs) == list(range(50))
    for r in recs:
        m = r["meta"]
        assert m["spec_family"] == "small" and m["seating_entry"] == "mirror"
        assert m["learner_seats"] == [0, 1] and m["round"] == 4 and m["gen"] == "small"
        from_wire(r)                                         # valid wire record
    assert not any(m[0] == "crash" for m in msgs)


def test_actor_refill():
    code, msgs = run_actor(GOOF, [token(i) for i in range(20)], k=4, chunks=5)
    assert code == 0
    assert len(records(msgs)) == 20
    perf = [m[1] for m in msgs if m[0] == "perf"][-1]
    assert perf["counts"]["max_in_flight"] <= 4
    assert perf["counts"]["records"] == 20


def test_actor_engine_error(tmp_path):
    toks = [token(i, spec={"num_players": 2, "n_cards": 4, **({"crash_at": 3} if i == 7 else {})})
            for i in range(12)]
    code, msgs = run_actor(CRASH, toks, k=4, tmp_path=tmp_path)
    assert code == 0
    crashes = [m[1] for m in msgs if m[0] == "crash"]
    assert len(crashes) == 1
    c = crashes[0]
    assert c["game_idx"] == 7 and c["kind"] == "engine"
    assert c["spec"]["crash_at"] == 3 and len(c["moves"]) == 4    # incl. the failing move
    assert c["seeds_key"] == [99, 4, 7] and c["crash_dump"]
    assert sorted(r["meta"]["game_idx"] for r in records(msgs)) == [i for i in range(12) if i != 7]


def test_actor_kill():
    kill = threading.Event()
    srv_a, srv_b = mp.Pipe(duplex=True)        # no server: the actor waits for a reply
    sup_a, sup_b = mp.Pipe(duplex=True)
    res = {}
    t = threading.Thread(target=lambda: res.setdefault("code", actor_main(
        0, GOOF, srv_a, sup_a, kill, ActorConfig(k=2, poll_s=0.02, bootstrap_model="m/0"))), daemon=True)
    t.start()
    sup_b.send(w.work([token(0)]))
    assert srv_b.poll(10)                      # the request arrived
    kill.set()
    # Read BEFORE joining: the exit perf message can exceed the pipe buffer
    # (PERF is process-global, so earlier in-process tests grow it) and a
    # blocking send would wait for this reader.
    msgs = []
    w.drain([sup_b], 5.0, on_message=lambda c, m: msgs.append(m))   # until the actor's EOF
    t.join(5)
    assert res["code"] == 0
    assert msgs[-1] == ("bye", 0, "killed")


def test_actor_torch_free():
    ctx = mp.get_context("spawn")
    kill = ctx.Event()
    srv_a, srv_b = ctx.Pipe(duplex=True)
    sup_a, sup_b = ctx.Pipe(duplex=True)
    p = ctx.Process(target=actor_process_main,
                    args=(0, GOOF, srv_a, sup_a, kill, ActorConfig(k=2, poll_s=0.02, bootstrap_model="m/0")),
                    daemon=True)
    p.start()
    srv_a.close()
    sup_a.close()
    local_kill = threading.Event()
    srv = threading.Thread(target=fake_server, args=(srv_b, local_kill), daemon=True)
    srv.start()
    try:
        sup_b.send(w.work([token(i) for i in range(3)]))
        sup_b.send(w.stop())
        msgs = []
        while True:
            assert sup_b.poll(60), "actor child hung"
            m = sup_b.recv()
            msgs.append(m)
            if m[0] == "bye":
                break
        p.join(10)
        assert p.exitcode == 0
        assert len(records(msgs)) == 3
        perf = [m[1] for m in msgs if m[0] == "perf"][-1]
        assert perf["modules"]["torch"] is False
    finally:
        local_kill.set()
        if p.is_alive():
            p.terminate()
            p.join(5)
