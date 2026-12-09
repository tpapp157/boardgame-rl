"""Wire messages, routing assert, kill-aware waits, drain."""

import multiprocessing as mp
import threading
import time

import numpy as np
import pytest

from bgrl.core import wire_ipc as w
from bgrl.core.errors import InfraError, Killed, SchemaError


def _out():
    return w.make_out({"bid": np.full(3, 1 / 3, np.float32)}, {"win": 0.5})


def _token(i=0):
    seating = {"entry": "mirror", "agents": ["r/0", "r/0"], "learner_seats": [0, 1],
               "log_seats": [0, 1], "roles": {0: "learner", 1: "learner"}}
    return w.make_token(game_idx=i, round=3, seating=seating, seeds_key=[123, 3, i])


def test_message_shapes():
    enc = {"x": np.zeros(4, np.float32)}
    msgs = [w.req(1, 7, [(0, "r/0", enc), (1, "r/0", enc)]),
            w.rep(7, [(0, _out()), (1, _out())]), w.err(7, "SchemaError", "bad"),
            w.work([_token(0), _token(1)]), w.stop(), w.rec([{"meta": {}}]),
            w.crash({"format": "bgrl.crash/1"}), w.perf({"games": 3}), w.idle(2),
            w.bye(2, "killed"), w.ready({"models": 1})]
    tags = [w.validate(m, deep=True) for m in msgs]
    assert tags == ["req", "rep", "err", "work", "stop", "rec", "crash", "perf", "idle",
                    "bye", "ready"]
    for bad in [("req", 1, 2), ("nope",), [], ("rep", 1, [(0,)]),
                ("req", 1, 2, [(0, "m", {"x": [1]})]), ("work", [{"game_idx": 0}]),
                ("idle", "a")]:
        with pytest.raises(SchemaError):
            w.validate(bad, deep=True)
    with pytest.raises(SchemaError):
        w.make_token(game_idx=0, round=0, seating={"entry": "x"}, seeds_key=[1])


def test_reply_routing():
    good = w.rep(5, [(0, _out()), (1, _out())])
    assert set(w.check_reply(good, 5, [1, 0])) == {0, 1}
    cases = [w.rep(6, [(0, _out()), (1, _out())]),             # wrong batch
             w.rep(5, [(0, _out())]),                           # missing
             w.rep(5, [(0, _out()), (1, _out()), (2, _out())]),  # extra
             w.rep(5, [(0, _out()), (0, _out()), (1, _out())]),  # duplicate
             ("work", [])]
    for msg in cases:
        with pytest.raises(InfraError, match="routing"):
            w.check_reply(msg, 5, [0, 1])
    with pytest.raises(InfraError, match="SchemaError"):
        w.check_reply(w.err(5, "SchemaError", "unknown model"), 5, [0])

    a, b = mp.Pipe(duplex=True)
    try:
        b.send(w.rep(9, [(3, _out())]))
        with pytest.raises(InfraError, match="routing"):
            w.recv_reply(a, 8, [3], threading.Event())
    finally:
        a.close()
        b.close()


def test_kill_during_wait():
    kill = threading.Event()
    a, b = mp.Pipe(duplex=True)
    try:
        t_set = []

        def later():
            time.sleep(0.2)
            t_set.append(time.monotonic())
            kill.set()

        threading.Thread(target=later).start()
        with pytest.raises(Killed):
            w.recv_reply(a, 1, [0], kill, poll_s=0.05)
        assert time.monotonic() - t_set[0] < 0.5
    finally:
        a.close()
        b.close()

    # peer closed without kill -> InfraError; with kill -> Killed
    for set_kill, exc in ((False, InfraError), (True, Killed)):
        kill = threading.Event()
        a, b = mp.Pipe(duplex=True)
        b.close()
        if set_kill:
            kill.set()
            with pytest.raises(Killed):
                w.safe_send(a, w.idle(0), kill)
        else:
            with pytest.raises(exc):
                w.recv(a, kill, poll_s=0.05)
            with pytest.raises(InfraError):
                w.safe_send(a, w.idle(0), kill)
        a.close()


def test_recv_timeout():
    a, b = mp.Pipe(duplex=True)
    try:
        with pytest.raises(InfraError, match="timeout"):
            w.recv(a, None, poll_s=0.02, timeout=0.1)
    finally:
        a.close()
        b.close()


def _big_sender(conn):
    conn.send(("rec", [np.zeros(20 * 1024 * 1024, np.uint8)]))
    conn.send(w.bye(0, "done"))
    conn.close()


def test_drain_unblocks_sender():
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe(duplex=True)
    p = ctx.Process(target=_big_sender, args=(child,), daemon=True)
    p.start()
    child.close()                                  # the parent drops the child end
    try:
        got = []
        stats = w.drain([parent], timeout=30.0, on_message=lambda c, m: got.append(m[0]))
        p.join(10.0)
        assert p.exitcode == 0
        assert got == ["rec", "bye"]
        assert stats == {"messages": 2, "open": 0}
    finally:
        if p.is_alive():
            p.terminate()
            p.join(5)
        parent.close()
