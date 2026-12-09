"""InferenceServer loop: a threaded harness on
the CPU: server in a thread, fake actors on duplex Pipes."""

import multiprocessing as mp
import sys
import threading
import time
import traceback

import numpy as np
import pytest
import torch

from bgrl.core import wire_ipc as w
from bgrl.core.errors import InfraError
from bgrl.nn.local import LocalInference
from bgrl.nn.server import Batcher, ServerConfig, check_routing, serve
from bgrl.nn.wrap import PolicyValue
from fixtures.tinynet import ACTIONS, SCHEMA, STREAMS, build_tiny, make_items

CFG = ServerConfig(device="cpu", flush_ms=1.0, stats_every_s=0.0, max_batch=8)


def tiny_pv(seed):
    torch.manual_seed(seed)
    return PolicyValue(build_tiny(SCHEMA, ACTIONS, STREAMS, {}), ACTIONS, STREAMS)


class Harness:
    def __init__(self, n_actors=2, cfg=CFG, models=None):
        self.kill = threading.Event()
        self.actor_ends, srv_ends = {}, {}
        for i in range(n_actors):
            a, b = mp.Pipe(duplex=True)
            self.actor_ends[i], srv_ends[i] = a, b
        self.ctrl, srv_ctrl = mp.Pipe(duplex=True)
        self.models = models or {"a": tiny_pv(0), "b": tiny_pv(1)}
        self.result = {}

        def run():
            self.result["stats"] = serve(cfg, srv_ends, srv_ctrl, self.kill,
                                         models=self.models, pinned=["a"], schema=SCHEMA)
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        assert self.ctrl.poll(20)
        msg = self.ctrl.recv()
        assert msg[0] == "ready" and sorted(msg[1]["models"]) == ["a", "b"]

    def stop(self):
        self.kill.set()
        # read ctrl while joining, as the supervisor does: the server's final
        # 'perf' can exceed the pipe buffer (PERF is process-global)
        deadline = time.monotonic() + 5
        while self.thread.is_alive() and time.monotonic() < deadline:
            try:
                if self.ctrl.poll(0.05):
                    self.ctrl.recv()
            except (EOFError, OSError):
                # the server closed its end while the thread is still exiting:
                # wait for the thread, not only for the pipe
                self.thread.join(max(0.0, deadline - time.monotonic()))
                break
            self.thread.join(0.01)
        if self.thread.is_alive():
            frame = sys._current_frames().get(self.thread.ident)
            where = "".join(traceback.format_stack(frame)) if frame else "(no frame)"
            pytest.fail(f"server thread still running after kill; it is at:\n{where}")


def items_for(models, n, seed):
    its, legal = make_items(n, seed)
    return [(100 + i, models[i % len(models)], w.pack_enc(it, lg))
            for i, (it, lg) in enumerate(zip(its, legal))], its, legal


# ---------------------------------------------------------------------------
def test_batcher_size_age_and_oldest_first():
    b = Batcher(max_batch=3, flush_ns=1000)
    b.add("x", 1, now_ns=0)
    assert b.ready(500) is None and b.next_deadline() == 1000
    assert b.ready(1000) == "x"                               # by age
    b.add("y", 2, 100)
    b.add("y", 3, 101)
    b.add("y", 4, 102)
    assert b.ready(200) == "y"                                # by size (x not aged)
    assert b.ready(5000) == "x"                               # both ready: oldest head
    assert [i for _, i in b.take("x")] == [1]
    for k in range(10):                                       # a flooding model
        b.add("y", 10 + k, 300 + k)
    b.add("z", 99, 250)
    assert b.ready(2000) == "y"                               # y head (100) older than z
    b.take("y")
    assert b.ready(2000) == "z"                               # z (250) older than y's next (300)
    assert len(b.take("y")) == 3                              # max_batch per take
    assert b.drop(lambda it: 10 <= it < 99) == 7 and len(b) == 1


def test_check_routing():
    check_routing(5, [1, 2], {2: {}, 1: {}})
    with pytest.raises(InfraError, match="routing"):
        check_routing(5, [1, 2], {1: {}, 3: {}})
    with pytest.raises(InfraError, match="routing"):
        check_routing(5, [1, 2], {1: {}})


def test_every_request_answered_once_and_routed():
    h = Harness()
    li = LocalInference(schema=SCHEMA)
    li.add_model("a", h.models["a"])
    li.add_model("b", h.models["b"])
    try:
        sent = {}
        for actor in (0, 1):
            for bid in range(3):
                items, _, _ = items_for(["a", "b"], 5, seed=actor * 10 + bid)
                sent[(actor, bid)] = items
                h.actor_ends[actor].send(w.req(actor, bid, items))
        for actor in (0, 1):
            got = {}
            for _ in range(3):
                assert h.actor_ends[actor].poll(10)
                msg = h.actor_ends[actor].recv()
                assert w.validate(msg, deep=True) == "rep"
                got[msg[1]] = msg
            assert sorted(got) == [0, 1, 2]
            for bid, msg in got.items():
                items = sent[(actor, bid)]
                outs = w.check_reply(msg, bid, [r for r, _, _ in items])
                for req_id, mid, packed in items:
                    enc, legal, _n = w.unpack_enc(packed)
                    from bgrl.core.agents import InferRequest
                    exp = li.forward(mid, [InferRequest(mid, enc, legal)])[0]
                    for hd, p in exp["priors"].items():
                        np.testing.assert_allclose(outs[req_id]["priors"][hd], p, atol=1e-6)
                    assert outs[req_id]["values"]["win"] == pytest.approx(
                        exp["values"]["win"], abs=1e-6)
            assert not h.actor_ends[actor].poll(0.05)          # exactly once
        # value-only items (no legal keys) and an empty req
        its, _ = make_items(2, 7)
        h.actor_ends[0].send(w.req(0, 9, [(1, "a", w.pack_enc(its[0], None))]))
        msg = h.actor_ends[0].recv()
        assert msg[2][0][1]["priors"] == {} and "win" in msg[2][0][1]["values"]
        h.actor_ends[1].send(w.req(1, 10, []))
        assert h.actor_ends[1].recv() == ("rep", 10, [])
    finally:
        h.stop()
    assert h.result["stats"]["reps"] == 8 and h.result["stats"]["errs"] == 0


def test_errors_ctrl_and_dead_actor():
    h = Harness(n_actors=2)
    try:
        items, _, _ = items_for(["nope"], 2, 1)
        h.actor_ends[0].send(w.req(0, 1, items))
        msg = h.actor_ends[0].recv()
        assert msg[0] == "err" and msg[1] == 1 and msg[2] == "SchemaError"
        h.actor_ends[0].send(("junk",))
        assert h.actor_ends[0].recv()[0] == "err"
        # ctrl: stats and unload
        h.ctrl.send(("stats",))
        st = h.ctrl.recv()
        assert st[0] == "perf" and st[1]["errs"] == 2
        h.ctrl.send(("unload", "b"))
        assert h.ctrl.recv() == ("unloaded", "b")
        # an actor that disappears does not stop the server
        h.actor_ends[1].close()
        items, _, _ = items_for(["a"], 3, 2)
        h.actor_ends[0].send(w.req(0, 2, items))
        assert h.actor_ends[0].recv()[0] == "rep"
    finally:
        h.stop()
    assert h.result["stats"]["actors_gone"] == 1


def test_kill_exits_fast_with_pending():
    cfg = ServerConfig(device="cpu", flush_ms=60_000.0, max_batch=10_000, stats_every_s=0.0,
                       drain_s=0.2)
    h = Harness(cfg=cfg)
    items, _, _ = items_for(["a"], 4, 3)
    h.actor_ends[0].send(w.req(0, 1, items))                   # never flushes
    time.sleep(0.1)
    t0 = time.monotonic()
    h.stop()
    # "fast" = no hang on the pending, never-flushed batch; 3 s leaves room
    # for a loaded machine (1.0 s is too tight when every core is busy)
    assert time.monotonic() - t0 < 3.0
    assert h.result["stats"]["pending"] == 1
    with pytest.raises((EOFError, OSError)):              # server closed its end
        h.actor_ends[0].recv()
