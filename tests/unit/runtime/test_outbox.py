"""Supervisor _Outbox: the hub never blocks in send.

Both ends of a duplex Pipe send a message far larger than the pipe buffer
at the same time, as the self-play parent (work) and an actor (records)
can. With plain blocking sends on both sides this deadlocks on Windows;
with the parent's sends on an _Outbox thread the parent keeps reading and
both messages arrive."""

import multiprocessing as mp
import threading

import pytest

from bgrl.core.errors import InfraError
from bgrl.runtime.supervisor import _Outbox

BIG = b"x" * (8 << 20)        # 8 MB >> the 64 KB-ish pipe buffer


def test_simultaneous_big_sends_complete():
    parent, child = mp.Pipe(duplex=True)
    kill = threading.Event()
    got = {}

    def actor():                                  # blocking send first, then read
        child.send(("rec", BIG))
        got["actor"] = child.recv()

    t = threading.Thread(target=actor, daemon=True)
    t.start()
    ob = _Outbox(parent, kill, "test-send")
    ob.put(("work", BIG))                         # returns at once
    assert parent.poll(20), "parent never received the actor's message"
    got["parent"] = parent.recv()
    t.join(20)
    assert not t.is_alive(), "actor still blocked: the parent's send never completed"
    assert got["parent"][0] == "rec" and got["actor"][0] == "work"
    assert len(got["parent"][1]) == len(got["actor"][1]) == len(BIG)
    ob.close(5.0)
    assert not ob.thread.is_alive()


def test_order_kept_and_error_surfaced():
    parent, child = mp.Pipe(duplex=True)
    ob = _Outbox(parent, threading.Event(), "test-send")
    for i in range(50):
        ob.put(("m", i))
    assert [child.recv()[1] for _ in range(50)] == list(range(50))
    child.close()
    ob.put(("m", BIG))                            # fails in the thread (peer gone)
    ob.thread.join(10)
    assert ob.error is not None
    with pytest.raises((InfraError, Exception)):
        ob.put(("m", 1))
