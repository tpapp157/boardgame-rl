"""CPU stub of the inference server, for tests that need no real model:
uniform priors over each item's legal cells, values 0.5 / 0.0.
serve(cfg, conns, ctrl_conn, kill) -> None.

cfg (dict): streams {name: value}; die_after: int | None -- os._exit(1)
after that many 'req' messages (server-death tests); ready_delay_s;
det_streams: [[name, kind], ...] -- answer with the deterministic numpy
model of support.det_model instead of uniform priors (F9).
"""

import os
import time
from multiprocessing.connection import wait

import numpy as np

from bgrl.core import wire_ipc as w

DEFAULT_STREAMS = {"win": 0.5, "margin": 0.0}


def reply_uniform(msg, streams):
    items = []
    for rid, _model, packed in msg[3]:
        _enc, legal, _n = w.unpack_enc(packed)
        total = sum(int(np.asarray(m).sum()) for m in legal.values())
        pri = {h: np.asarray(m, bool).reshape(-1).astype(np.float32) / max(total, 1)
               for h, m in legal.items()}
        items.append((rid, w.make_out(pri, streams)))
    return w.rep(msg[2], items)


def serve(cfg, conns, ctrl_conn, kill):
    cfg = dict(cfg or {})
    streams = cfg.get("streams", DEFAULT_STREAMS)
    die_after = cfg.get("die_after")
    reply = reply_uniform
    if cfg.get("det_streams") is not None:
        from support.det_model import reply_det
        streams = [tuple(s) for s in cfg["det_streams"]]
        reply = reply_det
    time.sleep(cfg.get("ready_delay_s", 0.0))
    w.safe_send(ctrl_conn, w.ready({"models": [], "pid": os.getpid()}), kill)
    live = {c: aid for aid, c in conns.items()}
    n = 0
    while live and not kill.is_set():
        for c in wait(list(live), timeout=w.POLL_S):
            try:
                msg = c.recv()
            except w.PEER_GONE:
                live.pop(c)
                c.close()
                continue
            if w.validate(msg) != w.REQ:
                continue
            n += 1
            if die_after is not None and n > die_after:
                os._exit(1)
            try:
                w.safe_send(c, reply(msg, streams), kill)
            except Exception:                        # Killed / InfraError: peer gone
                live.pop(c, None)
    w.drain(list(live), 5.0)                         # let blocked senders finish
    try:
        ctrl_conn.send(w.bye("server", "killed" if kill.is_set() else "no actors"))
    except w.PEER_GONE:
        pass
    ctrl_conn.close()
