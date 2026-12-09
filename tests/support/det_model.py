"""Deterministic fixed-seed numpy 'model' for driver-invariance tests (F9).

The output of one item is a pure function of (model_id, enc, legal): a
seeded random linear map of the flattened encoding, joint softmax over the
legal cells of all heads, sigmoid / tanh values. It never depends on how
items are batched, so every driver (run_sync, one actor at any K, P actors
behind a server) must produce identical records.

    forward_item(model_id, enc, legal, streams) -> (priors | None, values)
    forward_for(gm)            -> run_sync Forward (InferReply list)
    reply_det(msg, streams)    -> the server's 'rep' for one 'req'
"""

import zlib

import numpy as np

from bgrl.core import wire_ipc as w
from bgrl.core.agents import InferReply

SEED = 20261112
_W: dict = {}


def _weights(*key):
    k = tuple(zlib.crc32(x.encode()) if isinstance(x, str) else int(x) for x in key)
    if k not in _W:
        rows, d = k[-2], k[-1]
        _W[k] = np.random.default_rng([SEED, *k]).standard_normal((rows, d)) / np.sqrt(d + 1)
    return _W[k]


def _features(enc):
    parts = [np.asarray(enc[k], dtype=np.float64).reshape(-1) for k in sorted(enc)]
    return np.concatenate(parts + [np.ones(1)])


def forward_item(model_id, enc, legal, streams):
    """streams: [(name, kind)]. legal empty -> value-only (priors None)."""
    x = _features(enc)
    d = x.size
    values = {}
    for name, kind in streams:
        u = float(_weights(model_id, "v:" + name, 1, d)[0] @ x)
        values[name] = float(1.0 / (1.0 + np.exp(-u))) if kind == "prob" else float(np.tanh(u))
    if not legal:
        return None, values
    logits, masks = {}, {}
    for h in sorted(legal):
        m = np.asarray(legal[h], dtype=bool).reshape(-1)
        masks[h] = m
        logits[h] = 3.0 * (_weights(model_id, "p:" + h, m.size, d) @ x)
    top = max(float(logits[h][masks[h]].max()) for h in masks if masks[h].any())
    ex = {h: np.where(masks[h], np.exp(logits[h] - top), 0.0) for h in masks}
    z = sum(float(e.sum()) for e in ex.values())
    return {h: (e / z).astype(np.float32) for h, e in ex.items()}, values


def stream_kinds(gm):
    return [(s.name, s.kind) for s in gm.streams]


def forward_for(gm):
    streams = stream_kinds(gm)

    def forward(model_id, requests):
        out = []
        for r in requests:
            legal = {} if r.want == "value" else r.legal
            pri, vals = forward_item(model_id, r.enc, legal, streams)
            out.append(InferReply(priors=pri, values=vals))
        return out
    return forward


def reply_det(msg, streams):
    items = []
    for rid, model, packed in msg[3]:
        enc, legal, _n = w.unpack_enc(packed)
        pri, vals = forward_item(model, enc, legal, streams)
        items.append((rid, w.make_out(pri or {}, vals)))
    return w.rep(msg[2], items)
