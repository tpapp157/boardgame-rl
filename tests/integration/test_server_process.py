"""Inference server (slow): the server in a real spawned process (CPU), Goofspiel
checkpoint, one fake actor on a duplex Pipe."""

import multiprocessing as mp

import numpy as np
import pytest
import torch

from bgrl.core import wire_ipc as w
from bgrl.games import goofspiel as G
from bgrl.nn import checkpoint as ck
from bgrl.nn.learner import Learner
from bgrl.nn.model import build_for_game
from bgrl.nn.model_config import ModelConfig
from bgrl.nn.server import ServerConfig, server_process_main

pytestmark = pytest.mark.slow


def test_server_process_roundtrip(tmp_path):
    torch.manual_seed(0)
    L = Learner(lambda: build_for_game(G.GOOFSPIEL, ModelConfig(dim=32, blocks=1, heads=4)),
                G.SCHEMA, G.GOOFSPIEL.encoder.actions, G.GOOFSPIEL.streams)
    d = ck.save(L, tmp_path, meta_extra={"game": "bgrl.games.goofspiel:GOOFSPIEL"})
    ctx = mp.get_context("spawn")
    kill = ctx.Event()
    act, srv = ctx.Pipe(duplex=True)
    sup, srv_ctrl = ctx.Pipe(duplex=True)
    cfg = ServerConfig(device="cpu", threads=1, stats_every_s=0.0)
    spec = {"game": "bgrl.games.goofspiel:GOOFSPIEL", "models": {"m": str(d)},
            "pinned": ["m"]}
    p = ctx.Process(target=server_process_main, args=(cfg, {0: srv}, srv_ctrl, kill, spec))
    p.start()
    srv.close()
    srv_ctrl.close()
    try:
        assert sup.poll(120), "server never sent ready"
        assert sup.recv()[0] == "ready"
        items = []
        for k in range(4):
            st = G.new_state({"num_players": 3, "n_cards": 6}, k)
            enc = G.ENCODER.encode(st, st.current_player)
            _, flat = G.ENCODER.legal_cells(st, st.current_player)
            m = np.zeros(G.K_MAX, bool)
            m[flat] = True
            items.append((k, "m", w.pack_enc(enc, {"bid": m})))
        act.send(w.req(0, 1, items))
        assert act.poll(60)
        outs = w.check_reply(act.recv(), 1, range(4))
        for k, o in outs.items():
            assert abs(float(o["priors"]["bid"].sum()) - 1.0) < 1e-5
    finally:
        kill.set()
        p.join(10)
        if p.is_alive():
            p.terminate()
    assert p.exitcode == 0
