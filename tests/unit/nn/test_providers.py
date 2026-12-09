"""The LocalInference / server provider hook: model-id prefix -> provider serving non-torch models
in-process, sharing the LRU, pins and cache policy."""

import threading
from multiprocessing import Pipe

import numpy as np
import pytest

from bgrl.core import wire_ipc as w
from bgrl.core.agents import InferRequest
from bgrl.core.errors import ConfigError, InfraError
from bgrl.nn.local import LocalInference
from bgrl.nn.server import InferenceServer
from bgrl.nn.server_config import ServerConfig


class EchoProvider:
    """Serves 'fake:<k>' ids: output = k * sum(enc['x']) per request."""

    def __init__(self):
        self.loads, self.unloads, self.batches = [], [], []

    def load(self, model_id, src, device):
        self.loads.append((model_id, src, str(device)))
        return float(model_id.split(":")[1])

    def forward(self, handle, requests):
        self.batches.append(len(requests))
        return [{"priors": {"y": np.array([handle * float(r.enc["x"].sum())], np.float32)},
                 "values": {}} for r in requests]

    def unload(self, handle):
        self.unloads.append(handle)


def _req(mid, v):
    return InferRequest(mid, {"x": np.array([v], np.float32)})


def test_provider_load_forward_evict():
    prov = EchoProvider()
    li = LocalInference("cpu", max_models=1, providers={"fake:": prov})
    assert li.knows("fake:2") and not li.knows("run/1")
    li.add_model("fake:2", "/some/src")
    out = li.forward("fake:2", [_req("fake:2", 1.0), _req("fake:2", 3.0)])
    assert [float(o["priors"]["y"][0]) for o in out] == [2.0, 6.0] and prov.batches == [2]
    assert prov.loads == [("fake:2", "/some/src", "cpu")]
    # on demand (src None: the id names the model); evicts fake:2 (max_models=1)
    li.forward("fake:3", [_req("fake:3", 1.0)])
    assert li.loaded == ["fake:3"] and prov.unloads == [2.0]
    assert prov.loads[-1] == ("fake:3", None, "cpu")
    # mixed __call__ keeps request order
    res = li([_req("fake:3", 1.0), _req("fake:5", 1.0)])
    assert [float(r["priors"]["y"][0]) for r in res] == [3.0, 5.0]
    li.remove_model("fake:5")
    assert prov.unloads[-1] == 5.0 and li.loaded == []


def test_provider_by_ref_and_errors():
    li = LocalInference("cpu", providers={"fake:": EchoProvider})      # a class: instantiated
    assert isinstance(li.provider_for("fake:1"), EchoProvider)
    assert li.provider_for("fake:1") is li.provider_for("fake:2")
    li = LocalInference("cpu", providers={"fake:": "no_such_module_xyz:P"})
    with pytest.raises(ConfigError):
        li.provider_for("fake:1")
    with pytest.raises(ConfigError):
        LocalInference("cpu", providers={"": EchoProvider()})

    class Short(EchoProvider):
        def forward(self, handle, requests):
            return []
    li = LocalInference("cpu", providers={"fake:": Short()})
    with pytest.raises(InfraError, match="replies"):
        li.forward("fake:1", [_req("fake:1", 1.0)])


def test_server_routes_provider_models():
    prov = EchoProvider()
    li = LocalInference("cpu", providers={"fake:": prov})
    a_srv, a_act = Pipe()
    kill = threading.Event()
    cfg = ServerConfig(max_batch=8, flush_ms=1.0, stats_every_s=0.0)
    srv = InferenceServer(cfg, {0: a_srv}, None, kill, inference=li)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    try:
        items = [(0, "fake:2", w.pack_enc({"x": np.array([1.0], np.float32)}, None)),
                 (1, "fake:4", w.pack_enc({"x": np.array([2.0], np.float32)}, None))]
        a_act.send(w.req(0, 1, items))
        outs = w.check_reply(w.recv(a_act, None, timeout=10.0), 1, [0, 1])
        assert float(outs[0]["priors"]["y"][0]) == 2.0
        assert float(outs[1]["priors"]["y"][0]) == 8.0
        w.validate(w.rep(1, list(outs.items())), deep=True)
        # an id no provider / resolver knows is still refused
        a_act.send(w.req(0, 2, [(0, "run/7", {})]))
        msg = w.recv(a_act, None, timeout=10.0)
        assert msg[0] == w.ERR and "unknown model" in msg[3]
    finally:
        kill.set()
        t.join(5)
    assert not t.is_alive()
