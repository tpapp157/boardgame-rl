"""'agent:<checkpoint>' slots via AgentBackend (CPU LocalInference)."""

import pytest
import torch

from bgrl.core.errors import ConfigError
from bgrl.games import goofspiel as G
from bgrl.nn import checkpoint as ck
from bgrl.nn.learner import Learner
from bgrl.nn.model import build_for_game
from bgrl.nn.model_config import ModelConfig
from bgrl.play.http import PlayServer, build_parser, main, make_server
from bgrl.play.inference import AgentBackend
from bgrl.play.manager import SessionManager
from bgrl.play.session import Session
from bgrl.play.types import Capabilities, Playback, PlayError, SessionSettings

GOOF = "bgrl.games.goofspiel:GOOFSPIEL"
SPEC = {"num_players": 2, "n_cards": 4}


@pytest.fixture
def root(tmp_path):
    for step in (1, 2):
        torch.manual_seed(step)
        lrn = Learner(lambda: build_for_game(G.GOOFSPIEL, ModelConfig(dim=16, blocks=1, heads=2)),
                      G.SCHEMA, G.GOOFSPIEL.encoder.actions, G.GOOFSPIEL.streams)
        ck.save(lrn, tmp_path / "r", step=step, meta_extra={"game": GOOF})
    return tmp_path


def _play(backend, slots, temps=()):
    st = SessionSettings(spec=SPEC, seed=3, slots=slots, temperatures=temps,
                         playback=Playback("manual", 0))
    s = Session(G.GOOFSPIEL, st, capabilities=Capabilities(), agent_factory=backend,
                forward=backend.forward)
    while True:
        snap = s.observe(s.host).snapshot
        if snap.over is not None:
            break
        s.step_agent(s.host, snap.version, n=1)
    s.close()
    return snap


def test_cpu_guard_active():
    assert not torch.cuda.is_available()


def test_agent_vs_random_completes(root):
    b = AgentBackend(G.GOOFSPIEL, root)
    snap = _play(b, ("agent:r/2", "bot:random"))
    assert snap.over.reason == "terminal"
    assert b.local.loaded == ["r/2"]
    rec = [sl for sl in snap.slots if sl.controller_kind == "agent"]
    assert rec and rec[0].label == "agent:r/2"


def test_two_seats_one_checkpoint_load_once_and_latest_resolves(root):
    b = AgentBackend(G.GOOFSPIEL, root)
    snap = _play(b, ("agent:r/latest", "agent:r/2"), temps=(0.0, 1.0))
    assert snap.over is not None and b.loads == 1 and b.local.loaded == ["r/2"]


def test_listing_and_refusals(root):
    b = AgentBackend(G.GOOFSPIEL, root)
    ids = [a["id"] for a in b.listing()]
    assert ids == ["agent:r/2", "agent:r/1"]
    for bad in ("nope/1", "r/9", "bot:random"):
        with pytest.raises(PlayError):
            b(bad)
    other = AgentBackend(G.GOOFSPIEL_PTR, root)          # another encoder: refused
    assert other.listing() == []
    with pytest.raises(PlayError, match="schema_hash"):
        other("r/2")


def test_meta_lists_agents_and_create_accepts_only_listed(root):
    b = AgentBackend(G.GOOFSPIEL, root)
    mgr = SessionManager(G.GOOFSPIEL, runs_root=root, reaper_interval_s=None, resume=False,
                         agent_factory=b, forward=b.forward)
    with PlayServer(mgr, agents=b.listing) as srv:
        assert [a["id"] for a in srv.meta()["controllers"]["agents"]] == \
            ["agent:r/2", "agent:r/1"]
        srv.check_controllers(SessionSettings(slots=("agent:r/2", "external:human")))
        with pytest.raises(PlayError):
            srv.check_controllers(SessionSettings(slots=("agent:r/latest", "external:human")))


# ---------------------------------------------------------------- bgrl-serve --per-run, --agents
def _serve_args(root, *extra):
    return ["--game", GOOF, "--runs-root", str(root), *extra]


def _listed(root, *extra):
    srv = make_server(build_parser().parse_args(_serve_args(root, *extra)))
    try:
        return [a["id"] for a in srv.meta()["controllers"]["agents"]], srv
    finally:
        srv.manager.shutdown()


def test_serve_per_run_and_pinned_agents(root):
    assert _listed(root)[0] == ["agent:r/2", "agent:r/1"]                  # default: newest first
    assert _listed(root, "--per-run", "1")[0] == ["agent:r/2"]
    # pinned: on top, in the given order, even outside per-run, listed once
    ids, srv = _listed(root, "--per-run", "1", "--agents", "r/1, agent:r/1")
    assert ids == ["agent:r/1", "agent:r/2"]
    assert srv.meta()["controllers"]["agents"][0]["title"].endswith("pinned)")
    srv.check_controllers(SessionSettings(slots=("agent:r/1", "external:human")))
    assert srv.agent_ids() == {"agent:r/1", "agent:r/2"}                    # /diagnostics models
    assert _listed(root, "--per-run", "0", "--agents", "r/latest")[0] == ["agent:r/2"]


@pytest.mark.parametrize("extra,text", [
    (("--agents", "r/1,r/9"), "r/9"), (("--agents", "nope/1"), "nope"),
    (("--agents", "bot:random"), "not a checkpoint"), (("--per-run", "-1"), "per_run")])
def test_serve_refuses_to_start_on_a_bad_flag(root, capsys, extra, text):
    with pytest.raises(SystemExit) as e:
        main(_serve_args(root, *extra))
    assert e.value.code != 0 and text in capsys.readouterr().err


def test_pinned_agent_of_another_encoder_is_refused(root):
    with pytest.raises(ConfigError, match="schema_hash"):
        AgentBackend(G.GOOFSPIEL_PTR, root, pinned=["r/1"])
