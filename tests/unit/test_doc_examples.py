"""Every python / json block of designing_an_encoder.md and adding_a_game.md
is taken from the file and executed here, so the examples cannot drift from
the code. A new block needs a test that calls `block(doc, start)`;
test_every_block_is_executed fails otherwise."""

import copy
import dataclasses
import json
import math
import re
import sys
import types
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

from bgrl.core import hexgrid
from bgrl.core.config import RunClocks, from_dict
from bgrl.core.game import (AuxHook, GameHooks, GameModule, StreamSpec, check_returns,
                            planning_state, settle, tie_split)
from bgrl.core.mixture import SpecEntry, draw_spec
from bgrl.core.rng import RngStreams
from bgrl.core.schema import ActionSchema, AxisSpec, HeadSpec, TensorSchema, TensorSpec
from bgrl.core.seats import seat_map
from bgrl.testing import conformance as C

DOCS = Path(__file__).resolve().parents[2] / "docs"
ENC, GAME = "designing_an_encoder.md", "adding_a_game.md"
KIT = C.KitConfig(games=8, max_seconds=30)

# {doc: {first line of the block: the test that executes it}}
EXECUTED = {
    ENC: {'TensorSpec("card_x"': "test_pair_schema",
          "seat_tensors = ": "test_seat_blocks",
          "from bgrl.core.hexgrid": "test_hex_schema",
          'TensorSpec("node_x"': "test_graph_map",
          "def legal_moves(self)": "test_several_items",
          "from bgrl.core import completable": "test_completable_options"},
    GAME: {"def draw(self)": "test_draw_late",
           "def resample_hidden(self": "test_draw_late",
           "def rank_key(state)": "test_tie_break",
           "def _step(self": "test_engine_driven_party",
           "def base_spec(": "test_named_option_curriculum",
           '{"family": "base"': "test_named_option_curriculum",
           "def potential(state)": "test_hook_examples",
           "@property\ndef game_time(self)": "test_game_clock",
           "from bgrl.core import AuxHook": "test_hook_examples",
           "hooks = GameHooks(": "test_hook_examples",
           "from bgrl.core import GameHooks": "test_module_file"},
}


def blocks(doc):
    text = (DOCS / doc).read_text(encoding="utf-8")
    return re.findall(r"^```(?:python|json)\n(.*?)^```", text, re.M | re.S)


def block(doc, start):
    hits = [b for b in blocks(doc) if b.startswith(start)]
    assert len(hits) == 1, (doc, start, len(hits))
    return hits[0]


def run(doc, start, **names):
    ns = {"np": np, **names}
    exec(compile(block(doc, start), f"{doc}: {start}", "exec"), ns)  # noqa: S102
    return ns


@pytest.mark.parametrize("doc", [ENC, GAME])
def test_every_block_is_executed(doc):
    for b in blocks(doc):
        hits = [t for s, t in EXECUTED[doc].items() if b.startswith(s)]
        assert len(hits) == 1 and hits[0] in globals(), f"{doc}: no test runs\n{b}"
    assert len(blocks(doc)) == len(EXECUTED[doc])


# ---------------------------------------------------------------------------
# designing_an_encoder.md
# ---------------------------------------------------------------------------
def schema_of(doc, start, **names):
    """Run a block of bare TensorSpec(...) / HeadSpec(...) lines; returns
    (namespace, TensorSchema, ActionSchema) built from them."""
    tensors, heads = [], []

    def rec(cls, out):
        def make(*a, **kw):
            out.append(cls(*a, **kw))
            return out[-1]
        return make

    ns = run(doc, start, TensorSpec=rec(TensorSpec, tensors), HeadSpec=rec(HeadSpec, heads),
             **names)
    axes = dict.fromkeys(d for t in tensors for d in t.shape if isinstance(d, str))
    return (ns, TensorSchema(axes=tuple(AxisSpec(a) for a in axes), tensors=tuple(tensors)),
            ActionSchema(heads=tuple(heads)))


def forward(schema, actions, item, **cfg):
    """Policy logits of a fresh reference trunk on one item."""
    torch = pytest.importorskip("torch")
    from bgrl.core.batching import collate
    from bgrl.nn.model_config import ModelConfig
    from bgrl.nn.trunk import build_reference_model
    torch.manual_seed(0)
    model = build_reference_model(schema, actions, (StreamSpec("win", "prob"),),
                                  ModelConfig(dim=16, blocks=1, heads=2, **cfg)).eval()
    with torch.no_grad():
        out = model(collate(schema, [item])[0], embeddings=True)
    return {k: v[0].numpy() for k, v in out["embeddings"].items()}, \
        {k: v[0].numpy() for k, v in out["logits"].items()}


def test_pair_schema():
    _, schema, actions = schema_of(ENC, 'TensorSpec("card_x"')
    r = np.random.default_rng(0)
    item = {"card_x": r.random((4, 12), np.float32), "flag_x": r.random((9, 20), np.float32),
            "fit": r.random((4, 9, 4), np.float32)}
    for layers in (2, 3):
        assert forward(schema, actions, item, head_layers=layers)[1]["place"].shape == (4, 9)


def test_hex_schema():
    hexes = [(r, c) for r in range(3) for c in range(4)]
    ns, schema, actions = schema_of(ENC, "from bgrl.core.hexgrid", printed_hexes=hexes, F=2)
    board = ns["BOARD"]
    assert isinstance(board, hexgrid.HexBoard)
    item = {"hex_x": board.to_array(np.ones((12, 2), np.float32)),
            "on_board": board.on_board_mask()}
    logits = forward(schema, actions, item, grid_geometry={"board": "hex"})[1]["move_to"]
    assert logits.shape == item["on_board"].shape
    assert len({int(board.flat_index()[h]) for h in range(12)}) == 12


def test_graph_map():
    ns, schema, actions = schema_of(ENC, 'TensorSpec("node_x"')
    links = ns["link_codes"](5, roads=[(0, 1), (1, 2)], seas=[(0, 1), (2, 3)])
    assert links[0, 1] == links[1, 0] == ns["ROAD"] | ns["SEA"]
    assert links[0, 2] == links[1, 3] == ns["TWO_STEPS"]
    assert links[0, 3] == 0 and not links[4].any() and not links.diagonal().any()

    r = np.random.default_rng(0)
    item = {"node_x": r.random((5, 6), np.float32), "links": links,
            "unit_x": r.random((2, 5), np.float32), "unit_at": np.array([[3], [-1]], np.int16)}
    emb, logits = forward(schema, actions, item)
    assert logits["move_to"].shape == (5,)
    # edges guide attention but do not limit it: node 4 has no link to node 0
    far = {**item, "node_x": item["node_x"].copy()}
    far["node_x"][0] += 1.0
    assert not np.allclose(emb["nodes"][4], forward(schema, actions, far)[0]["nodes"][4])


def test_boards_packed_into_one_grid_do_not_mix():
    """'(k - 1) // 2 masked cells between boards': no conv crosses the gap."""
    torch = pytest.importorskip("torch")
    from bgrl.nn.builders import GridBlock
    for k in (3, 5):
        gap = (k - 1) // 2
        for g in (gap, gap - 1):
            torch.manual_seed(0)
            net = GridBlock(8, k)
            mask = torch.ones(1, 4, 8 + g, dtype=torch.bool)
            mask[:, :, 4:4 + g] = False
            x = torch.randn(1, 4, 8 + g, 8)
            y = x.clone()
            y[:, :, :4] += torch.randn(1, 4, 4, 8)          # change the left board only
            with torch.no_grad():
                same = torch.equal(net(x, mask)[:, :, 4 + g:], net(y, mask)[:, :, 4 + g:])
            assert same == (g == gap), (k, g)


def test_several_items():
    ns = run(ENC, "def legal_moves(self)")
    found = []

    def walk(s):
        for m in ns["legal_moves"](s):
            if m == "done":
                found.append(tuple(s.picked))
            else:
                walk(types.SimpleNamespace(hand=s.hand, picked=s.picked + [m]))

    walk(types.SimpleNamespace(hand="abcde", picked=[]))
    assert sorted(found) == sorted(c for k in (1, 2, 3) for c in combinations(range(5), k))
    splits = ns["SPLITS"]
    assert len(set(splits)) == len(splits) == math.comb(4 + 3 - 1, 3 - 1) == 15
    assert all(sum(s) == 4 and min(s) >= 0 for s in splits)


def test_completable_options():
    doc = run(ENC, "from bgrl.core import completable")["State"]
    price = {"town": 3, "road": 2}

    class State(doc):
        sites, current_player, turn = (0, 1), 0, 0

        def __init__(self, money):
            self.money, self.phase, self.kind = money, "main", None

        def cost(self, kind, site):
            return price[kind] + site

        def is_terminal(self):
            return False

        def clone(self):
            return copy.copy(self)

        def apply(self, m):
            assert m in self.legal_moves()
            if self.phase == "main":
                self.phase, self.turn = ("kind", self.turn) if m == "build" else ("main", self.turn + 1)
            elif self.phase == "kind":
                self.phase, self.kind = "site", m
            else:
                self.phase, self.money = "main", self.money - self.cost(self.kind, m)

    for money, kinds in ((0, []), (1, []), (2, ["road"]), (3, ["town", "road"])):
        s = State(money)
        assert s.legal_moves() == ["pass"] + ["build"] * bool(kinds)
        if kinds:
            s.apply("build")
            assert s.legal_moves() == kinds


# ---------------------------------------------------------------------------
# a toy game for the engine examples
# ---------------------------------------------------------------------------
class Toy(RngStreams):
    """Seats in turn take 1 or 2 points, for `rounds` rounds."""
    phase = "main"
    rounds = 3

    def __init__(self, n, seed):
        super().__init__(seed)
        self.num_players, self.current_player, self.turn = n, 0, 0
        self.points, self.coins = [0] * n, [0] * n

    def is_terminal(self):
        return self.turn >= self.rounds * self.num_players

    def legal_moves(self):
        return [] if self.is_terminal() else [1, 2]

    def apply(self, move):
        self.points[self.current_player] += int(move)
        self.turn += 1
        self.current_player = self.turn % self.num_players

    def raw_outcome(self):
        return {"points": np.asarray(self.points, float)}

    def returns(self):
        return {"win": tie_split(self.points)} if self.is_terminal() else None

    def clone(self):
        return copy.deepcopy(self)


class ToyEncoder:
    schema = TensorSchema(tensors=(TensorSpec("g", (4,), role="global"),))
    actions = ActionSchema(heads=(HeadSpec("act", "fixed", (2,), source="global"),))
    encoder_version = "toy-1"

    def encode(self, s, p, view="infoset"):
        return {"g": np.array([s.turn, *np.roll(s.points, -p)], np.float32)}

    def move_to_cell(self, s, p, move):
        return 0, int(move) - 1


def toy_game(cls, **kw):
    kw = {"encoder": ToyEncoder(), "hidden_info": False, **kw}
    return GameModule(name="toy", max_seats=3, outcome="ffa", phases=("main",),
                      streams=(StreamSpec("win", "prob"),),
                      new_state=lambda spec, seed, cfg: cls(3, seed), **kw)


def test_seat_blocks():
    class Team(Toy):
        def __init__(self, n, seed):
            super().__init__(n, seed)
            self.team, self.role, self.supply = [0, 1, 0], [2, 0, 1], [3, 4, 5]

        score = property(lambda self: self.points)

    ns = run(ENC, "seat_tensors = ", MAX_SEATS=3, seat_map=seat_map)

    class Encoder(ToyEncoder):
        schema = TensorSchema(tensors=tuple(TensorSpec(n, (3, f), role="global") for n, f in
                                            (("seat_x", 2), ("ally_x", 1), ("role_x", 3))))
        seat_tensors = ns["seat_tensors"]

        def encode(self, s, p, view="infoset"):
            return ns["seat_blocks"](s, p)

    r = C.check_t24(toy_game(Team, encoder=Encoder()), KIT)
    assert r.passed and r.stats["compared"] > 0, r.details
    s = Team(3, 0)                              # rows of role_x keep their meaning
    a, b = (ns["seat_blocks"](s, p)["role_x"] for p in (0, 1))
    assert (a[:, [0, 2]] == b[:, [0, 2]]).all() and a[2, 1] == b[0, 1] == 1
    for name in ("ally_x", "role_x"):           # neither may be declared
        enc = Encoder()
        enc.seat_tensors = {name: 0}
        assert not C.check_t24(toy_game(Team, encoder=enc), KIT).passed


# ---------------------------------------------------------------------------
# adding_a_game.md
# ---------------------------------------------------------------------------
def test_draw_late():
    class Deck(Toy):
        draw = run(GAME, "def draw(self)")["draw"]
        resample_hidden = run(GAME, "def resample_hidden(self")["resample_hidden"]

        def __init__(self, n, seed):
            super().__init__(n, seed)
            self.deck = list(range(12))

        def apply(self, move):
            p = self.current_player
            super().apply(move)
            self.points[p] += self.draw() if move == 2 else 0

    s = Deck(3, 0)
    s.clone().draw()
    assert s.deck == list(range(12))
    c = s.clone()
    assert sorted(c.draw() for _ in range(12)) == s.deck and c.deck == []
    gm = toy_game(Deck, has_chance=True)
    r = C.check_t6(gm, KIT)
    assert r.passed and "WARNING" not in r.details and r.stats["stream_playouts"] > 0
    assert C.check_t2(gm, KIT).passed
    rng = np.random.default_rng(0)              # planners see different futures
    assert len({planning_state(gm, s, 0, rng).draw() for _ in range(30)}) > 3


def test_t6_passes_a_plain_clone(monkeypatch):
    """'T6 does NOT check that everything hidden was redrawn.'"""
    from bgrl.games.kuhn import KUHN2, KuhnState
    monkeypatch.setattr(KuhnState, "resample_hidden", lambda self, player, rng: self.clone())
    r = C.check_t6(KUHN2, KIT)
    assert r.passed and r.stats["encodings_compared"] > 0


def test_tie_break():
    from bgrl.eval.ratings import ranking_of
    ns = run(GAME, "def rank_key(state)")

    class Ranked(Toy):
        def returns(self):
            return ns["returns"](self) if self.is_terminal() else None

    kit = C.KitConfig(games=20, max_seconds=30)
    gm = toy_game(Ranked, hooks=GameHooks(rank_key=ns["rank_key"]))
    assert C.check_t11(gm, kit).passed
    r = C.check_t11(dataclasses.replace(gm, hooks=GameHooks()), kit)
    assert not r.passed and "T11 ties" in r.details

    s = Ranked(3, 0)
    s.turn, s.points, s.coins = 9, [5, 5, 4], [1, 0, 7]
    win = s.returns()["win"]
    assert win.tolist() == [1, 0, 0]
    check_returns(gm, s.returns(), 3)
    row = {"returns": {"win": win.tolist()}}
    assert ranking_of(row, rank_key=ns["rank_key"](s)) == [(0,), (1,), (2,)]
    assert ranking_of(row) == [(0,), (1, 2)]
    # "that party wins": an equal split with equal keys is a draw for every seat
    draw = {"win": np.full(3, 1 / 3)}
    check_returns(gm, draw, 3)
    assert ranking_of({"returns": draw}, rank_key=[(0,)] * 3) == [(0, 1, 2)]


def test_engine_driven_party():
    def party_move(state, rng):
        return int(rng.integers(1, 3))

    ns = run(GAME, "def _step(self", party_move=party_move, settle=settle)

    class Party(Toy):
        """After each round a party without a seat takes points from the leader;
        a leader above 4 points has one legal move (a forced ply)."""
        party_to_move = False
        _step, apply = ns["_step"], ns["apply"]

        def __init__(self, n, seed):
            super().__init__(n, seed)
            self.party_plies = 0

        def legal_moves(self):
            return super().legal_moves()[:1 if self.points[self.current_player] > 4 else 2]

        def _apply_raw(self, move):
            if self.party_to_move:
                i = int(np.argmax(self.points))
                self.points[i] = max(0, self.points[i] - move)
                self.party_to_move, self.party_plies = False, self.party_plies + 1
                return
            Toy.apply(self, move)
            self.party_to_move = self.turn % self.num_players == 0 and not self.is_terminal()

    Party.rounds = 6
    gm = toy_game(Party, has_chance=True, bots={"party": party_move})
    for check in ("T1", "T2", "T3"):
        r = C.run_check(gm, check, KIT)
        assert r.passed, r.details
    s, rng = Party(3, 0), np.random.default_rng(0)
    while not s.is_terminal():
        assert not s.party_to_move and len(s.legal_moves()) == 2
        s.apply(int(rng.integers(1, 3)))
    assert s.party_plies == Party.rounds - 1


def test_named_option_curriculum():
    gen = run(GAME, "def base_spec(")["base_spec"]
    entry = from_dict(SpecEntry, json.loads(block(GAME, '{"family": "base"')))
    gm = toy_game(Toy, spec_generators={"base": gen})
    rng = np.random.default_rng(0)

    def share(cycle):
        specs = [draw_spec(gm, [entry], rng, None, RunClocks(cycle=cycle))[1] for _ in range(400)]
        return np.mean([s["map"] == "large" for s in specs])

    assert share(0) == 0 and abs(share(10) - 0.5) < 0.1 and share(20) == 1
    assert gen(rng, {}, None) == {"map": "large"}       # the kit passes empty params


def test_game_clock():
    clock = run(GAME, "@property\ndef game_time(self)")["game_time"].fget
    times = [clock(types.SimpleNamespace(turn=t, actions_this_turn=k))
             for t in range(3) for k in range(6)]
    assert times[0] == 0 and times[6] == 1
    assert (np.diff(times) > 0).all()


def test_hook_examples():
    ns = run(GAME, "def potential(state)", GameHooks=GameHooks)
    phi = ns["hooks"].shaping_potential(types.SimpleNamespace(net_worth=lambda: np.array([3., 1.])))
    assert phi["margin"].tolist() == [1, -1]

    targets, masks = np.zeros((2, 9)), np.ones((2, 9))
    ns = run(GAME, "from bgrl.core import AuxHook", GameHooks=GameHooks, value=0.5,
             targets=targets, masks=masks)
    aux = ns["hooks"].aux_targets
    assert isinstance(aux["flag_owner"], AuxHook) and aux["flag_owner"].kind == "outcome"
    assert aux["flag_owner"].fn({"steps": {"player": [0, 1]}}, None) == (targets, masks)
    assert aux["my_scalar"]({}, 0) == (0.5, 1.0)

    from bgrl.core.dashdecl import DashDecl, validate
    ns = run(GAME, "hooks = GameHooks(", GameHooks=GameHooks)
    assert isinstance(validate(ns["hooks"].dash), DashDecl)


def test_module_file(monkeypatch):
    def fn(*a):
        return None

    pkg = types.ModuleType("mygame")
    pkg.engine = types.SimpleNamespace(new_state=fn)
    pkg.hooks = types.SimpleNamespace(classic_spec=fn, eval_specs=fn, turn_cap=fn,
                                      greedy_bot=fn, describe_move=fn)
    enc = types.ModuleType("mygame.encoder")
    enc.ENCODER = ToyEncoder()
    monkeypatch.setitem(sys.modules, "mygame", pkg)
    monkeypatch.setitem(sys.modules, "mygame.encoder", enc)
    gm = run(GAME, "from bgrl.core import GameHooks")["GAME"]
    assert isinstance(gm, GameModule) and gm.stream("margin").scale == 50.0
