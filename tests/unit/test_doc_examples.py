"""Every python / json block of the documentation pages listed in PAGES is
checked here, so the examples cannot drift from the code. Each block is one
of:

  a test name   the block is executed by that test;
  QUOTE         the block is an excerpt of the mygame tutorial game: every
                code line (comments and "..." dropped) occurs in its source;
  FRAGMENT      the block is an illustration with "..." that cannot run.

A new block needs an entry; test_every_block_is_classified fails otherwise."""

import ast
import copy
import dataclasses
import importlib
import inspect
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
MYGAME = DOCS / "examples" / "mygame"
KIT = C.KitConfig(games=8, max_seconds=30)
QUOTE, FRAGMENT = "QUOTE", "FRAGMENT"

CH1, CH2, CH3, CH4 = ("guide/01_game_engine.md", "guide/02_encoder.md",
                      "guide/03_model.md", "guide/04_check_and_play.md")
HIDDEN, RANDOM, PLAYERS, RULES = ("topics/hidden_information.md",
                                  "topics/randomness_and_replay.md",
                                  "topics/players_seats_roles.md", "topics/rules_modeling.md")
MULTI, BOARDS, SYMS = ("topics/multi_part_moves.md", "topics/boards_and_maps.md",
                       "topics/symmetries.md")
LONG, AUX, CURRIC, DASH = ("topics/long_games.md", "topics/aux_heads.md",
                           "topics/curricula.md", "topics/dashboard_declarations.md")
CH5, CH7, CH8, CH9 = ("guide/05_first_run.md", "guide/07_managing_runs.md",
                      "guide/08_selfplay.md", "guide/09_learner.md")
CUSTOM = "topics/custom_models.md"
CH12, TOURN, ANALYSIS, EXTERNAL = ("guide/12_rendering_and_ui.md",
                                   "topics/tournaments_and_ratings.md",
                                   "topics/analysis_tools.md", "topics/external_agents.md")
# blocks of bare "dotted.path": value settings; each is checked against mygame
SETTINGS = [(CH8, '"selfplay.specs": ['), (CH8, '"selfplay.seating": ['),
            (CH9, '"learner.stream_weights"'), (LONG, '"learner.lam"')]

# {page: {first line(s) of the block: test name | QUOTE | FRAGMENT}}
PAGES = {
    CH1: {"def legal_moves(self):": QUOTE,
          "def returns(self):": QUOTE,
          "DEFAULT_SPEC = ": QUOTE,
          "GAME = GameModule(": "test_ch01_module",
          "def base_spec(rng, params, cfg):": QUOTE},
    CH2: {"class BasicEncoder:": "test_ch02_basic_encoder",
          "def move_to_cell(self, state, player, move):": QUOTE,
          "out = np.zeros(": QUOTE,
          'TensorSpec("hand_x"': "test_ch02_pair_head"},
    CH3: {'{"game": "mygame.game:GAME"': "test_run_file_blocks",
          "GAME = GameModule(...": FRAGMENT},
    CH4: {"import pytest": QUOTE},
    HIDDEN: {"def _draw_card(self):": QUOTE,
             "def resample_hidden(self, player, rng):": QUOTE},
    RANDOM: {"class State(RngStreams):": "test_rng_streams",
             "def resample_hidden(self, player, rng):": "test_draw_late"},
    PLAYERS: {"seat_tensors = ": "test_seat_blocks",
              "def role_of(spec, seat):": "test_role_of",
              "def rank_key(state):": "test_tie_break"},
    RULES: {"def _step(self": "test_engine_driven_party"},
    MULTI: {"def legal_moves(self)": "test_several_items",
            "from bgrl.core import completable": "test_completable_options"},
    BOARDS: {'TensorSpec("board_x"': "test_square_board",
             "from bgrl.core.hexgrid": "test_hex_schema",
             'TensorSpec("node_x"': "test_graph_map",
             'TensorSpec("card_x"': "test_pair_schema"},
    SYMS: {"from bgrl.core.policy import Symmetry": "test_symmetry_list",
           '{"game": "mygame.game:GAME"': "test_run_file_blocks"},
    CH5: {'{\n  "_doc"': "test_ch05_run_file"},
    CH7: {'{"clock": "cycle"': "test_schedule_block"},
    CH8: {'"selfplay.specs": [': "test_settings_blocks",
          '"selfplay.seating": [': "test_settings_blocks"},
    CH9: {'"learner.stream_weights"': "test_settings_blocks"},
    LONG: {"def potential(state)": "test_hook_examples",
           "@property\ndef game_time(self)": "test_game_clock",
           '"learner.lam"': "test_settings_blocks"},
    AUX: {"from bgrl.core import AuxHook": "test_hook_examples"},
    CUSTOM: {"GAME = GameModule(": FRAGMENT},
    CURRIC: {"def base_spec(": "test_named_option_curriculum",
             '{"family": "base"': "test_named_option_curriculum"},
    DASH: {"hooks = GameHooks(": "test_hook_examples",
           "def turns_by_family(ctx):": "test_dash_metric_fn",
           '"rules": {': "test_dash_fragments",
           '"fanout": {': "test_dash_fragments"},
    CH12: {"def view_json(": QUOTE,
           "def notation(": QUOTE,
           "def move_visibility(": QUOTE,
           "s = Svg(w, h)": QUOTE,
           "def move_ui(": QUOTE},
    TOURN: {'{"roots": [': "test_pool_block"},
    ANALYSIS: {"from bgrl.analysis.action_mix import": "test_analysis_calls",
               "from bgrl.analysis import infer, probe as P": "test_analysis_calls"},
    EXTERNAL: {"for line in sys.stdin:": "test_reference_agent_excerpt",
               '{"rand": {"cmd": [': "test_program_registry",
               "from bgrl.play.api import new_local_session": "test_local_session_block"},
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


@pytest.mark.parametrize("doc", sorted(PAGES))
def test_every_block_is_classified(doc):
    for b in blocks(doc):
        hits = [t for s, t in PAGES[doc].items() if b.startswith(s)]
        assert len(hits) == 1, f"{doc}: no entry (or several) for\n{b}"
        assert hits[0] in (QUOTE, FRAGMENT) or hits[0] in globals(), hits[0]
    assert len(blocks(doc)) == len(PAGES[doc])


# ---------------------------------------------------------------------------
# excerpts of mygame
# ---------------------------------------------------------------------------
def _code_lines(text):
    """Stripped code lines without comments, blank lines and '...'."""
    out = []
    for line in text.splitlines():
        line = re.sub(r"\s+#.*$", "", line).strip()
        if line and line != "..." and not line.startswith("#"):
            out.append(line)
    return out


def _source_lines():
    files = sorted((MYGAME / "mygame").glob("*.py")) + [MYGAME / "tests" / "test_mygame.py"]
    return [line for f in files for line in _code_lines(f.read_text(encoding="utf-8"))]


QUOTES = [(doc, start) for doc, entries in sorted(PAGES.items())
          for start, kind in entries.items() if kind == QUOTE]


@pytest.mark.parametrize("doc,start", QUOTES)
def test_quoted_excerpts_match_mygame(doc, start):
    source = _source_lines()
    for line in _code_lines(block(doc, start)):
        if line.startswith("def "):                 # type hints may differ
            name = line.split("(")[0] + "("
            assert any(s.startswith(name) for s in source), (doc, line)
        else:
            assert any(line in s for s in source), (doc, line)


@pytest.fixture(scope="module")
def mygame():
    """The mygame package, imported from docs/examples (no install needed)."""
    sys.path.insert(0, str(MYGAME))
    try:
        yield types.SimpleNamespace(**{m: importlib.import_module(f"mygame.{m}")
                                       for m in ("engine", "encoder", "encoder_basic",
                                                 "bots", "game")})
    finally:
        sys.path.remove(str(MYGAME))
        for name in [n for n in sys.modules if n == "mygame" or n.startswith("mygame.")]:
            del sys.modules[name]


def test_ch01_module(mygame):
    g = mygame.game
    ns = run(CH1, "GAME = GameModule(", GameModule=GameModule, GameHooks=GameHooks,
             StreamSpec=StreamSpec, engine=mygame.engine, Encoder=mygame.encoder.Encoder,
             base_spec=g.base_spec, long_spec=g.long_spec, eval_specs=g.eval_specs,
             high_bot=mygame.bots.high_bot, describe_move=g.describe_move)
    doc, real = ns["GAME"], g.GAME
    for f in dataclasses.fields(GameModule):
        if f.name not in ("encoder", "hooks"):
            assert getattr(doc, f.name) == getattr(real, f.name), f.name
    assert doc.encoder.actions == real.encoder.actions
    # chapter 12 adds the interactive hooks of mygame/ui.py
    assert doc.hooks.describe_move is real.hooks.describe_move


def test_ch02_basic_encoder(mygame):
    eb = mygame.encoder_basic
    ns = run(CH2, "class BasicEncoder:", TensorSchema=TensorSchema, TensorSpec=TensorSpec,
             AxisSpec=AxisSpec, ActionSchema=ActionSchema, HeadSpec=HeadSpec,
             G_SIZE=eb.G_SIZE, MAX_PILES=eb.MAX_PILES)
    doc, real = ns["BasicEncoder"], eb.BasicEncoder
    assert (doc.schema, doc.actions, doc.encoder_version) == \
        (real.schema, real.actions, real.encoder_version)


def test_ch02_pair_head(mygame):
    _, schema, actions = schema_of(CH2, 'TensorSpec("hand_x"', PILE_F=mygame.encoder.PILE_F)
    real = mygame.encoder.Encoder
    assert set(schema.tensors) <= set(real.schema.tensors)
    assert actions.heads[0] == real.actions.heads[real.actions.index("play")]


def test_run_file_blocks(mygame, tmp_path):
    from bgrl.runtime.config import fresh_config
    from bgrl.runtime.runfile import load_run_file
    for doc in (CH3, SYMS):
        path = tmp_path / "run.json"
        path.write_text(block(doc, '{"game": "mygame.game:GAME"'), encoding="utf-8")
        rf = load_run_file(path)
        assert rf.game == "mygame.game:GAME"
        fresh_config(mygame.game.GAME, rf.sets)          # every path and value is valid


def test_ch05_run_file():
    shown = json.loads(block(CH5, '{\n  "_doc"'))
    shipped = json.loads((MYGAME / "runs" / "mg_v1.json").read_text(encoding="utf-8"))
    assert shown == shipped


def test_schedule_block():
    from bgrl.core.config import Schedule
    s = Schedule.from_json(json.loads(block(CH7, '{"clock": "cycle"')))
    assert s(RunClocks(cycle=0)) == 1.0 and s(RunClocks(cycle=5)) == 0.75
    assert s(RunClocks(cycle=99)) == 0.5


def test_settings_blocks(mygame):
    from bgrl.runtime.config import fresh_config
    for doc, start in SETTINGS:
        sets = json.loads("{" + block(doc, start) + "}")
        fresh_config(mygame.game.GAME, [f"{k}={json.dumps(v)}" for k, v in sets.items()])


# ---------------------------------------------------------------------------
# encoder blocks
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
    _, schema, actions = schema_of(BOARDS, 'TensorSpec("card_x"')
    r = np.random.default_rng(0)
    item = {"card_x": r.random((4, 12), np.float32), "flag_x": r.random((9, 20), np.float32),
            "fit": r.random((4, 9, 4), np.float32)}
    for layers in (2, 3):
        assert forward(schema, actions, item, head_layers=layers)[1]["place"].shape == (4, 9)


def test_square_board():
    _, schema, actions = schema_of(BOARDS, 'TensorSpec("board_x"', F=3)
    item = {"board_x": np.random.default_rng(0).random((5, 6, 3), np.float32)}
    assert forward(schema, actions, item)[1]["place"].shape == (5, 6)


def test_hex_schema():
    hexes = [(r, c) for r in range(3) for c in range(4)]
    ns, schema, actions = schema_of(BOARDS, "from bgrl.core.hexgrid", printed_hexes=hexes, F=2)
    board = ns["BOARD"]
    assert isinstance(board, hexgrid.HexBoard)
    item = {"hex_x": board.to_array(np.ones((12, 2), np.float32)),
            "on_board": board.on_board_mask()}
    logits = forward(schema, actions, item, grid_geometry={"board": "hex"})[1]["move_to"]
    assert logits.shape == item["on_board"].shape
    assert len({int(board.flat_index()[h]) for h in range(12)}) == 12


def test_graph_map():
    ns, schema, actions = schema_of(BOARDS, 'TensorSpec("node_x"')
    links = ns["link_codes"](5, roads=[(0, 1), (1, 2)], seas=[(0, 1), (2, 3)])
    assert links[0, 1] == links[1, 0] == ns["ROAD"] | ns["SEA"]
    assert links[0, 2] == links[1, 3] == ns["TWO_STEPS"]
    assert links[0, 3] == 0 and not links[4].any() and not links.diagonal().any()

    r = np.random.default_rng(0)
    item = {"node_x": r.random((5, 6), np.float32), "links": links,
            "unit_x": r.random((2, 5), np.float32), "unit_at": np.array([[3], [-1]], np.int16)}
    emb, logits = forward(schema, actions, item)
    assert logits["move_to"].shape == (5,)
    # links guide attention but do not limit it: node 4 has no link to node 0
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
    ns = run(MULTI, "def legal_moves(self)")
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
    doc = run(MULTI, "from bgrl.core import completable")["State"]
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


def test_symmetry_list():
    from bgrl.core.policy import Symmetry
    marks = {}
    ns = run(SYMS, "from bgrl.core.policy import Symmetry",
             mirror_enc=lambda e: {**e, "x": e["x"][::-1]},
             mirror_cell=lambda c: (c[0], 2 - c[1]), mirror_state=marks.get)
    syms = ns["symmetries"](None, {})
    assert len(syms) == 2 and all(isinstance(s, Symmetry) for s in syms)
    ident, mirror = syms
    assert ident.cell_fn((0, 1)) == (0, 1)
    assert mirror.inv_cell_fn(mirror.cell_fn((0, 0))) == (0, 0)
    assert mirror.enc_fn({"x": [1, 2, 3]})["x"] == [3, 2, 1]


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


def test_rng_streams():
    ns = run(RANDOM, "class State(RngStreams):", RngStreams=RngStreams)
    a, b = ns["State"]({}, 7), ns["State"]({}, 7)
    assert a.rng_for("dice").integers(1 << 30) == b.rng_for("dice").integers(1 << 30)


def test_seat_blocks():
    class Team(Toy):
        def __init__(self, n, seed):
            super().__init__(n, seed)
            self.team, self.role, self.supply = [0, 1, 0], [2, 0, 1], [3, 4, 5]

        score = property(lambda self: self.points)

    ns = run(PLAYERS, "seat_tensors = ", MAX_SEATS=3, seat_map=seat_map)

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


def test_role_of():
    ns = run(PLAYERS, "def role_of(spec, seat):", GameModule=lambda *a, **kw: kw)
    gm = toy_game(Toy, role_of=ns["GAME"]["role_of"])
    assert gm.roles({"num_players": 3}) == ["side_a", "side_b", "side_b"]


def test_draw_late():
    def draw(self):
        cards = sorted(self.deck)
        card = cards[int(self.rng_for("deck").integers(len(cards)))]
        self.deck.remove(card)
        return card

    class Deck(Toy):
        resample_hidden = run(RANDOM, "def resample_hidden(self, player, rng):")["resample_hidden"]

        def __init__(self, n, seed):
            super().__init__(n, seed)
            self.deck = list(range(12))

        def apply(self, move):
            p = self.current_player
            super().apply(move)
            self.points[p] += draw(self) if move == 2 else 0

    s = Deck(3, 0)
    gm = toy_game(Deck, has_chance=True)
    r = C.check_t6(gm, KIT)
    assert r.passed and "WARNING" not in r.details and r.stats["stream_playouts"] > 0
    assert C.check_t2(gm, KIT).passed
    rng = np.random.default_rng(0)              # planners see different futures
    assert len({draw(planning_state(gm, s, 0, rng)) for _ in range(30)}) > 3


def test_t6_passes_a_plain_clone(monkeypatch):
    """'T6 does not check that everything hidden was redrawn.'"""
    from bgrl.games.kuhn import KUHN2, KuhnState
    monkeypatch.setattr(KuhnState, "resample_hidden", lambda self, player, rng: self.clone())
    r = C.check_t6(KUHN2, KIT)
    assert r.passed and r.stats["encodings_compared"] > 0


def test_tie_break():
    from bgrl.eval.ratings import ranking_of
    ns = run(PLAYERS, "def rank_key(state):")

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
    # "when that party wins": an equal split with equal keys is a draw for every seat
    draw = {"win": np.full(3, 1 / 3)}
    check_returns(gm, draw, 3)
    assert ranking_of({"returns": draw}, rank_key=[(0,)] * 3) == [(0, 1, 2)]


def test_engine_driven_party():
    def party_move(state, rng):
        return int(rng.integers(1, 3))

    ns = run(RULES, "def _step(self", party_move=party_move, settle=settle)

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


# ---------------------------------------------------------------------------
# draft material in topic stubs (rewritten in later sessions)
# ---------------------------------------------------------------------------
def test_named_option_curriculum():
    gen = run(CURRIC, "def base_spec(")["base_spec"]
    entry = from_dict(SpecEntry, json.loads(block(CURRIC, '{"family": "base"')))
    gm = toy_game(Toy, spec_generators={"base": gen})
    rng = np.random.default_rng(0)

    def share(cycle):
        specs = [draw_spec(gm, [entry], rng, None, RunClocks(cycle=cycle))[1] for _ in range(400)]
        return np.mean([s["map"] == "large" for s in specs])

    assert share(0) == 0 and abs(share(10) - 0.5) < 0.1 and share(20) == 1
    assert gen(rng, {}, None) == {"map": "large"}       # the kit passes empty params


def test_game_clock():
    clock = run(LONG, "@property\ndef game_time(self)")["game_time"].fget
    times = [clock(types.SimpleNamespace(turn=t, actions_this_turn=k))
             for t in range(3) for k in range(6)]
    assert times[0] == 0 and times[6] == 1
    assert (np.diff(times) > 0).all()


def test_hook_examples():
    ns = run(LONG, "def potential(state)", GameHooks=GameHooks)
    phi = ns["hooks"].shaping_potential(types.SimpleNamespace(net_worth=lambda: np.array([3., 1.])))
    assert phi["margin"].tolist() == [1, -1]

    targets, masks = np.zeros((2, 9)), np.ones((2, 9))
    ns = run(AUX, "from bgrl.core import AuxHook", GameHooks=GameHooks, value=0.5,
             targets=targets, masks=masks)
    aux = ns["hooks"].aux_targets
    assert isinstance(aux["flag_owner"], AuxHook) and aux["flag_owner"].kind == "outcome"
    assert aux["flag_owner"].fn({"steps": {"player": [0, 1]}}, None) == (targets, masks)
    assert aux["my_scalar"]({}, 0) == (0.5, 1.0)

    from bgrl.core.dashdecl import DashDecl, validate
    ns = run(DASH, "hooks = GameHooks(", GameHooks=GameHooks)
    assert isinstance(validate(ns["hooks"].dash), DashDecl)


def test_dash_metric_fn():
    from bgrl.core.dashdecl import DashDecl, validate
    ns = run(DASH, "def turns_by_family(ctx):")
    rows = [{"step": 10 * c, "cycle": c, "value": 20 + c, "family": f}
            for c in (1, 2) for f in ("2p", "3p")]
    ctx = types.SimpleNamespace(series=lambda key, split=None: rows)
    assert ns["turns_by_family"](ctx) == [{"family": "2p", "turns": 22},
                                          {"family": "3p", "turns": 22}]
    assert isinstance(validate(ns["DASH"]), DashDecl)


def test_dash_fragments():
    from bgrl.core.dashdecl import DashDecl, validate
    for start in ('"rules": {', '"fanout": {'):
        decl = validate(json.loads("{" + block(DASH, start) + "}"))
        assert isinstance(decl, DashDecl)


def test_pool_block():
    from bgrl.eval.ledger import PoolSpec
    spec = PoolSpec.from_dict(json.loads(block(TOURN, '{"roots": [')))
    assert spec.include == ("mg_*", "ladder*") and spec.exclude_derived


def _check_calls(src):
    """Every call of an imported function or module attribute in `src` names
    a real function and binds to its signature (the block itself needs a
    trained run, so it is not executed)."""
    tree = ast.parse(src)
    ns: dict = {}
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    exec(compile(ast.Module(imports, []), "imports", "exec"), ns)  # noqa: S102
    n_checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        if isinstance(f, ast.Name) and f.id in ns:
            fn = ns[f.id]
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ns:
            fn = getattr(ns[f.value.id], f.attr)
        else:
            continue
        inspect.signature(fn).bind(*node.args, **{k.arg: k.value for k in node.keywords})
        n_checked += 1
    return n_checked


def test_analysis_calls():
    assert _check_calls(block(ANALYSIS, "from bgrl.analysis.action_mix import")) == 4
    assert _check_calls(block(ANALYSIS, "from bgrl.analysis import infer, probe as P")) == 7


def test_reference_agent_excerpt():
    src = Path(__file__).resolve().parents[2] / "bgrl" / "play" / "reference_agent.py"
    source = _code_lines(src.read_text(encoding="utf-8"))
    for line in _code_lines(block(EXTERNAL, "for line in sys.stdin:")):
        assert any(line in s for s in source), line


def test_program_registry():
    from bgrl.play.external import registry_from
    reg = registry_from(json.loads(block(EXTERNAL, '{"rand": {"cmd": [')))
    assert reg["rand"].cmd[-1] == "bgrl/play/reference_agent.py" and reg["rand"].multi_game


def test_local_session_block(mygame, tmp_path, monkeypatch):
    monkeypatch.setenv("BGRL_RUNS", str(tmp_path))
    ns = run(EXTERNAL, "from bgrl.play.api import new_local_session")
    s, me = ns["s"], ns["me"]
    try:
        assert s.observe(me).snapshot.ply >= 1
    finally:
        s.close()
