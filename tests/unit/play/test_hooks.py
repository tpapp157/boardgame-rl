"""Resolved hooks, move refs, digests, capability check.

The game is a small Goofspiel-like stub: 2 seats, a prize deck pre-shuffled
from rng_for('deck'), sequential bids ('bid', card) as tuples (JSON turns
them into lists), prize reveals flag undo.
"""

import copy
import json
import warnings

import numpy as np
import pytest

from bgrl.core import game as G
from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.rng import RngStreams
from bgrl.play import hooks as H
from bgrl.play.types import Capabilities, LegalMoveView, PlayError
from fixtures import schemas as FX


class FakeEncoder:
    schema = FX.SCHEMA
    actions = FX.ACTIONS
    encoder_version = FX.ENCODER_VERSION

    def encode(self, state, player, view="infoset"):
        return {}

    def move_to_cell(self, state, player, move):
        return (0, 0)


N = 4


class Goof(RngStreams):
    """Mini Goofspiel: each round P0 then P1 bid a card; the higher bid wins
    the face-up prize; the next prize is revealed (flags undo)."""

    def __init__(self, spec, seed, cfg=None):
        super().__init__(seed)
        self.n = int(spec.get("n", N))
        self.num_players = 2
        self.hands = [list(range(1, self.n + 1)) for _ in range(2)]
        self.deck = self._shuffle()
        self.prize = self.deck.pop()
        self.score = [0, 0]
        self.pending = None
        self.current_player = 0
        self.turn = 0
        self.phase = "bid"
        self.last_ply_blocks_undo = False

    def _shuffle(self):
        return [int(x) for x in self.rng_for("deck").permutation(np.arange(1, self.n + 1))]

    def legal_moves(self):
        return [("bid", c) for c in self.hands[self.current_player]]

    def apply(self, move):
        kind, c = move
        if kind != "bid" or c not in self.hands[self.current_player]:
            raise EngineError(f"illegal {move!r}")
        self.hands[self.current_player].remove(c)
        self.last_ply_blocks_undo = False
        if self.current_player == 0:
            self.pending = c
            self.current_player = 1
            return
        a, b = self.pending, c
        if a > b:
            self.score[0] += self.prize
        elif b > a:
            self.score[1] += self.prize
        self.pending = None
        self.turn += 1
        self.current_player = 0
        if self.deck:
            self.prize = self._next_prize()
            self.last_ply_blocks_undo = True

    def _next_prize(self):
        return self.deck.pop()

    def is_terminal(self):
        return not self.hands[1]

    def returns(self):
        if not self.is_terminal():
            return None
        s = np.asarray(self.score, dtype=np.float64)
        return {"win": G.tie_split(s), "margin": s - s[::-1]}

    def clone(self):
        c = copy.copy(self)
        c.hands = [list(h) for h in self.hands]
        c.deck = list(self.deck)
        c.score = list(self.score)
        self._copy_streams_into(c)
        return c


class GlobalRandomGoof(Goof):
    def _shuffle(self):
        return [int(x) for x in np.random.permutation(np.arange(1, self.n + 1))]


class SharedRngGoof(Goof):
    """Draws each prize from one Generator that clone() shares."""

    def __init__(self, spec, seed, cfg=None):
        self.rng = np.random.default_rng(seed)
        super().__init__(spec, seed, cfg)

    def _shuffle(self):
        return [0] * (self.n - 1)

    def _next_prize(self):
        self.deck.pop()
        return int(self.rng.integers(1, 100))

    def clone(self):
        c = copy.copy(self)            # c.rng IS self.rng
        c.hands = [list(h) for h in self.hands]
        c.deck = list(self.deck)
        c.score = list(self.score)
        return c


class NoFlagGoof(Goof):
    def apply(self, move):
        super().apply(move)
        self.last_ply_blocks_undo = False


class SetMoveGoof(Goof):
    def legal_moves(self):
        return [frozenset({c}) for c in self.hands[self.current_player]]

    def apply(self, move):
        super().apply(("bid", next(iter(move))))


def describe(state, move, viewer=None, form="long"):
    return f"Bid {move[1]}" if form == "long" else str(move[1])


def make_gm(cls=Goof, hidden=True, **hooks):
    hooks.setdefault("describe_move", describe)
    return G.GameModule(
        name="goof", max_seats=2, outcome="ffa",
        streams=(G.StreamSpec("win", "prob"), G.StreamSpec("margin", "real")),
        phases=("bid",), hidden_info=hidden, encoder=FakeEncoder(),
        new_state=cls, hooks=G.GameHooks(**hooks))


GM = make_gm()


# ------------------------------------------------------------- defaults

def test_describe_move_required():
    with pytest.raises(ConfigError, match="describe_move"):
        H.Hooks(make_gm(describe_move=None))


def test_defaults():
    h = H.Hooks(GM)
    st = Goof({}, 1)
    m = st.legal_moves()[0]
    assert h.describe_move(st, m) == f"Bid {m[1]}"
    assert h.describe_move(st, m, 0, "short") == str(m[1])
    assert h.move_visibility(st, m) == {"seats": [0]}       # hidden -> mover
    assert H.Hooks(make_gm(hidden=False)).move_visibility(st, m) == "public"
    assert h.last_ply_blocks_undo(st) is False
    assert h.move_blocks_undo(st, m) is False
    assert h.view_json(st, 0) == {}
    assert h.prompt(st, 0) == "bid"
    assert h.text_view(st, 0, None) is None
    assert h.notation(st, m) is None and h.parse is None
    assert h.rules_text({}) is None
    assert h.spec_options() == {"presets": {"default": {}}}
    assert h.default_view({}, 0) == {}
    assert not h.has_render and h.render is None and h.render_static is None
    assert h.render_size({}, None) is None
    ui = h.move_ui(st, 0, st.legal_moves())
    assert ui == [{"anchor_paths": (), "hints": {"blocks_undo": False}}] * N
    assert h.describe_anchor(st, "x", 0) is None
    assert h.diff_events(st, m, st) == []
    assert h.queries == {} and h.macros is None and h.orientations == ()
    assert h.legal_for(st, 0) == st.legal_moves() and h.legal_for(st, 1) == []
    assert h.analyzer_extras(st, 0) == []
    assert h.anchor_of_entity is None and h.hidden_tokens(st, 0) == ()
    assert h.digest_kind(st) == "default"
    views, warns = h.legal_views(st, 0)
    assert warns == []
    assert [v.id for v in views] == [f"m{k}" for k in range(N)]
    assert all(v.notation == v.label and v.group == "bid" for v in views)
    assert views[0].move == list(st.legal_moves()[0])
    assert H.legal_index(views[2]) == 2
    assert h.compact_legal(st, 0, views) == "bid: " + ", ".join(v.label for v in views)


def test_game_hooks_used():
    gm = make_gm(
        move_visibility=lambda s, m: {"seats": [1, 0]},
        view_json=lambda s, v: {"public": {"prize": s.prize}},
        prompt=lambda s, v: "Choose",
        notation=lambda s, m: f"b{m[1]}",
        move_ui=lambda s, v, legal: [{"anchor_paths": [["hand", f"c{m[1]}"]],
                                      "hints": {"badge": "x"}} for m in legal],
        hidden_tokens=lambda s, seat: [s.prize],
        legal_for=lambda s, seat: ["x"])
    h = H.Hooks(gm)
    st = Goof({}, 1)
    m = st.legal_moves()[0]
    assert h.move_visibility(st, m) == {"seats": [0, 1]}
    assert h.view_json(st, 0) == {"public": {"prize": st.prize}}
    assert h.prompt(st, 0) == "Choose"
    views, _ = h.legal_views(st, 0)
    assert views[0].notation == f"b{m[1]}"
    assert views[0].anchor_paths == (("hand", f"c{m[1]}"),)
    assert views[0].hints == {"badge": "x", "blocks_undo": False}
    assert h.hidden_tokens(st, 1) == (str(st.prize),)
    assert h.legal_for(st, 1) == ["x"]
    bad = H.Hooks(make_gm(move_ui=lambda s, v, legal: []))
    with pytest.raises(EngineError, match="aligned"):
        bad.move_ui(st, 0, st.legal_moves())
    with pytest.raises(EngineError):
        H.Hooks(make_gm(move_visibility=lambda s, m: "secret")).move_visibility(st, m)


# ------------------------------------------------------- labels

def test_unique_labels():
    assert H.unique_labels(["a", "b", "a", "a"]) == ["a", "b", "a (2)", "a (3)"]
    assert H.unique_labels(["a (2)", "a", "a"]) == ["a (2)", "a", "a (3)"]
    assert H.unique_labels([]) == []


def test_unique_notations():
    nots, warns = H.unique_notations(["x", "y", "x", ""])
    assert nots == ["", "y", "", ""]
    assert len(warns) == 1 and "'x'" in warns[0]
    h = H.Hooks(make_gm(describe_move=lambda s, m, v, f: "Bid",
                        notation=lambda s, m: "same"))
    views, warns = h.legal_views(Goof({}, 1), 0)
    assert [v.label for v in views] == ["Bid", "Bid (2)", "Bid (3)", "Bid (4)"]
    assert all(v.notation == "" for v in views) and warns


# ------------------------------------------------------ move refs

def _lv(k, move, notation, label):
    return LegalMoveView(id=f"m{k}", move=move, notation=notation, label=label)


def test_move_ref_order():
    # m1's notation is 'm0' (id beats notation); m2's notation is the JSON
    # text of m3's move (notation beats JSON); m3's label is 'm1...' (id
    # beats prefix); JSON beats prefix (m4's label starts with '[').
    views = [_lv(0, ["bid", 1], "b1", "Bid one"),
             _lv(1, ["bid", 2], "m0", "Bid two"),
             _lv(2, ["bid", 3], '["bid",4]', "Bid three"),
             _lv(3, ["bid", 4], "b4", "m1 lookalike"),
             _lv(4, ["bid", 5], "b5", '["bid", 1] label'),
             _lv(5, ["bid", 6], "b6", "Bid six")]
    r = H.resolve_move_ref
    assert r(None, views, "m0").id == "m0"
    assert r(None, views, " m1 ").id == "m1"                # id, stripped
    assert r(None, views, "b4").id == "m3"                  # notation
    assert r(None, views, '["bid",4]').id == "m2"           # notation > JSON
    assert r(None, views, '["bid", 1]').id == "m0"          # JSON > prefix
    assert r(None, views, ("bid", 6)).id == "m5"            # non-str: move
    assert r(None, views, ["bid", 6]).id == "m5"
    assert r(None, views, "bid s").id == "m5"               # unique prefix
    assert r(None, views, "BID THREE").id == "m2"           # case-insensitive
    assert r(None, views, "m1 look").id == "m3"
    with pytest.raises(PlayError) as e:
        r(None, views, "bid")
    assert e.value.code == "ambiguous_move"
    assert e.value.details["candidates"] == ["m0", "m1", "m2", "m5"]
    for bad in ("zzz", "", "   ", ("bid", 9), 17):
        with pytest.raises(PlayError) as e:
            r(None, views, bad)
        assert e.value.code == "illegal_move"
    assert e.value.details["move_ref"] == 17


def test_move_ref_exact_label_beats_longer_prefix():
    views = [_lv(0, 1, "", "Bid 1"), _lv(1, 10, "", "Bid 10")]
    assert H.resolve_move_ref(None, views, "bid 1").id == "m0"
    assert H.resolve_move_ref(None, views, "bid 10").id == "m1"


def test_move_ref_parse_hook_and_hooks_method():
    h = H.Hooks(make_gm(parse=lambda s, t: ("bid", int(t[1:])) if t[0] == "#" else None))
    st = Goof({}, 1)
    views, _ = h.legal_views(st, 0)
    v = h.resolve_move_ref(st, views, "#3")
    assert v.move == ["bid", 3]
    assert st.legal_moves()[H.legal_index(v)] == ("bid", 3)
    assert h.resolve_move_ref(st, views, "Bid 2").move == ["bid", 2]


# ------------------------------------------------------- move JSON

def test_move_json_roundtrip():
    m = ("bid", (1, [2, np.int64(3)]), {"k": (np.float32(0.5),)})
    j = H.move_to_json(m)
    assert j == ["bid", [1, [2, 3]], {"k": [0.5]}]
    assert H.move_from_json(json.loads(json.dumps(j))) == \
        ("bid", (1, (2, 3)), {"k": (0.5,)})
    assert H.move_key(("a", 1)) == H.move_key(["a", 1])
    with pytest.raises(TypeError):
        H.move_to_json({1: 2})
    with pytest.raises(TypeError):
        H.move_to_json(frozenset({1}))


# ------------------------------------------------------------ digest

def test_default_digest():
    st = Goof({}, 3)
    d = H.digest(st)
    assert set(d) == {"legal_hash", "current_player", "phase", "turn", "terminal",
                      "returns"}
    assert d["returns"] is None and d["terminal"] is False
    assert H.digest(Goof({}, 3)) == d
    while not st.is_terminal():
        st.apply(st.legal_moves()[0])
    d = H.digest(st)
    assert d["terminal"] and set(d["returns"]) == {"margin", "win"}
    json.dumps(d)
    assert H.diff_digests({"a": 1, "b": 2}, {"a": 1, "b": 3}) == {"b": (2, 3)}


def test_state_digest_dispatch():
    class D(Goof):
        def state_digest(self):
            return {"prize": np.int64(self.prize), "hands": tuple(self.hands[0])}
    st = D({}, 3)
    assert H.digest_kind(st) == "state_digest"
    assert H.digest(st) == {"prize": st.prize, "hands": st.hands[0]}


# ------------------------------------------------- capabilities

def test_capabilities_clean_game():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        caps = H.check_capabilities(GM, {})
    assert caps == Capabilities(True, True, True, ())


def test_capabilities_global_random(request):
    # the stub shuffles with the global rng: seeded, because some draws give
    # decks the probe cannot tell apart
    state = np.random.get_state()
    request.addfinalizer(lambda: np.random.set_state(state))
    np.random.seed(0)
    # generous budget: CPU load can cut a short probe off before its verdict
    caps = H.check_capabilities(make_gm(GlobalRandomGoof), {"n": 8}, budget_s=30.0)
    assert not caps.save_load and not caps.branch and caps.normal_undo
    assert any("C-rng" in r for r in caps.reasons)


def test_capabilities_shared_rng_clone():
    caps = H.check_capabilities(make_gm(SharedRngGoof), {"n": 6})
    assert not caps.branch and not caps.save_load
    assert any("C-clone" in r and "shared rng" in r for r in caps.reasons)
    assert not any("C-rng" in r for r in caps.reasons)


def test_capabilities_no_undo_flags_hidden_info():
    with pytest.warns(H.CapabilityWarning, match="last_ply_blocks_undo"):
        caps = H.check_capabilities(make_gm(NoFlagGoof), {})
    assert caps.save_load and caps.branch and not caps.normal_undo
    assert any("normal undo" in r for r in caps.reasons)
    # a perfect-information game needs no flags
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert H.check_capabilities(make_gm(NoFlagGoof, hidden=False), {}).normal_undo


def test_capabilities_moves_not_json():
    caps = H.check_capabilities(make_gm(SetMoveGoof), {})
    assert not caps.save_load
    assert any("C-moves" in r for r in caps.reasons)


def test_capabilities_probe_failure():
    def boom(spec, seed, cfg):
        raise EngineError("cannot set up")
    caps = H.check_capabilities(make_gm(boom), {})
    assert not caps.save_load and not caps.branch
    assert "probe game failed" in caps.reasons[0]


def test_capabilities_budget_and_purity():
    state_before = np.random.get_state()[1].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("error")        # cut probe: undo check inconclusive
        caps = H.check_capabilities(GM, {"n": 13}, budget_s=0.0)
    assert caps == Capabilities()             # cut short, not failed
    assert np.array_equal(np.random.get_state()[1], state_before)
