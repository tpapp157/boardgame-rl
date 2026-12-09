"""completable: legal_moves() keeps exactly the options that can be completed."""

import numpy as np
import pytest

from bgrl.core import completable
from bgrl.core.errors import ConfigError, EngineError
from bgrl.core.game import settle
from bgrl.core.rng import RngStreams


class Graph:
    """One turn on a random graph: move along an edge; node 0 ends the turn.
    A node without edges is a dead end. Edges may lead back (loops)."""

    num_players = 2

    def __init__(self, edges, at, settles=False):
        self.edges, self.at, self.settles = edges, at, settles
        self.turn, self.current_player, self.phase, self.applied = 0, 0, "walk", [0]

    def is_terminal(self):
        return self.at == 0

    def rules(self):
        return [] if self.is_terminal() else list(self.edges[self.at])

    def legal_moves(self):
        return self.rules()

    def apply(self, m):
        assert m in self.legal_moves()            # engines check this; the search must cope
        self.applied[0] += 1                      # shared by all clones
        self.at = m
        if self.settles:
            settle(self)

    def clone(self):
        c = type(self).__new__(type(self))
        c.__dict__.update(self.__dict__)
        return c


def variant(**kw):
    return type("V", (Graph,), {"legal_moves": completable(Graph.rules, **kw)})


def finishing(edges):
    """Brute force: the nodes from which node 0 can be reached."""
    good = {0}
    while True:
        more = {n for n, to in enumerate(edges) if n not in good and good & set(to)}
        if not more:
            return good
        good |= more


def graphs(n, loops):
    rng = np.random.default_rng(3)
    for _ in range(n):
        k = int(rng.integers(3, 9))
        yield [[]] + [sorted({int(x) for x in rng.integers(0, k if loops else i, int(rng.integers(0, 4)))
                              if loops or x < i}) for i in range(1, k)]


@pytest.mark.parametrize("loops,key", [(False, None), (False, lambda s: s.at), (True, lambda s: s.at)])
def test_same_as_brute_force(loops, key):
    cls, checked, dropped = variant(key=key), 0, 0
    for edges in graphs(300, loops):
        good = finishing(edges)
        for at in range(1, len(edges)):
            got = cls(edges, at).legal_moves()
            assert got == [m for m in edges[at] if m in good]
            checked, dropped = checked + 1, dropped + len(edges[at]) - len(got)
    assert checked > 1000 and dropped > 200


def test_with_settle_inside_apply():
    """Forced moves are played by apply(), which then raises at a dead end."""
    cls = variant()
    for edges in graphs(300, loops=False):
        good = finishing(edges)
        for at in range(1, len(edges)):
            assert cls(edges, at, settles=True).legal_moves() == [m for m in edges[at] if m in good]


def test_a_whole_game_never_gets_stuck():
    rng, cls = np.random.default_rng(0), variant()
    for edges in graphs(200, loops=False):
        s = cls(edges, len(edges) - 1)
        if not s.legal_moves():
            continue
        while not s.is_terminal():
            s.apply(s.legal_moves()[int(rng.integers(len(s.legal_moves())))])


#          0   1   2    3       4        (1 is the dead end; 4 offers it directly, 3 through 2)
EDGES = [[], [], [1], [0, 2], [1, 2, 3]]


def test_only_the_chosen_moves_are_checked():
    s = variant(only=lambda m: m == 2)(EDGES, 4)
    assert s.legal_moves() == [1, 3]              # 1 is kept unchecked, the order stays
    assert s.applied[0] == 2                      # 2, then 1
    assert s.at == 4                              # the state itself is untouched


def test_shortcut_is_asked_at_every_step():
    asked = []

    def can_finish(s):
        asked.append(s.at)
        return {1: False, 3: True}.get(s.at)      # None for 2: search on

    s = variant(can_finish=can_finish)(EDGES, 4)
    assert s.legal_moves() == [3]
    assert asked == [1, 2, 1, 3] and s.applied[0] == 4


def test_loops_need_a_key():
    loop = [[], [2], [1], [1, 0]]
    with pytest.raises(EngineError, match="lead back"):
        variant()(loop, 3).legal_moves()
    s = variant(key=lambda s: s.at)(loop, 3)
    assert s.legal_moves() == [0]
    assert variant(max_steps=50, on_limit="keep")(loop, 3).legal_moves() == [1, 0]
    # the error did not leave the search switched on
    assert s.legal_moves() == [0]


def test_bad_arguments():
    for kw in ({"on_limit": "drop"}, {"max_steps": 0}):
        with pytest.raises(ConfigError):
            completable(**kw)


class Chain(RngStreams):
    """'a' then 'x': what follows 'a' depends on `after`."""

    num_players = 2

    def __init__(self, after):
        super().__init__(5)
        self.after, self.turn, self.current_player, self.phase = after, 0, 0, "main"

    def is_terminal(self):
        return False

    @completable(done=lambda s: s.phase == "next action")
    def legal_moves(self):
        return ["a", "pass"] if self.phase == "main" else []

    def apply(self, m):
        self.phase = "stuck"
        if m == "pass" or self.after == "turn":
            self.turn += 1
        elif self.after == "player":
            self.current_player = 1
        elif self.after == "done":
            self.phase = "next action"
        elif self.after == "chance":
            self.current_player = -1
        elif self.after == "draw":
            try:
                self.rng_for("dice").integers(6)
            except Exception:  # noqa: BLE001 -- must not hide the draw from the search
                pass

    def clone(self):
        c = Chain.__new__(Chain)
        c.__dict__.update(self.__dict__)
        self._copy_streams_into(c)
        return c


@pytest.mark.parametrize("after,kept", [("nothing", False), ("turn", True), ("player", True),
                                        ("done", True), ("chance", True), ("draw", True)])
def test_where_the_chain_ends(after, kept):
    """A dead end after the chain is another decision's problem: it must stay
    visible, not be hidden by dropping this option."""
    s = Chain(after)
    assert s.legal_moves() == (["a", "pass"] if kept else ["pass"])


def test_the_search_does_not_touch_the_random_streams():
    a, b = Chain("draw"), Chain("draw")
    a.rng_for("dice").integers(6), b.rng_for("dice").integers(6)
    a.legal_moves()
    assert a.rng_for("dice").integers(1 << 30) == b.rng_for("dice").integers(1 << 30)
