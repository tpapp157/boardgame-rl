"""The game-module contract.

A game exports ONE frozen GameModule, addressed as "module:attr" and loaded
with load_game(). There are no registries and no import-time side effects,
so the module is spawn-safe. Engines implement the GameState protocol
structurally and never need to import bgrl; the helpers here (settle,
check_returns, planning_state, tie_split) are what engines and the
framework share.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

import bgrl
from bgrl.core.errors import AgentError, ConfigError, EngineError, NoLegalMovesError, SchemaError
from bgrl.core.schema import ActionSchema, TensorSchema

# ---------------------------------------------------------------------------
# reserved names
# ---------------------------------------------------------------------------
CHANCE_PHASE = "_chance"     # explicit-chance mode: chance nodes are states
CHANCE_PLAYER = -1
NUM_PLAYERS_KEY = "num_players"   # the reserved spec key
OUTCOMES = ("ffa", "teams", "coop")
STREAM_KINDS = ("prob", "real")
STREAM_LOSSES = {"prob": ("bce",), "real": ("mse", "hlgauss")}
FREE_BOTS = ("random", "greedy1", "minimax_k")   # provided by core.agents
RETURNS_ATOL = 1e-6


# ---------------------------------------------------------------------------
# streams and hooks
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StreamSpec:
    """One reward stream.

    prob: values in [0, 1], sigmoid head, BCE. real: game units / scale,
    linear or hlgauss head. lam is the per-stream GAE lambda."""

    name: str
    kind: str
    scale: float = 1.0
    loss: str | None = None
    lam: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ConfigError(f"stream name must be a non-empty str, got {self.name!r}")
        if self.kind not in STREAM_KINDS:
            raise ConfigError(f"stream {self.name!r}: kind must be one of "
                              f"{STREAM_KINDS}, got {self.kind!r}")
        loss = self.loss if self.loss is not None else STREAM_LOSSES[self.kind][0]
        if loss not in STREAM_LOSSES[self.kind]:
            raise ConfigError(f"stream {self.name!r}: loss {loss!r} invalid for kind "
                              f"{self.kind!r} (allowed {STREAM_LOSSES[self.kind]})")
        object.__setattr__(self, "loss", loss)
        if not (math.isfinite(self.scale) and self.scale > 0):
            raise ConfigError(f"stream {self.name!r}: scale must be finite and > 0")
        if not (0.0 <= self.lam <= 1.0):
            raise ConfigError(f"stream {self.name!r}: lam must be in [0, 1]")


AUX_KINDS = ("per_step", "outcome")
AUX_HOOK_FORMS = ("step", "record")


@dataclass(frozen=True)
class AuxHook:
    """A GameHooks.aux_targets entry with options (a plain callable means
    AuxHook(fn)). Part of the game contract, so it lives in bgrl.core: a
    game module may import nothing above bgrl.core (conformance T8).

    form 'step'    fn(record, step_idx) -> (target, mask), once per step.
    form 'record'  fn(record, final_state) -> (targets (T, ...), masks
                   (T, ...)), once per record; final_state is the record
                   replayed to its last state with core.records.replay_to
                   (a truncated game's last state is not terminal: check
                   record['meta']['truncated'] and mask it out).
    kind 'per_step' (default) or 'outcome' (outcome-like: kept on value rows
    only)."""
    fn: Callable
    kind: str = "per_step"
    form: str = "step"

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise ConfigError("AuxHook.fn must be callable")
        if self.kind not in AUX_KINDS:
            raise ConfigError(f"AuxHook kind {self.kind!r} not in {AUX_KINDS}")
        if self.form not in AUX_HOOK_FORMS:
            raise ConfigError(f"AuxHook form {self.form!r} not in {AUX_HOOK_FORMS}")


@dataclass(frozen=True)
class GameHooks:
    """Optional game hooks.

    Every field defaults to None (= framework default behaviour). Most are
    callables; a few are plain data (summary_splits, cycle_report_columns,
    orientations, macros, queries may be lists/dicts). Being a dataclass,
    a misspelt hook name is a TypeError at construction.

    shaping_potential(state) -> {stream: (N,)}: a dense potential Phi per
    seat, in GAME units (like returns), for some or all streams (e.g. net
    worth or the provisional score for a 'margin' stream; an estimated win
    share for 'win'). Self-play logs Phi(s_t) for the acting seat at every
    logged step (steps 'phi:<stream>') and at the last state of a
    truncated game ('phi_end'); a terminal's Phi is 0. With
    learner.k_shape > 0 (a float or a Schedule, so it can anneal to 0, or
    {stream: either}) the ADVANTAGE uses the shaped TD error delta_t + k * (gamma Phi(s_t+1) -
    Phi(s_t)) -- GAE / v-trace with the critic V + k Phi -- while value
    targets stay the true returns (the value head keeps its meaning for
    sigmoid heads, bootstraps and analysis). Unbiased at lambda = 1 (a
    state-dependent baseline); at lambda < 1 it helps while V is poor and
    biases like any critic error, hence the anneal. Phi must be cheap: it
    runs at every logged decision."""

    # pipeline
    diag_game: Any = None
    summarize_round: Any = None
    cycle_report_columns: Any = None
    summary_splits: Any = None
    crash_context: Any = None
    aux_targets: Any = None            # {name: fn | AuxHook}
    shaping_potential: Any = None      # (state) -> {stream: (N,)} game units
    rank_key: Any = None
    kingmaking_diag: Any = None
    permute_seats: Any = None          # used by conformance check T11 (seat swap)
    # interactive
    describe_move: Any = None
    move_visibility: Any = None
    view_json: Any = None
    prompt: Any = None
    text_view: Any = None
    notation: Any = None
    parse: Any = None
    rules_text: Any = None
    compact_legal: Any = None
    spec_options: Any = None
    default_view: Any = None
    render: Any = None
    render_static: Any = None
    render_size: Any = None
    move_ui: Any = None
    describe_anchor: Any = None
    diff_events: Any = None
    trace_to_events: Any = None        # (prev, move, cur, entries) -> [event dict]
    reveal_ply: Any = None             # (prev, move, cur) -> bool: reveals reveal_later
    omniscient_kinds: Any = None       # event kinds only a revealing principal sees
    queries: Any = None
    macros: Any = None
    orientations: Any = None
    legal_for: Any = None
    analyzer_extras: Any = None
    anchor_of_entity: Any = None
    hidden_tokens: Any = None
    # conformance
    fixture_states: Any = None         # () -> [(spec, seed, moves)] reaching rare phases
    # training dashboard: plain data, see core.dashdecl
    dash: Any = None                   # dict | DashDecl: panels, labels, passive, rules, ...

    def __post_init__(self) -> None:
        for name, why in UNIMPLEMENTED_HOOKS.items():
            if getattr(self, name) is not None:
                raise ConfigError(f"GameHooks.{name} is declared but not implemented by "
                                  f"bgrl yet ({why}); leave it None")


UNIMPLEMENTED_HOOKS: dict[str, str] = {
    "kingmaking_diag": "report such statistics today with diag_game(state, record) per "
                       "game and summarize_round(diags) per round",
}
"""GameHooks fields that exist in the contract but nothing consumes yet;
setting one is a ConfigError, never a silent no-op."""


@dataclass(frozen=True)
class EmptyGameConfig:
    """The GameConfig of a game with no knobs."""


# module-level defaults (not lambdas) so a GameModule's fields stay picklable
def _default_spec_generator(rng: np.random.Generator, params: dict, cfg: Any) -> dict:
    return {}


def _default_eval_specs(cfg: Any) -> dict[str, list[dict]]:
    return {"default": [{}]}


def _no_turn_cap(spec: dict) -> int | None:
    return None


# ---------------------------------------------------------------------------
# GameModule
# ---------------------------------------------------------------------------
@dataclass(frozen=True, kw_only=True, eq=False)
class GameModule:
    """Everything a game exports.

    eq=False: identity semantics (the dict fields make value hashing
    impossible, and two modules are the same game only if they are the
    same object).

    outcome 'ffa'   every seat for itself; the primary stream is kind 'prob'
                    and sums to 1 over seats (win shares, ties split).
    outcome 'coop'  every seat shares ONE result: returns() gives every seat
                    the same value on every stream. The primary stream may be
                    'prob' (team win / loss, no sum rule) or 'real' (a score).
                    Covers single-agent games (max_seats 1: solo modes,
                    puzzles) and co-operative games with open information
                    (often best modelled as one seat controlling every
                    character). Evaluation reports mean primary return per
                    entrant instead of Elo. A game with both a competitive
                    and a solo mode exports two GameModules sharing the
                    engine and encoder.
    role_of(spec, seat) -> str  optional: the game ROLE of a seat (asymmetric
                    games: 'attacker' / 'defender', fixed factions). None =
                    every seat plays the same game. Used by evaluation
                    (per-role results), self-play summaries and conformance
                    T11 (seat swaps only between seats of one role).
    decision_cap(spec) -> int | None  optional HARD bound on decisions per
                    game: exceeding it is an EngineError (the game is
                    abandoned with a crash dump), not a truncation -- a
                    safety net for engines that are provably finite.
    requires_bgrl   optional: the bgrl versions this game supports, a PEP 440
                    specifier such as ">=0.4,<0.6" (None = no check). Read
                    by check_requires_bgrl in load_game and at checkpoint
                    load; constructing the module checks only the syntax."""

    name: str
    max_seats: int
    outcome: str
    streams: tuple[StreamSpec, ...]
    phases: tuple[str, ...]
    hidden_info: bool
    encoder: Any
    new_state: Callable[[dict, int, Any], Any]
    primary_stream: str = "win"
    has_chance: bool = False
    simultaneous_phases: tuple[str, ...] = ()
    max_decisions_per_turn: int | None = None
    spec_generators: Mapping[str, Callable[[np.random.Generator, dict, Any], dict]] = \
        field(default_factory=lambda: {"default": _default_spec_generator})
    eval_specs: Callable[[Any], dict[str, list[dict]]] = _default_eval_specs
    turn_cap: Callable[[dict], int | None] = _no_turn_cap
    decision_cap: Callable[[dict], int | None] = _no_turn_cap
    role_of: Callable[[dict, int], str] | None = None
    turn_unit: str = "player_turn"
    config_cls: type = EmptyGameConfig
    defaults: Mapping[str, Any] = field(default_factory=dict)
    bots: Mapping[str, Callable] = field(default_factory=dict)
    hooks: GameHooks = field(default_factory=GameHooks)
    requires_bgrl: str | None = None

    def __post_init__(self) -> None:
        def bad(msg: str) -> ConfigError:
            return ConfigError(f"GameModule {self.name!r}: {msg}")

        if not isinstance(self.name, str) or not self.name:
            raise ConfigError(f"GameModule name must be a non-empty str, got {self.name!r}")
        if isinstance(self.max_seats, bool) or not isinstance(self.max_seats, int) \
                or self.max_seats < 1:
            raise bad(f"max_seats must be an int >= 1, got {self.max_seats!r}")
        if self.outcome not in OUTCOMES:
            raise bad(f"outcome must be one of {OUTCOMES}, got {self.outcome!r}")
        if self.outcome == "teams":
            raise NotImplementedError(
                f"GameModule {self.name!r}: outcome 'teams' is not implemented yet; "
                f"use 'ffa' or 'coop'")

        streams = tuple(self.streams)
        object.__setattr__(self, "streams", streams)
        if not streams or not all(isinstance(s, StreamSpec) for s in streams):
            raise bad("streams must be a non-empty tuple of StreamSpec")
        names = [s.name for s in streams]
        if len(set(names)) != len(names):
            raise bad(f"duplicate stream names {names}")
        if self.primary_stream not in names:
            raise bad(f"primary stream {self.primary_stream!r} not in streams {names}")
        if self.outcome == "ffa" and self.stream(self.primary_stream).kind != "prob":
            # the ffa primary sums to 1 over seats, with values in [0, 1]
            raise bad(f"the primary stream of an 'ffa' game must be kind 'prob' "
                      f"(sum over seats == 1), got {self.stream(self.primary_stream).kind!r}; "
                      f"a solo / co-operative game with a score objective is "
                      f"outcome='coop'")

        phases = tuple(self.phases)
        object.__setattr__(self, "phases", phases)
        if not phases:
            raise bad("phases must be non-empty")
        for p in phases:
            if not isinstance(p, str) or not p:
                raise bad(f"phase names must be non-empty str, got {p!r}")
            if p.startswith("_"):
                # '_chance' and every other '_'-prefixed name are reserved
                raise bad(f"phase name {p!r} is reserved (leading '_'; "
                          f"{CHANCE_PHASE!r} marks explicit chance nodes)")
        if len(set(phases)) != len(phases):
            raise bad(f"duplicate phase names {phases}")
        if len(phases) > 127:
            raise bad("at most 127 phases (phase index is int8 in records)")
        sim = tuple(self.simultaneous_phases)
        object.__setattr__(self, "simultaneous_phases", sim)
        unknown = [p for p in sim if p not in phases]
        if unknown:
            raise bad(f"simultaneous_phases {unknown} not in phases {phases}")

        if not isinstance(self.hidden_info, bool):
            raise bad("hidden_info must be a bool")
        if not isinstance(self.has_chance, bool):
            raise bad("has_chance must be a bool")
        m = self.max_decisions_per_turn
        if m is not None and (isinstance(m, bool) or not isinstance(m, int) or m < 1):
            raise bad(f"max_decisions_per_turn must be None or an int >= 1, got {m!r}")

        self._check_encoder(bad)

        if not callable(self.new_state):
            raise bad("new_state must be callable")
        gens = dict(self.spec_generators)
        if not gens:
            raise bad("spec_generators must name at least one generator")
        for k, fn in gens.items():
            if not isinstance(k, str) or not k or not callable(fn):
                raise bad(f"spec_generators[{k!r}] must map a str to a callable")
        for attr in ("eval_specs", "turn_cap", "decision_cap"):
            if not callable(getattr(self, attr)):
                raise bad(f"{attr} must be callable")
        if self.role_of is not None and not callable(self.role_of):
            raise bad("role_of must be None or callable(spec, seat) -> str")
        if not isinstance(self.turn_unit, str) or not self.turn_unit:
            raise bad("turn_unit must be a non-empty str")
        if not (isinstance(self.config_cls, type) and dataclasses.is_dataclass(self.config_cls)):
            raise bad("config_cls must be a dataclass type")
        for k in self.defaults:
            if not isinstance(k, str):
                raise bad(f"defaults keys are dotted config paths (str), got {k!r}")
        for k, fn in self.bots.items():
            if not isinstance(k, str) or not k or not callable(fn):
                raise bad(f"bots[{k!r}] must map a str to a callable")
            if k in FREE_BOTS:
                raise bad(f"bot name {k!r} is reserved for the framework's free bot")
        builder = self.defaults.get("model.builder")
        if builder is not None and (not isinstance(builder, str) or builder.count(":") != 1):
            raise bad(f"defaults['model.builder'] must be 'module:function', got {builder!r}")
        if not isinstance(self.hooks, GameHooks):
            raise bad("hooks must be a GameHooks instance")
        if self.requires_bgrl is not None:
            _bgrl_specifier(self.name, self.requires_bgrl)

    @property
    def model_builder_path(self) -> str | None:
        """'module:function' of the model this game trains: defaults
        ['model.builder'] (None = the framework default, the reference trunk).
        The ONE model seam: training, checkpoints and the conformance model
        checks all build ModelConfig.builder."""
        return self.defaults.get("model.builder")

    def _check_encoder(self, bad: Callable[[str], ConfigError]) -> None:
        enc = self.encoder
        missing = [a for a in ("schema", "actions", "encoder_version", "encode",
                               "move_to_cell") if not hasattr(enc, a)]
        if missing:
            raise bad(f"encoder lacks {missing} (required members)")
        if not isinstance(enc.schema, TensorSchema):
            raise bad("encoder.schema must be a TensorSchema")
        if not isinstance(enc.actions, ActionSchema):
            raise bad("encoder.actions must be an ActionSchema")
        if not isinstance(enc.encoder_version, str) or not enc.encoder_version:
            raise bad("encoder.encoder_version must be a non-empty str")
        try:
            enc.actions.validate_against(enc.schema)
        except SchemaError as e:
            raise bad(f"encoder actions do not match its schema: {e}") from e
        if any(h.kind == "seat" for h in enc.actions.heads) \
                and enc.actions.max_seats != self.max_seats:
            raise bad(f"seat head: actions.max_seats ({enc.actions.max_seats}) "
                      f"!= max_seats ({self.max_seats})")

    # ---- helpers -----------------------------------------------------------
    def num_players(self, spec: Mapping[str, Any]) -> int:
        """spec['num_players'] (the reserved key), default max_seats."""
        n = spec.get(NUM_PLAYERS_KEY, self.max_seats)
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) \
                or not 1 <= int(n) <= self.max_seats:
            raise ConfigError(f"game {self.name!r}: spec num_players={n!r} not an int "
                              f"in [1, {self.max_seats}]")
        return int(n)

    def roles(self, spec: Mapping[str, Any]) -> list[str] | None:
        """[role of seat 0, ..., role of seat n-1] for this spec, or None when
        the game declares no roles."""
        if self.role_of is None:
            return None
        out = []
        for s in range(self.num_players(spec)):
            r = self.role_of(dict(spec), s)
            if not isinstance(r, str) or not r:
                raise ConfigError(f"game {self.name!r}: role_of(spec, {s}) returned {r!r}, "
                                  f"not a non-empty str")
            out.append(r)
        return out

    @property
    def stream_index(self) -> dict[str, int]:
        return {s.name: i for i, s in enumerate(self.streams)}

    def stream(self, name: str) -> StreamSpec:
        for s in self.streams:
            if s.name == name:
                return s
        raise ConfigError(f"game {self.name!r}: no stream {name!r}")

    def phase_index(self, phase: str) -> int:
        """Index of `phase` (int8 in records); CHANCE_PHASE -> -1."""
        if phase == CHANCE_PHASE:
            return -1
        try:
            return self.phases.index(phase)
        except ValueError:
            raise EngineError(f"game {self.name!r}: phase {phase!r} not declared in "
                              f"{self.phases}") from None


def _bgrl_specifier(name: str, spec: Any) -> Any:
    """requires_bgrl as a packaging SpecifierSet; ConfigError if malformed."""
    # imported here: a game without requires_bgrl never needs the library
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    try:
        if not isinstance(spec, str) or not spec.strip():
            raise InvalidSpecifier("not a non-empty str")
        return SpecifierSet(spec)
    except InvalidSpecifier as e:
        raise ConfigError(f"GameModule {name!r}: requires_bgrl must be None or a PEP 440 "
                          f"specifier such as '>=0.4,<0.6', got {spec!r} ({e})") from None


def check_requires_bgrl(gm: GameModule) -> None:
    """ConfigError when the running bgrl is outside gm.requires_bgrl (None:
    no check). Compares bgrl.__version__, not the installed distribution's
    metadata, which an editable install leaves stale after a version bump.
    A pre-release counts as its release: 0.4.0rc1 satisfies '>=0.4', unless
    the specifier names a pre-release itself."""
    if getattr(gm, "requires_bgrl", None) is None:
        return
    from packaging.version import Version
    spec, have = _bgrl_specifier(gm.name, gm.requires_bgrl), Version(bgrl.__version__)
    ok = spec.contains(have, prereleases=True)
    if not ok and have.is_prerelease and not spec.prereleases:
        ok = spec.contains(have.base_version)
    if not ok:
        raise ConfigError(f"game {gm.name!r} requires bgrl {gm.requires_bgrl}, but bgrl "
                          f"{bgrl.__version__} is installed; install a matching bgrl, or a "
                          f"version of the game that supports this one",
                          context={"game": gm.name, "requires_bgrl": gm.requires_bgrl,
                                   "bgrl": bgrl.__version__})


def load_game(path: str) -> GameModule:
    """Resolve "package.module:attr" (attr may be dotted) to a GameModule and
    check its requires_bgrl (ConfigError when this bgrl is out of range).
    The path is recorded on the returned object (game_ref), so
    core.play.game_path finds it whatever the package layout."""
    if not isinstance(path, str) or path.count(":") != 1:
        raise ConfigError(f"game path must be 'module:attr', got {path!r}")
    mod_name, attr = path.split(":")
    if not mod_name or not attr:
        raise ConfigError(f"game path must be 'module:attr', got {path!r}")
    try:
        obj: Any = importlib.import_module(mod_name)
    except ImportError as e:
        raise ConfigError(f"cannot import game module {mod_name!r}: {e}") from e
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError:
            raise ConfigError(f"{mod_name!r} has no attribute {attr!r}") from None
    if not isinstance(obj, GameModule):
        raise TypeError(f"{path!r} is a {type(obj).__name__}, not a GameModule")
    check_requires_bgrl(obj)
    if getattr(obj, "game_ref", None) is None:
        object.__setattr__(obj, "game_ref", path)
    return obj


# ---------------------------------------------------------------------------
# GameState protocol
# ---------------------------------------------------------------------------
@runtime_checkable
class GameState(Protocol):
    """Structural protocol; isinstance() checks the REQUIRED members only.

    turn: an int that never decreases and counts the game's own turns
    (GameModule.turn_unit names the unit). A decision made out of turn (a
    reaction, a defender's choice) belongs to the turn that caused it: change
    current_player, not turn. Turn caps, decisions per turn, the
    "turns" sampling window and the recorded turn_id all read this number.

    Optional members (duck-typed by the framework via getattr):
      resample_hidden(player, rng) -> GameState   REQUIRED for planners when
          hidden_info or has_chance; consistent with player's infoset,
          including observed history and others' pending simultaneous
          choices, and (has_chance) with future chance re-drawn from rng.
          clone() copies the rng streams, so a resampled clone that keeps
          them shows the planner the real future. An engine built on
          core.rng.RngStreams re-draws them in one line:
              c = self.clone()
              ...                  # redraw the hidden cards from rng
              c.reseed(rng)        # future chance: every stream
              return c
      chance_outcomes() -> [(outcome, prob)] ; apply_chance(outcome)
      heuristic_value(player) -> {stream: (N,)}
      raw_outcome() -> {name: (N,)}   per-seat results in game units; the
          first entry is the score whose margins evaluation reports
      is_truncated() -> bool ; rng_for(purpose) -> Generator
      trace: list | None ; state_digest() -> dict
      last_ply_blocks_undo: bool ; move_blocks_undo(move) -> bool
      game_time: float   the game's clock in any unit, fractions allowed. It
          never decreases and depends only on the moves so far. Self-play logs
          it; learner.time_unit 'game' counts lambda and gamma in it.
    """

    num_players: int
    current_player: int
    turn: int
    phase: str

    def legal_moves(self) -> Sequence[Any]: ...

    def apply(self, move: Any) -> None: ...

    def is_terminal(self) -> bool: ...

    def returns(self) -> dict[str, np.ndarray] | None: ...

    def clone(self) -> GameState: ...


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def read_game_time(state: Any) -> float | None:
    """The state's optional game_time as a float (None: the game has none)."""
    t = getattr(state, "game_time", None)
    if t is None:
        return None
    try:
        out = float(t)
    except (TypeError, ValueError):
        raise EngineError(f"game_time must be a number, got {t!r}") from None
    if not math.isfinite(out):
        raise EngineError(f"game_time must be finite, got {out}")
    return out


def settle(state: Any, *, max_iter: int = 10_000,
           apply: Callable[[Any], None] | None = None) -> int:
    """Apply forced moves until a real decision, a chance node or a terminal.

    Engines call this at the end of new_state() and apply(), so no
    state they return has exactly one legal move. Settled plies are not
    decisions and are not in the move list; they are deterministic
    consequences of the moves that are (the engine's trace records them).
    An engine whose public apply() ends in settle(self) passes its raw
    (non-settling) apply as `apply=self._apply_raw`, so a long forced chain
    is a loop, not a recursion; default is state.apply. Returns the number
    of plies settled; EngineError after max_iter forced plies."""
    step = state.apply if apply is None else apply
    n = 0
    while not state.is_terminal() and state.current_player != CHANCE_PLAYER:
        legal = state.legal_moves()
        if len(legal) == 0:
            raise NoLegalMovesError("legal_moves() is empty at a non-terminal state",
                                    context={"phase": str(getattr(state, "phase", "")),
                                             "turn": int(getattr(state, "turn", -1))})
        if len(legal) != 1:
            break
        if n >= max_iter:
            raise EngineError(f"settle: still forced after {max_iter} plies "
                              f"(forced-move loop?)",
                              context={"max_iter": max_iter,
                                       "phase": str(getattr(state, "phase", ""))})
        step(legal[0])
        n += 1
    return n


def check_returns(gm: GameModule, returns: Any, n: int) -> None:
    """Check a terminal state's returns(); EngineError on any violation.

    Every declared stream present and no others; each (n,) and finite;
    prob streams in [0, 1]; the ffa primary stream sums to 1; a coop game
    gives every seat the same value on every stream."""
    if not isinstance(returns, Mapping):
        raise EngineError(f"returns() must be a dict of streams at a terminal, "
                          f"got {type(returns).__name__}")
    declared = [s.name for s in gm.streams]
    missing = [s for s in declared if s not in returns]
    extra = [k for k in returns if k not in declared]
    if missing or extra:
        raise EngineError(f"returns streams mismatch: missing {missing}, undeclared {extra}")
    for s in gm.streams:
        v = np.asarray(returns[s.name], dtype=np.float64)
        if v.shape != (n,):
            raise EngineError(f"returns[{s.name!r}] has shape {v.shape}, expected ({n},)")
        if not np.all(np.isfinite(v)):
            raise EngineError(f"returns[{s.name!r}] not finite: {v.tolist()}")
        if s.kind == "prob" and (v.min() < -RETURNS_ATOL or v.max() > 1 + RETURNS_ATOL):
            raise EngineError(f"returns[{s.name!r}] (prob) outside [0, 1]: {v.tolist()}")
        if s.name == gm.primary_stream and gm.outcome == "ffa" \
                and abs(float(v.sum()) - 1.0) > RETURNS_ATOL:
            raise EngineError(f"primary stream {s.name!r} of an ffa game sums to "
                              f"{float(v.sum())!r}, not 1: {v.tolist()}")
        if gm.outcome == "coop" and n > 1 and float(np.ptp(v)) > RETURNS_ATOL:
            raise EngineError(f"returns[{s.name!r}] of a coop game differ between seats "
                              f"(every seat shares one result): {v.tolist()}")


def planning_state(gm: GameModule, state: Any, player: int,
                   rng: np.random.Generator) -> Any:
    """The state a planner may search for `player`.

    hidden_info (or has_chance: clone() copies the rng, so it would
    reveal future chance) -> state.resample_hidden(player, rng), and
    AgentError if the engine lacks it; else an exact clone."""
    if gm.hidden_info or gm.has_chance:
        fn = getattr(state, "resample_hidden", None)
        if fn is None:
            why = "hidden_info" if gm.hidden_info else "has_chance"
            raise AgentError(
                f"game {gm.name!r} has {why}=True but its state has no "
                f"resample_hidden(); planners refuse to search a raw clone, "
                f"which would show them hidden information or future chance")
        return fn(player, rng)
    return state.clone()


def tie_split(scores: Any) -> np.ndarray:
    """ffa win shares: the seats with the top score split 1 equally.

    Exact equality decides ties (scores are game units; a game that wants
    a tolerance rounds before calling)."""
    s = np.asarray(scores, dtype=np.float64)
    if s.ndim != 1 or s.size == 0:
        raise EngineError(f"tie_split needs a non-empty 1-d score vector, got shape {s.shape}")
    if not np.all(np.isfinite(s)):
        raise EngineError(f"tie_split: non-finite scores {s.tolist()}")
    top = s == s.max()
    return top / top.sum()


__all__ = [
    "CHANCE_PHASE", "CHANCE_PLAYER", "NUM_PLAYERS_KEY", "OUTCOMES", "STREAM_KINDS",
    "FREE_BOTS", "StreamSpec", "AuxHook", "AUX_KINDS", "AUX_HOOK_FORMS", "GameHooks",
    "EmptyGameConfig", "GameModule",
    "check_requires_bgrl", "load_game", "GameState", "settle", "check_returns", "planning_state",
    "tie_split",
]
