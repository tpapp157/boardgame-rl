"""Resolved interactive hooks, move refs, digests and the capability check.

Hooks(gm) wraps a GameModule's GameHooks so callers never test for None:
every interactive hook is a method that applies the game's hook if given and
the framework default otherwise. describe_move is REQUIRED (ConfigError).
State-side hooks (last_ply_blocks_undo, move_blocks_undo, state_digest,
trace) are duck-typed on the GameState.

Moves cross the JSON edge through move_to_json / move_from_json: tuples
encode as lists and decode back to tuples, recursively. The codec is
core.records'; the digests are core.gamelog's (crash dumps and
verify_replay need them in core).
"""

from __future__ import annotations

import json
import logging
import time
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from bgrl.core import gamelog as _gamelog
from bgrl.core import records as _records
from bgrl.core.errors import ConfigError, EngineError, NoLegalMovesError
from bgrl.core.game import CHANCE_PLAYER, GameModule
from bgrl.core.gamelog import (DIGEST_VERSION, canonical_json,  # noqa: F401 (re-exports)
                               default_digest, diff_digests, digest_kind,
                               move_to_json_lossy)
from bgrl.core.records import move_from_json, move_to_json
from bgrl.play.types import Capabilities, Json, LegalMoveView, PlayError, Principal

log = logging.getLogger(__name__)


# ------------------------------------------------------- move JSON, digests
# One codec and one digest, owned by core (core.records / core.gamelog);
# re-exported here for the play layer.

def move_key(move: Any) -> str:
    """Canonical JSON of a move (core.records move_key); a move with no JSON form gets a repr key instead of raising
    (it can then only match itself)."""
    try:
        return _records.move_key(move)
    except (TypeError, ValueError):
        return canonical_json(repr(move))


def digest(state: Any) -> dict[str, Any]:
    """state.state_digest() if the game provides it, else default_digest."""
    return _gamelog.digest(state)


# ------------------------------------------------------------------ labels

def unique_labels(labels: Sequence[str]) -> list[str]:
    """Duplicate labels get ' (2)', ' (3)' suffixes in legal order; the
    first keeps its plain label. A suffix never collides with another
    label of the list."""
    taken = set(labels)
    seen: dict[str, int] = {}
    out = []
    for lab in labels:
        n = seen.get(lab, 0) + 1
        seen[lab] = n
        if n == 1:
            out.append(lab)
            continue
        cand = f"{lab} ({n})"
        while cand in taken:
            n += 1
            cand = f"{lab} ({n})"
        seen[lab] = n
        taken.add(cand)
        out.append(cand)
    return out


def unique_notations(notations: Sequence[str]) -> tuple[list[str], list[str]]:
    """Notations must be unique within a legal list: a duplicated notation
    is dropped ('') for every move carrying it, with a warning."""
    counts: dict[str, int] = {}
    for n in notations:
        if n:
            counts[n] = counts.get(n, 0) + 1
    dup = sorted(n for n, c in counts.items() if c > 1)
    warns = [f"notation {n!r} is not unique in the legal list; dropped" for n in dup]
    bad = set(dup)
    return [("" if n in bad else n) for n in notations], warns


# --------------------------------------------------------------- move refs

def legal_index(view: LegalMoveView) -> int:
    """k of a LegalMoveView id 'm<k>' (index into state.legal_moves())."""
    return int(view.id[1:])


def resolve_move_ref(state: Any, legal_views: Sequence[LegalMoveView], ref: Any,
                     *, parse: Any = None) -> LegalMoveView:
    """Resolve a move ref over the CURRENT legal list:
      1 exact LegalMoveView.id ('m3')
      2 exact notation (then the game's parse(state, text) hook, if any)
      3 JSON move equal to a legal move (lists = tuples); a str
        ref is tried as JSON text, any other ref as the move itself
      4 a case-insensitive label: an exact match if unique, else a unique
        prefix
    else PlayError ambiguous_move {candidates: [ids]} or illegal_move
    {move_ref}."""
    views = list(legal_views)
    if isinstance(ref, str):
        text = ref.strip()
        if text:
            for v in views:                                   # 1 id
                if v.id == text:
                    return v
            hits = [v for v in views if v.notation and v.notation == text]
            if len(hits) == 1:                                # 2 notation
                return hits[0]
            if parse is not None:
                try:
                    parsed = parse(state, text)
                except Exception:   # noqa: BLE001 - a parse failure is "no match"
                    parsed = None
                if parsed is not None:
                    v = _match_json(views, parsed)
                    if v is not None:
                        return v
            try:                                              # 3 JSON text
                parsed_json = json.loads(text)
            except ValueError:
                parsed_json = _NO_JSON
            if parsed_json is not _NO_JSON:
                v = _match_json(views, move_from_json(parsed_json))
                if v is not None:
                    return v
            low = text.casefold()                             # 4 label
            exact = [v for v in views if v.label.casefold() == low]
            if len(exact) == 1:
                return exact[0]
            pre = [v for v in views if v.label.casefold().startswith(low)]
            if len(pre) == 1:
                return pre[0]
            if len(pre) > 1:
                raise PlayError("ambiguous_move",
                                f"move {ref!r} matches {len(pre)} legal moves",
                                {"candidates": [v.id for v in pre], "move_ref": ref})
    else:
        v = _match_json(views, ref)                           # 3 JSON move
        if v is not None:
            return v
    raise PlayError("illegal_move", f"no legal move matches {ref!r}",
                    {"move_ref": _ref_json(ref)})


_NO_JSON = object()


def _match_json(views: Sequence[LegalMoveView], move: Any) -> LegalMoveView | None:
    key = move_key(move)
    hits = [v for v in views if move_key(v.move) == key]
    return hits[0] if len(hits) == 1 else None


def _ref_json(ref: Any) -> Json:
    try:
        return move_to_json(ref)
    except TypeError:
        return repr(ref)


# ------------------------------------------------------------------- Hooks

class Hooks:
    """Resolved interactive hooks of one game, with defaults.

    `viewer` arguments are a seat (int), None (public / spectator) or a
    Principal; game hooks receive whatever the caller passes."""

    def __init__(self, gm: GameModule):
        if not isinstance(gm, GameModule):
            raise ConfigError(f"Hooks needs a GameModule, got {type(gm).__name__}")
        h = gm.hooks
        if h.describe_move is None or not callable(h.describe_move):
            raise ConfigError(f"game {gm.name!r}: hooks.describe_move is REQUIRED "
                              f"for interactive play")
        self.gm = gm
        self.raw = h

    # ---- labels and visibility --------------------------------------------
    def describe_move(self, state: Any, move: Any, viewer: Any = None,
                      form: str = "long") -> str:
        return str(self.raw.describe_move(state, move, viewer, form))

    def move_visibility(self, state: Any, move: Any) -> str | dict[str, Any]:
        """'public' | {'seats': [...]} | 'reveal_later', for `move` about to
        be applied at `state`. Default: public, or private to the mover
        (state.current_player) when the game has hidden_info."""
        if self.raw.move_visibility is not None:
            vis = self.raw.move_visibility(state, move)
            if vis in ("public", "reveal_later"):
                return vis
            if isinstance(vis, Mapping) and set(vis) == {"seats"}:
                return {"seats": sorted(int(s) for s in vis["seats"])}
            raise EngineError(f"move_visibility returned {vis!r}; expected 'public', "
                              f"'reveal_later' or {{'seats': [...]}}")
        if not self.gm.hidden_info:
            return "public"
        return {"seats": [int(state.current_player)]}

    @staticmethod
    def last_ply_blocks_undo(state: Any) -> bool:
        """GameState.last_ply_blocks_undo (attribute; default False)."""
        v = getattr(state, "last_ply_blocks_undo", False)
        return bool(v() if callable(v) else v)

    @staticmethod
    def move_blocks_undo(state: Any, move: Any) -> bool:
        """GameState.move_blocks_undo(move) (default False)."""
        fn = getattr(state, "move_blocks_undo", None)
        return bool(fn(move)) if callable(fn) else False

    # ---- views and text ---------------------------------------------------
    def view_json(self, state: Any, viewer: Any) -> dict[str, Any]:
        if self.raw.view_json is None:
            return {}
        v = self.raw.view_json(state, viewer)
        if not isinstance(v, Mapping):
            raise EngineError(f"view_json must return a dict, got {type(v).__name__}")
        return dict(v)

    def prompt(self, state: Any, viewer: Any) -> str:
        if self.raw.prompt is None:
            return str(state.phase)
        return str(self.raw.prompt(state, viewer))

    def text_view(self, state: Any, viewer: Any, view: Any) -> str | None:
        """The game's board text, or None -> the framework fallback."""
        if self.raw.text_view is None:
            return None
        out = self.raw.text_view(state, viewer, view)
        return None if out is None else str(out)

    def notation(self, state: Any, move: Any, viewer: Any = None) -> str | None:
        """The game's notation, or None -> the (unique) label is used."""
        if self.raw.notation is None:
            return None
        out = self.raw.notation(state, move)
        return None if out is None else str(out)

    @property
    def parse(self) -> Any:
        """parse(state, text) -> move | None, or None if not provided."""
        return self.raw.parse

    def rules_text(self, spec: Mapping[str, Any]) -> str | None:
        return None if self.raw.rules_text is None else str(self.raw.rules_text(spec))

    def compact_legal(self, state: Any, viewer: Any,
                      legal: Sequence[LegalMoveView]) -> str:
        """Short legal list for LLMs; default: one line per group, the
        notations (or labels) joined."""
        if self.raw.compact_legal is not None:
            return str(self.raw.compact_legal(state, viewer, legal))
        groups: dict[str, list[str]] = {}
        for v in legal:
            groups.setdefault(v.group, []).append(v.notation or v.label)
        return "\n".join(f"{g}: {', '.join(ns)}" if g else ", ".join(ns)
                         for g, ns in groups.items())

    def spec_options(self, config: Any = None) -> dict[str, Any]:
        """Setup presets; default: the eval specs, {'presets': {name: spec}}
        (suites with several specs are named '<suite>/<i>')."""
        if self.raw.spec_options is not None:
            return dict(self.raw.spec_options(config))
        presets: dict[str, Any] = {}
        for suite, specs in self.gm.eval_specs(config).items():
            specs = list(specs)
            for i, s in enumerate(specs):
                presets[suite if len(specs) == 1 else f"{suite}/{i}"] = dict(s)
        return {"presets": presets}

    def default_view(self, spec: Mapping[str, Any], viewer: Any) -> dict[str, Any]:
        return {} if self.raw.default_view is None else dict(self.raw.default_view(spec, viewer))

    # ---- render (only presence + size here) -------------------------------
    @property
    def has_render(self) -> bool:
        return self.raw.render is not None

    @property
    def render(self) -> Any:
        return self.raw.render

    @property
    def render_static(self) -> Any:
        return self.raw.render_static

    def render_size(self, spec: Mapping[str, Any], view: Any) -> tuple[int, int] | None:
        """(w, h) for a fixed (spec, ViewSpec), or None (asserted by T16)."""
        if self.raw.render_size is None:
            return None
        w, h = self.raw.render_size(spec, view)
        return int(w), int(h)

    def move_ui(self, state: Any, viewer: Any, legal: Sequence[Any]) -> list[dict[str, Any]]:
        """[{anchor_paths, hints}] aligned with `legal`. Default:
        action bar (no paths); hints.blocks_undo from move_blocks_undo is
        filled in whenever the game's hint omits it."""
        if self.raw.move_ui is None:
            items: list[Any] = [{} for _ in legal]
        else:
            items = list(self.raw.move_ui(state, viewer, legal))
            if len(items) != len(legal):
                raise EngineError(f"move_ui returned {len(items)} items for "
                                  f"{len(legal)} legal moves (must be aligned)")
        out = []
        for m, it in zip(legal, items):
            it = dict(it or {})
            paths = tuple(tuple(str(a) for a in p) for p in it.get("anchor_paths", ()))
            hints = dict(it.get("hints", {}))
            hints.setdefault("blocks_undo", self.move_blocks_undo(state, m))
            out.append({"anchor_paths": paths, "hints": hints})
        return out

    def describe_anchor(self, state: Any, anchor: str, viewer: Any) -> str | None:
        if self.raw.describe_anchor is None:
            return None
        out = self.raw.describe_anchor(state, anchor, viewer)
        return None if out is None else str(out)

    def diff_events(self, prev: Any, move: Any, cur: Any) -> list[dict[str, Any]]:
        """EventRecord-like dicts (play.events maps them); default []."""
        if self.raw.diff_events is None:
            return []
        return [dict(e) for e in self.raw.diff_events(prev, move, cur)]

    @property
    def queries(self) -> dict[str, Any]:
        return dict(self.raw.queries or {})

    @property
    def query_registry(self) -> dict[str, Any]:
        """{name: play.queries.Query}, validated."""
        from bgrl.play.queries import registry
        return registry(self.raw.queries)

    @property
    def macros(self) -> Any:
        """The game's macros, or None -> auto_macros."""
        return self.raw.macros

    @property
    def orientations(self) -> tuple[Any, ...]:
        return tuple(self.raw.orientations or ())

    def legal_for(self, state: Any, seat: int) -> list[Any]:
        """Moves `seat` may choose now; default: legal_moves() for the
        current player, [] otherwise (serial play). A game hook makes the
        Session run its simultaneous_phases in parallel."""
        if self.raw.legal_for is not None:
            return list(self.raw.legal_for(state, seat))
        return list(state.legal_moves()) if int(state.current_player) == int(seat) else []

    def analyzer_extras(self, state: Any, seat: Any, outputs: Any = None) -> list[dict[str, Any]]:
        """[{label, value | text}] from analyzer_extras(state, seat, outputs)
        (a 2-argument hook (state, seat) is accepted)."""
        if self.raw.analyzer_extras is None:
            return []
        from bgrl.play.analyzer import _hook_arity, normalize_extras
        fn = self.raw.analyzer_extras
        raw = fn(state, seat, outputs) if _hook_arity(fn) >= 3 else fn(state, seat)
        return normalize_extras(raw)

    @property
    def anchor_of_entity(self) -> Any:
        return self.raw.anchor_of_entity

    def hidden_tokens(self, state: Any, seat: int) -> tuple[str, ...]:
        """Strings seat must never see (T15 leak fallback); default ()."""
        if self.raw.hidden_tokens is None:
            return ()
        return tuple(str(t) for t in self.raw.hidden_tokens(state, seat))

    # ---- digest ------------------------------------------------------------
    digest = staticmethod(digest)
    digest_kind = staticmethod(digest_kind)

    # ---- legal views -------------------------------------------------------
    def legal_views(self, state: Any, viewer: Any = None, moves: Sequence[Any] | None = None
                    ) -> tuple[tuple[LegalMoveView, ...], list[str]]:
        """LegalMoveViews for every move of state.legal_moves() (or of
        `moves`: legal_for(state, seat) in a simultaneous phase) with
        unique labels and notations, plus warnings. The viewer is normally
        the awaited seat (others get []; that filter is the caller's). Default notation = the unique label; group = state.phase."""
        legal = list(state.legal_moves()) if moves is None else list(moves)
        labels = unique_labels([self.describe_move(state, m, viewer, "long") for m in legal])
        warns: list[str] = []
        game_nots = [self.notation(state, m, viewer) for m in legal]
        nots = [lab if n is None else n for n, lab in zip(game_nots, labels)]
        nots, w = unique_notations(nots)
        warns.extend(w)
        ui = self.move_ui(state, viewer, legal)
        views = []
        for k, m in enumerate(legal):
            try:
                mj = move_to_json(m)
            except TypeError as e:
                raise EngineError(f"legal move {m!r} is not JSON-encodable: {e}") \
                    from None
            views.append(LegalMoveView(id=f"m{k}", move=mj, notation=nots[k],
                                       label=labels[k], group=str(state.phase),
                                       anchor_paths=ui[k]["anchor_paths"],
                                       hints=ui[k]["hints"]))
        return tuple(views), warns

    def resolve_move_ref(self, state: Any, legal_views: Sequence[LegalMoveView],
                         ref: Any) -> LegalMoveView:
        return resolve_move_ref(state, legal_views, ref, parse=self.raw.parse)


def viewer_seats(viewer: Any) -> frozenset[int]:
    """Seats whose private information `viewer` holds (int, None,
    Principal or an iterable of seats)."""
    if viewer is None:
        return frozenset()
    if isinstance(viewer, Principal):
        return frozenset(viewer.seats)
    if isinstance(viewer, (int, np.integer)):
        return frozenset({int(viewer)})
    return frozenset(int(s) for s in viewer)


# -------------------------------------------------------- capability check

class CapabilityWarning(UserWarning):
    """Emitted by check_capabilities for conformance warnings (no undo
    flags in a hidden-info game)."""


def check_capabilities(gm: GameModule, spec: Mapping[str, Any] | None = None, *,
                       cfg: Any = None, seed: int = 20261111, max_plies: int = 1000,
                       budget_s: float = 2.0) -> Capabilities:
    """Probe seeded replay (C-rng), clones (C-clone), the JSON form of moves
    (C-moves) and the undo flags.

    Plays random-move probe games (moves drawn from a probe Generator, so
    the game's own rng is untouched):
      A  original moves, collecting digests, legal moves, undo flags;
      B  same seed, the JSON round trip of A's choices -> digests == A's
         (C-rng; also proves the engine accepts decoded moves, C-moves);
      C  same seed, A's moves; clones at ply 0 and mid-game advanced in
         lock step with the original -> digests equal (C-clone).
    Any of these failing disables save_load and branch; a hidden-info game
    whose probe plies never set last_ply_blocks_undo gets normal_undo
    False (diagnostic undo stays) plus a CapabilityWarning. The run is
    cut short (not failed) when the time budget runs out; a probe cut
    before any flag leaves the undo-flags check inconclusive (enabled)."""
    spec = dict(spec or {})
    if cfg is None:
        try:
            cfg = gm.config_cls()
        except TypeError:
            cfg = None
    t0 = time.perf_counter()
    deadline = t0 + max(float(budget_s), 0.0)
    replay_reasons: list[str] = []
    undo_reasons: list[str] = []

    try:
        a = _probe_game(gm, spec, seed, cfg, max_plies, deadline)
    except Exception as e:  # noqa: BLE001 - any engine failure disables saves
        r = f"probe game failed: {type(e).__name__}: {e}"
        log.warning("capability check %s: %s", gm.name, r)
        return Capabilities(save_load=False, branch=False, normal_undo=True,
                            reasons=(r,))
    if a["moves_problem"]:
        replay_reasons.append(f"C-moves: {a['moves_problem']}")

    # B: seeded replay with JSON-decoded moves
    if not a["moves_problem"]:
        r = _replay_check(gm, spec, seed, cfg, a)
        if r:
            replay_reasons.append(r)
    # C: clone exactness
    r = _clone_check(gm, spec, seed, cfg, a)
    if r:
        replay_reasons.append(r)

    if gm.hidden_info and not a["any_flag"] and a["cut"]:
        log.info("capability check %s: budget cut the probe at %d plies before any "
                 "undo flag; undo-flags check inconclusive", gm.name, a["plies"])
    elif gm.hidden_info and not a["any_flag"]:
        msg = (f"normal undo disabled: game {gm.name!r} has hidden_info but no "
               f"probe ply set last_ply_blocks_undo ({a['plies']} plies)")
        undo_reasons.append(msg)
        warnings.warn(msg, CapabilityWarning, stacklevel=2)
        log.warning("capability check %s: %s", gm.name, msg)

    if time.perf_counter() > deadline:
        log.info("capability check %s: budget %.1fs reached at %d plies", gm.name,
                 budget_s, a["plies"])
    replay_ok = not replay_reasons
    reasons = tuple(f"save_load/branch disabled: {r}" for r in replay_reasons) \
        + tuple(undo_reasons)
    return Capabilities(save_load=replay_ok, branch=replay_ok,
                        normal_undo=not undo_reasons, reasons=reasons)


def _new(gm: GameModule, spec: dict, seed: int, cfg: Any) -> Any:
    return gm.new_state(dict(spec), int(seed), cfg)


def _choose(state: Any, rng: np.random.Generator) -> tuple[str, Any]:
    """('chance', outcome) at an explicit chance node, else ('move', m)."""
    if int(state.current_player) == CHANCE_PLAYER and callable(
            getattr(state, "chance_outcomes", None)):
        outs = list(state.chance_outcomes())
        p = np.asarray([pr for _, pr in outs], dtype=np.float64)
        return "chance", outs[int(rng.choice(len(outs), p=p / p.sum()))][0]
    legal = list(state.legal_moves())
    if not legal:
        raise NoLegalMovesError("legal_moves() is empty at a non-terminal state (C-legal)",
                                context={"phase": getattr(state, "phase", None)})
    return "move", legal[int(rng.integers(len(legal)))]


def _apply(state: Any, step: tuple[str, Any]) -> None:
    kind, m = step
    if kind == "chance":
        state.apply_chance(m)
    else:
        state.apply(m)


def _probe_game(gm: GameModule, spec: dict, seed: int, cfg: Any, max_plies: int,
                deadline: float) -> dict[str, Any]:
    rng = np.random.Generator(np.random.PCG64(seed))
    st = _new(gm, spec, seed, cfg)
    digests = [digest(st)]
    steps: list[tuple[str, Any]] = []
    any_flag = False
    moves_problem = ""
    while not st.is_terminal() and len(steps) < max_plies \
            and time.perf_counter() < deadline:
        if not moves_problem:
            moves_problem = _check_moves(st)
        step = _choose(st, rng)
        _apply(st, step)
        steps.append(step)
        any_flag = any_flag or Hooks.last_ply_blocks_undo(st)
        digests.append(digest(st))
    cut = not st.is_terminal() and len(steps) < max_plies
    return {"steps": steps, "digests": digests, "any_flag": any_flag,
            "moves_problem": moves_problem, "plies": len(steps), "cut": cut}


def _check_moves(state: Any) -> str:
    """'' if every legal move JSON round-trips and the legal list has
    no two moves equal after normalisation; else the first problem."""
    if int(state.current_player) == CHANCE_PLAYER:
        return ""
    keys: dict[str, Any] = {}
    for m in state.legal_moves():
        try:
            j = move_to_json(m)
            text = json.dumps(j, allow_nan=False)
        except (TypeError, ValueError) as e:
            return f"legal move {m!r} does not JSON-encode ({e})"
        back = move_from_json(json.loads(text))
        if move_to_json(back) != j:
            return f"legal move {m!r} does not round-trip through JSON"
        k = canonical_json(j)
        if k in keys:
            return f"legal moves {keys[k]!r} and {m!r} are equal after JSON normalisation"
        keys[k] = m
    return ""


def _json_step(step: tuple[str, Any]) -> tuple[str, Any]:
    kind, m = step
    if kind == "chance":
        return step
    return kind, move_from_json(json.loads(json.dumps(move_to_json(m))))


def _replay_check(gm: GameModule, spec: dict, seed: int, cfg: Any,
                  a: dict[str, Any]) -> str:
    try:
        st = _new(gm, spec, seed, cfg)
        if digest(st) != a["digests"][0]:
            return ("C-rng: two games with the same seed differ at ply 0 (fields "
                    f"{sorted(diff_digests(a['digests'][0], digest(st)))})")
        for i, step in enumerate(a["steps"]):
            _apply(st, _json_step(step))
            d = digest(st)
            if d != a["digests"][i + 1]:
                return (f"C-rng: two games with the same seed and moves diverged at "
                        f"ply {i + 1} (fields {sorted(diff_digests(a['digests'][i + 1], d))}"
                        f"; global randomness?)")
    except Exception as e:  # noqa: BLE001
        return f"C-rng/C-moves: seeded replay with JSON moves raised {type(e).__name__}: {e}"
    return ""


def _clone_check(gm: GameModule, spec: dict, seed: int, cfg: Any,
                 a: dict[str, Any]) -> str:
    steps = a["steps"]
    clone_at = sorted({0, len(steps) // 2})
    try:
        st = _new(gm, spec, seed, cfg)
        clones: list[tuple[int, Any]] = []
        for i in range(len(steps) + 1):
            if i in clone_at:
                c = st.clone()
                if c is st:
                    return f"C-clone: clone() at ply {i} returned the same object"
                if digest(c) != digest(st):
                    return f"C-clone: clone at ply {i} differs from the original"
                clones.append((i, c))
            if i == len(steps):
                break
            _apply(st, steps[i])
            d = digest(st)
            for k, c in clones:
                _apply(c, steps[i])
                dc = digest(c)
                if dc != d:
                    return (f"C-clone: a clone taken at ply {k} diverged from the "
                            f"original at ply {i + 1} (fields "
                            f"{sorted(diff_digests(d, dc))}; shared rng?)")
    except Exception as e:  # noqa: BLE001
        return f"C-clone: applying the same moves to a clone raised {type(e).__name__}: {e}"
    return ""


__all__ = ["DIGEST_VERSION", "move_to_json", "move_from_json", "canonical_json",
           "move_key", "default_digest", "digest", "digest_kind", "diff_digests",
           "unique_labels", "unique_notations", "legal_index", "resolve_move_ref",
           "Hooks", "viewer_seats", "CapabilityWarning", "check_capabilities"]
