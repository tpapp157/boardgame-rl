"""Aux target builders.

Each builder is an AuxTarget: a name, a kind and build(record) -> (target,
mask), both per logged step (leading dim T). Rows pick their step with
learn.rows.rows_from_draws(extra=...), and collate_rows stacks them into
'aux:<name>' / 'aux_mask:<name>' for the loss (nn.loss._aux_term: weight *
masked-element mean).

kind 'per_step' targets differ per step and are NOT masked by the value-row
budget k (learner.value_rows_per_seat_game); kind 'outcome' targets are the
game's outcome, the same for every step of a seat, and can be memorised like
the value label, so rows_from_draws keeps them only on value rows (pass
outcome_names(targets) as outcome_aux).

Generic (any game): own next action, opponent next action, steps to end
(normalised), final returns of all seats in relative seat order. Game: the
GameHooks.aux_targets hook {name: fn | core.game.AuxHook}. A plain callable is
fn(record, step_idx) -> (target, mask), called once per step. AuxHook(fn,
form='record') is fn(record, final_state) -> (targets (T, ...), masks
(T, ...)), called ONCE per record with the record replayed to its last
state (for outcome-like per-entity targets); AuxHook(...,
kind='outcome') marks an outcome-like target.

NOT IMPLEMENTED IN RUNS: belief(), a logged privileged tensor of the step as
the target. Self-play does not log privileged tensors, so runs refuse
'belief:<tensor>' heads.

Which targets a run trains is decided by NAME (targets_for): every
ModelConfig.aux head needs a target of the same name -- a game hook name,
'own_next_action', 'opp_next_action', 'steps_to_end' or
'returns:<stream>'. The train stage (runtime.train) builds them;
check_aux_names validates the names at run start.

Mask conventions: masks are float32 and their shape decides the loss
reduction (nn.loss._aux_term reshapes per-element losses to the MASK's
shape). A per-row scalar / class target has a (T,) mask; a vector target
whose elements are averaged (final returns, out_dim > 1 on a row source)
has a per-ROW (T,) mask too; a PER-TOKEN target on an entity-set source
(one value or class per token, e.g. who ends up owning it) has a (T, N)
mask matching its (T, N) target, N = the set's width in that record.

Numpy only (no torch).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError, SchemaError
from bgrl.core.game import AUX_KINDS, AuxHook
from bgrl.core.records import RecordIndex, decode_moves, step_view
from bgrl.core.schema import ActionSchema, TensorSchema


@dataclass(frozen=True)
class AuxTarget:
    name: str
    kind: str                                   # 'per_step' | 'outcome'
    build: Callable[[Mapping[str, Any]], tuple]  # record -> (target (T,...), mask)

    def __post_init__(self):
        if self.kind not in AUX_KINDS:
            raise ConfigError(f"aux {self.name!r}: kind {self.kind!r} not in {AUX_KINDS}")


def _T(record: Mapping[str, Any]) -> int:
    return int(np.asarray(record["steps"]["player"]).shape[0])


# ---------------------------------------------------------------------------
# action classes
# ---------------------------------------------------------------------------
def action_classes(actions: ActionSchema) -> tuple[dict[int, int], int]:
    """Class offsets of the FIXED heads ({head index: offset}) and the class
    count. Next-action targets live on this support; an action in a pointer /
    grid / seat head has no fixed class and is masked out."""
    off: dict[int, int] = {}
    n = 0
    for i, h in enumerate(actions.heads):
        if h.kind == "fixed":
            off[i] = n
            n += actions.head_size(i)
    if n == 0:
        raise ConfigError("next-action aux targets need at least one fixed head")
    return off, n


def _classes(record, actions: ActionSchema) -> tuple[np.ndarray, np.ndarray]:
    off, _ = action_classes(actions)
    st = record["steps"]
    head = np.asarray(st["cell_head"], dtype=np.int64)
    flat = np.asarray(st["cell_flat"], dtype=np.int64)
    ok = np.array([int(h) in off for h in head], dtype=bool)
    cls = np.array([off.get(int(h), 0) + int(f) for h, f in zip(head, flat)], dtype=np.int64)
    return np.where(ok, cls, 0), ok


def own_next_action(actions: ActionSchema, name: str = "own_next_action") -> AuxTarget:
    """Class of the acting seat's NEXT own logged action (ce over
    action_classes). Mask 0 at the seat's last logged step and where that
    action is not in a fixed head."""
    def build(record):
        cls, ok = _classes(record, actions)
        player = np.asarray(record["steps"]["player"])
        T = player.shape[0]
        tgt = np.zeros(T, np.int64)
        msk = np.zeros(T, np.float32)
        for s in np.unique(player):
            own = np.flatnonzero(player == s)
            cur, nxt = own[:-1], own[1:]
            tgt[cur] = cls[nxt]
            msk[cur] = ok[nxt]
        return tgt, msk
    return AuxTarget(name, "per_step", build)


def opponent_next_action(actions: ActionSchema,
                         name: str = "opp_next_action") -> AuxTarget:
    """Class of the next LOGGED action taken by any other seat after step t.
    Mask 0 when no other seat acts later in the record (or its action is not
    in a fixed head). Only logged steps are seen: with log_seats limited to
    the learner, opponents' actions are absent and the mask is 0."""
    def build(record):
        cls, ok = _classes(record, actions)
        player = np.asarray(record["steps"]["player"])
        T = player.shape[0]
        tgt = np.zeros(T, np.int64)
        msk = np.zeros(T, np.float32)
        for t in range(T):
            later = np.flatnonzero(player[t + 1:] != player[t])
            if later.size:
                u = t + 1 + int(later[0])
                tgt[t], msk[t] = cls[u], ok[u]
        return tgt, msk
    return AuxTarget(name, "per_step", build)


def _n_plies(record) -> int:
    return len(decode_moves(record["moves"]))


def steps_to_end(name: str = "steps_to_end", *, scale: float | None = None) -> AuxTarget:
    """Remaining plies (decisions of ANY seat incl. the current one) until
    the end of the game, divided by the game's ply count (target in (0, 1])
    or by `scale` when given. Truncated games: mask 0 (the end is unknown)."""
    if scale is not None and not scale > 0:
        raise ConfigError(f"steps_to_end scale must be > 0, got {scale!r}")

    def build(record):
        T = _T(record)
        if record["meta"].get("truncated") or not record["meta"].get("finished", True):
            return np.zeros(T, np.float32), np.zeros(T, np.float32)
        n = _n_plies(record)
        ply = np.asarray(record["steps"]["ply"], dtype=np.float64)
        rem = n - ply
        if T and (rem.min() <= 0):
            raise SchemaError(f"steps_to_end: ply column exceeds the {n} recorded moves")
        tgt = rem / (scale if scale is not None else max(n, 1))
        return tgt.astype(np.float32), np.ones(T, np.float32)
    return AuxTarget(name, "per_step", build)


def final_returns(streams: Sequence[Any], max_seats: int) -> list[AuxTarget]:
    """Per stream 'returns:<s>': the final returns of ALL seats in relative
    order (acting seat first, then the next seats cyclically), / scale,
    zero-padded to max_seats. Outcome-like. Truncated games: mask 0."""
    out = []
    for st in streams:
        sname = st if isinstance(st, str) else st.name
        scale = 1.0 if isinstance(st, str) else float(st.scale)

        def build(record, sname=sname, scale=scale):
            player = np.asarray(record["steps"]["player"], dtype=np.int64)
            T = player.shape[0]
            tgt = np.zeros((T, max_seats), np.float32)
            if record["meta"].get("truncated") or not record["meta"].get("finished", True):
                return tgt, np.zeros(T, np.float32)
            ret = np.asarray(record["returns"][sname], dtype=np.float64) / scale
            N = ret.shape[0]
            if N > max_seats:
                raise SchemaError(f"final_returns: {N} seats > max_seats {max_seats}")
            rel = (player[:, None] + np.arange(N)[None, :]) % N
            tgt[:, :N] = ret[rel]
            return tgt, np.ones(T, np.float32)
        out.append(AuxTarget(f"returns:{sname}", "outcome", build))
    return out


# ---------------------------------------------------------------------------
# game hook and belief
# ---------------------------------------------------------------------------


def _as_hook(name: str, v: Any) -> AuxHook:
    if isinstance(v, AuxHook):
        return v
    if callable(v):
        return AuxHook(v)
    raise ConfigError(f"GameHooks.aux_targets[{name!r}] must be a callable or an AuxHook, "
                      f"got {type(v).__name__}")


def _final_state(gm: Any, record: Mapping[str, Any], game_cfg: Any) -> Any:
    from bgrl.core.records import replay_to
    m = record["meta"]
    return replay_to(gm, m["spec"], int(m["seed"]), record["moves"], game_cfg)


def game_aux(hook: Mapping[str, Any] | None, *, outcome: Iterable[str] = (),
             gm: Any = None, game_cfg: Any = None,
             names: Iterable[str] | None = None) -> list[AuxTarget]:
    """GameHooks.aux_targets {name: fn | AuxHook} as AuxTargets (see AuxHook).
    Names in `outcome` are outcome-like in addition to the ones an AuxHook
    marks. Record-form hooks need `gm` (to replay the record;
    game_cfg defaults to gm.config_cls()). `names` limits the result to
    those hooks. Every step's target must have the same shape."""
    outcome = set(outcome)
    hooks = {n: _as_hook(n, v) for n, v in (hook or {}).items()}
    unknown = outcome - set(hooks)
    if unknown:
        raise ConfigError(f"outcome aux names {sorted(unknown)} not in the game's aux_targets")
    keep = None if names is None else set(names)
    out = []
    for name, h in hooks.items():
        if keep is not None and name not in keep:
            continue
        kind = "outcome" if (name in outcome or h.kind == "outcome") else "per_step"
        if h.form == "record":
            if gm is None:
                raise ConfigError(f"aux {name!r} is a record-form hook: game_aux needs gm")

            def build(record, fn=h.fn, name=name):
                T = _T(record)
                tg, m = fn(record, _final_state(gm, record, game_cfg))
                tg, m = np.asarray(tg), np.asarray(m, np.float32)
                if tg.shape[:1] != (T,) or m.shape[:1] != (T,):
                    raise SchemaError(f"aux {name!r} (record form): leading dim must be "
                                      f"T={T}, got {tg.shape} / {m.shape}")
                return tg, m
        else:
            def build(record, fn=h.fn, name=name):
                T = _T(record)
                ts, ms = [], []
                for t in range(T):
                    tg, m = fn(record, t)
                    ts.append(np.asarray(tg))
                    ms.append(np.asarray(m, np.float32))
                if not ts:
                    return np.zeros(0, np.float32), np.zeros(0, np.float32)
                if len({a.shape for a in ts}) != 1 or len({a.shape for a in ms}) != 1:
                    raise SchemaError(f"aux {name!r}: target / mask shapes differ across steps")
                return np.stack(ts), np.stack(ms).astype(np.float32)
        out.append(AuxTarget(name, kind, build))
    return out


def belief(schema: TensorSchema, tensor: str) -> AuxTarget:
    """'belief:<tensor>': the step's logged PRIVILEGED tensor. NOT IMPLEMENTED
    IN RUNS (module docstring). Fixed shape only. Records that did not log the
    tensor get mask 0 (zero target of the declared shape)."""
    spec = schema.tensor(tensor)
    if spec.role != "privileged":
        raise ConfigError(f"belief target {tensor!r} must be a privileged tensor")
    if schema.is_ragged(spec):
        raise ConfigError(f"belief target {tensor!r} is ragged; only fixed shapes")
    shape = tuple(int(d) for d in spec.shape)

    def build(record):
        T = _T(record)
        st = record["steps"]
        if f"enc:{tensor}" not in st:
            return np.zeros((T, *shape), np.float32), np.zeros(T, np.float32)
        ix = RecordIndex(record)
        tgt = np.stack([step_view(record, t, index=ix)["enc"][tensor] for t in range(T)]) \
            if T else np.zeros((0, *shape))
        return tgt.astype(np.float32), np.ones(T, np.float32)
    return AuxTarget(f"belief:{tensor}", "per_step", build)


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------
def build_aux(record: Mapping[str, Any], targets: Sequence[AuxTarget]) -> dict[str, tuple]:
    """{name: (target (T, ...), mask)} for one record; feed it to
    rows_from_draws(extra={ref: build_aux(record, targets)})."""
    out: dict[str, tuple] = {}
    T = _T(record)
    for a in targets:
        if a.name in out:
            raise ConfigError(f"duplicate aux target name {a.name!r}")
        tg, m = a.build(record)
        tg, m = np.asarray(tg), np.asarray(m, np.float32)
        if tg.shape[:1] != (T,) or m.shape[:1] != (T,):
            raise SchemaError(f"aux {a.name!r}: leading dim must be T={T}, got "
                              f"{tg.shape} / {m.shape}")
        out[a.name] = (tg, m)
    return out


def outcome_names(targets: Sequence[AuxTarget]) -> frozenset:
    return frozenset(a.name for a in targets if a.kind == "outcome")


def generic_targets(actions: ActionSchema, streams: Sequence[Any], max_seats: int, *,
                    include: Iterable[str] = ("own_next_action", "opp_next_action",
                                              "steps_to_end", "returns")) -> list[AuxTarget]:
    """The targets that work for any game, by name."""
    inc = set(include)
    bad = inc - {"own_next_action", "opp_next_action", "steps_to_end", "returns"}
    if bad:
        raise ConfigError(f"unknown generic aux targets {sorted(bad)}")
    out: list[AuxTarget] = []
    if "own_next_action" in inc:
        out.append(own_next_action(actions))
    if "opp_next_action" in inc:
        out.append(opponent_next_action(actions))
    if "steps_to_end" in inc:
        out.append(steps_to_end())
    if "returns" in inc:
        out.extend(final_returns(streams, max_seats))
    return out


GENERIC_NAMES = ("own_next_action", "opp_next_action", "steps_to_end")


def _hook_names(gm: Any) -> list[str]:
    return list(getattr(getattr(gm, "hooks", None), "aux_targets", None) or {})


def _name_problem(gm: Any, name: str) -> str | None:
    """Why `name` has no aux target for this game (None = it has one)."""
    if name in _hook_names(gm) or name in GENERIC_NAMES:
        return None
    if name.startswith("returns:"):
        s = name.split(":", 1)[1]
        streams = [st.name for st in gm.streams]
        return None if s in streams else f"stream {s!r} not in {streams}"
    if name.startswith("belief:"):
        return "belief targets are not implemented yet: self-play does not log privileged tensors"
    return "no such target"


def check_aux_names(gm: Any, names: Iterable[str]) -> None:
    """ConfigError unless every aux head name has a target: a game hook name
    (GameHooks.aux_targets), one of GENERIC_NAMES or 'returns:<stream>'.
    bgrl-run calls this at start-up so a misnamed aux head fails before
    self-play, not at the first train step."""
    bad = {n: why for n in names if (why := _name_problem(gm, n))}
    if bad:
        raise ConfigError(
            "model.aux heads without a target: "
            + "; ".join(f"{n!r} ({w})" for n, w in bad.items())
            + f". Available: game hooks {_hook_names(gm)}, {list(GENERIC_NAMES)}, "
              f"'returns:<stream>'",
            context={"names": sorted(bad)})


def targets_for(gm: Any, names: Iterable[str], *, seat_vector_streams: Iterable[str] = (),
                game_cfg: Any = None) -> list[AuxTarget]:
    """The AuxTargets a train stage needs: one per aux head name (see
    check_aux_names) plus 'returns:<s>' for every seat_vector value stream
    (its per-seat targets, nn.loss._seat_targets). Deduplicated by name."""
    names = list(dict.fromkeys(names))
    check_aux_names(gm, names)
    want = list(dict.fromkeys(names + [f"returns:{s}" for s in seat_vector_streams]))
    hooks = getattr(getattr(gm, "hooks", None), "aux_targets", None) or {}
    enc = gm.encoder
    out: list[AuxTarget] = []
    game_names = [n for n in want if n in hooks]
    if game_names:
        out += game_aux(hooks, gm=gm, game_cfg=game_cfg, names=game_names)
    for n in want:
        if n in hooks:
            continue
        if n == "own_next_action":
            out.append(own_next_action(enc.actions))
        elif n == "opp_next_action":
            out.append(opponent_next_action(enc.actions))
        elif n == "steps_to_end":
            out.append(steps_to_end())
        elif n.startswith("returns:"):
            out += final_returns([gm.stream(n.split(":", 1)[1])], int(gm.max_seats))
    return out


__all__ = ["AuxTarget", "GENERIC_NAMES",
           "action_classes", "own_next_action", "opponent_next_action", "steps_to_end",
           "final_returns", "game_aux", "belief", "build_aux", "outcome_names",
           "generic_targets", "check_aux_names", "targets_for"]
