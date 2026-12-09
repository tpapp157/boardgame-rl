"""The Analyzer: policy / value diagnostics for one decision.

    Analyzer(gm, forward).position(state, seat, models) -> Analysis dict
      {for_seat, models, moves: [{id, label, prob, primary_anchor, head
       (+ probs {model: p} with several models)}], chosen, entropy,
       uniform_prob, top1_prob, n_legal, values: {stream: {seat: v}},
       heuristic, heads: {head: mass}, extras: [{label, value | text}]}
    Analyzer.value_series(states, seat, model) -> [{stream: {seat: v}}]
    Analyzer.saliency(state, seat, model) -> occlusion saliency

* ONE forward per model per call: the seat's information-set encoding
  (core.policy.observe, the same assembly the agents use), priors mapped
  to legal moves by core.policy.infoset_policy at T = 1 -- exactly the
  distribution an NNAgent at temperature 1 samples from.
* VALUES IN VIEWER TERMS: the reply's 'values' are the encoded seat's
  (normalised: prob in [0, 1], real = units / scale; shown in game units).
  A reply carrying a per-seat 'seat' block (seat_vector streams, relative
  order, slot 0 = the encoded seat) gives every seat's value, rotated to
  absolute seats: what the ENCODED seat's information set believes about
  each seat (in a hidden-information game, not the other seats' own
  estimates; payloads say whose view with 'for_seat'). Else the encoded
  seat only, and for a 2-player ffa 'prob' stream the other seat is 1 - v;
  coop: every seat shares the encoded seat's value. teams:
  NotImplementedError.
* A seat that is not to move gets values only (no moves): its encoding
  is a value-only request (with_moves=False), as truncation bootstraps.
* heuristic: state.heuristic_value(seat) when the game has it, on
  core.game.planning_state (resample_hidden for hidden-info / chance games)
  with a generator seeded from (ply, seat) only -- never the session seed,
  so the payload is a function of the seat's information (T15).
* extras: the analyzer_extras(state, seat, outputs) hook.
* The MASS RULE: a move's PRIMARY anchor is the first anchor
  of its first anchor path; mass is drawn only there, summed over the moves
  sharing it (mass_by_anchor / mass_overlay).
Principal checks, spoiling and caching live in Session.diagnostics; this
module is pure given `forward` (bgrl-replay uses it without a session).
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from bgrl.core.agents import InferRequest
from bgrl.core.errors import SchemaError
from bgrl.core.game import CHANCE_PLAYER, planning_state
from bgrl.core.policy import infoset_policy, observe
from bgrl.core.records import move_key
from bgrl.core.seats import rotate_to_absolute
from bgrl.render.overlay import Overlay

Forward = Callable[[str, list], list]


def norm_entropy(probs: Sequence[float]) -> float:
    """Entropy / log(n): 1 = uniform, 0 = one move (0 for n <= 1)."""
    p = np.asarray(probs, dtype=np.float64)
    n = p.size
    if n <= 1:
        return 0.0
    q = p[p > 0]
    h = float(-(q * np.log(q)).sum())
    return max(0.0, min(1.0, h / math.log(n)))


def primary_anchor(anchor_paths: Sequence[Sequence[str]]) -> str | None:
    """MASS RULE: the first anchor of the first path (None: action bar)."""
    for p in anchor_paths or ():
        if p:
            return str(p[0])
        break
    return None


def mass_by_anchor(moves: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """{primary anchor: summed prob} (moves without an anchor are skipped)."""
    out: dict[str, float] = {}
    for m in moves:
        a = m.get("primary_anchor")
        if a:
            out[a] = out.get(a, 0.0) + float(m.get("prob", 0.0))
    return out


def mass_overlay(analysis: Mapping[str, Any] | None) -> Overlay:
    """Policy heat on primary anchors ('seq01'), legend with the seat."""
    if not analysis or not analysis.get("moves"):
        return Overlay()
    heat = {a: min(1.0, max(0.0, v)) for a, v in mass_by_anchor(analysis["moves"]).items()}
    return Overlay(heat=heat, scale="seq01",
                   legend=f"policy mass P{analysis.get('for_seat')}" if heat else None)


SALIENCY_MAX_ROWS = 64
"""Occlusion budget: at most this many entity rows (forwards) per request."""


def saliency_overlay(sal: Mapping[str, Any] | None) -> Overlay:
    """Saliency heat on anchors, 'diverging' (0.5 = no effect; 1 = the
    largest positive delta of this position, 0 = the largest negative)."""
    if not sal or not sal.get("heat"):
        return Overlay()
    peak = float(sal.get("peak") or 0.0)
    heat = {a: 0.5 if peak <= 0 else min(1.0, max(0.0, 0.5 + 0.5 * float(v) / peak))
            for a, v in sal["heat"].items()}
    return Overlay(heat=heat, scale="diverging",
                   legend=f"saliency P{sal.get('for_seat')} {sal.get('stream')}")


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def _jsonf(v: float) -> float:
    return round(float(v), 6)


def _hook_arity(fn: Any) -> int:
    try:
        return len([p for p in inspect.signature(fn).parameters.values()
                    if p.default is inspect.Parameter.empty
                    and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    except (TypeError, ValueError):
        return 3


def normalize_extras(raw: Any) -> list[dict[str, Any]]:
    """{label: value} or [{label, value | text}] -> [{label, value | text}]."""
    if not raw:
        return []
    items = raw.items() if isinstance(raw, Mapping) else \
        [(d.get("label"), d.get("value", d.get("text"))) for d in raw]
    out = []
    for label, v in items:
        if isinstance(v, (bool, np.bool_)):
            out.append({"label": str(label), "text": str(bool(v))})
        elif isinstance(v, (int, float, np.integer, np.floating)):
            out.append({"label": str(label), "value": _jsonf(v)})
        else:
            out.append({"label": str(label), "text": str(v)})
    return out


class Analyzer:
    """Pure diagnostics over a forward callable (model_id, [InferRequest])
    -> [reply]. hooks: a play.hooks.Hooks for labels / anchors (optional:
    without it labels are the engine move's JSON and no anchors)."""

    def __init__(self, gm: Any, forward: Forward, *, hooks: Any = None):
        if gm.outcome not in ("ffa", "coop"):                    # pragma: no cover
            raise NotImplementedError("the Analyzer implements ffa and coop")
        self.gm = gm
        self.forward = forward
        self.hooks = hooks
        self.actions = gm.encoder.actions

    # ------------------------------------------------------------------ values
    def viewer_values(self, reply: Any, seat: int, n: int) -> dict[str, dict[int, float]]:
        """{stream: {seat: v}} in game units (see module doc)."""
        vals = reply.get("values") if isinstance(reply, Mapping) else getattr(reply, "values",
                                                                              None)
        per_seat = reply.get("seat") if isinstance(reply, Mapping) else None
        out: dict[str, dict[int, float]] = {}
        for s in self.gm.streams:
            scale = 1.0 if s.kind == "prob" else float(s.scale)
            if isinstance(per_seat, Mapping) and s.name in per_seat:
                # relative order (slot 0 = the encoded seat), max_seats wide
                # with dead slots after the n live ones -> absolute seats
                vec = np.asarray(per_seat[s.name], dtype=np.float64).reshape(-1)
                if vec.size >= n:
                    ab = rotate_to_absolute(vec[:n], int(seat))
                    out[s.name] = {i: _jsonf(ab[i] * scale) for i in range(n)}
                    continue
            if not vals or s.name not in vals:
                continue
            v = float(np.asarray(vals[s.name], dtype=np.float64).reshape(-1)[0])
            d = {int(seat): _jsonf(v * scale)}
            if self.gm.outcome == "coop":                 # one shared result
                d = {i: _jsonf(v * scale) for i in range(n)}
            elif s.kind == "prob" and n == 2:
                d[1 - int(seat)] = _jsonf(1.0 - v)
            out[s.name] = dict(sorted(d.items()))
        return out

    def heuristic(self, state: Any, seat: int, ply: int = 0) -> dict[str, dict[int, float]] | None:
        hv = getattr(state, "heuristic_value", None)
        if hv is None or state.is_terminal() or int(state.current_player) == CHANCE_PLAYER:
            return None
        rng = np.random.default_rng([int(ply), int(seat), 0xA1A7])
        st = planning_state(self.gm, state, int(seat), rng)
        raw = st.heuristic_value(int(seat))
        return {k: {i: _jsonf(x) for i, x in enumerate(np.asarray(v, dtype=np.float64).reshape(-1))}
                for k, v in raw.items()}

    # ------------------------------------------------------------------ one decision
    def _labels(self, state: Any, seat: int, moves: list) -> tuple[list[str], list[Any]]:
        if self.hooks is None:
            return [move_key(m) for m in moves], [None] * len(moves)
        views, _ = self.hooks.legal_views(state, seat)
        return [v.label for v in views], [primary_anchor(v.anchor_paths) for v in views]

    def _n(self, state: Any, n: int | None) -> int:
        if n is not None:
            return int(n)
        spec = getattr(state, "spec", None)
        if spec is None:
            raise SchemaError("Analyzer: pass n (the state has no .spec)")
        return self.gm.num_players(spec)

    @staticmethod
    def final_values(state: Any) -> dict[str, dict[int, float]]:
        """A terminal state's returns as {stream: {seat: v}} (game units)."""
        r = state.returns() or {}
        return {k: {i: _jsonf(x) for i, x in enumerate(np.asarray(v, dtype=np.float64)
                                                       .reshape(-1))} for k, v in r.items()}

    def position(self, state: Any, seat: int, models: Sequence[str], *,
                 chosen_move: Any = None, ply: int = 0, extras: bool = True,
                 n: int | None = None) -> dict[str, Any]:
        """Diagnostics of `seat` at `state` (see module doc). models: forward
        ids; the first is primary (moves[].prob, values). A terminal state
        reports its returns as values (no forward)."""
        if not models:
            raise SchemaError("Analyzer.position needs at least one model id")
        seat = int(seat)
        n = self._n(state, n)
        terminal = state.is_terminal()
        acting = (not terminal) and int(state.current_player) == seat
        chance = (not terminal) and int(state.current_player) == CHANCE_PLAYER
        replies: dict[str, Any] = {}
        if not terminal and not chance:
            obs = observe(self.gm, state, seat, with_moves=acting)
            want = "policy+value" if acting else "value"
            for mid in dict.fromkeys(models):
                rep = self.forward(mid, [InferRequest(mid, obs.enc, obs.legal, want=want,
                                                      player_count=obs.num_players)])
                if not rep or len(rep) != 1:
                    raise SchemaError(f"Analyzer: model {mid!r} returned {len(rep or [])} "
                                      f"replies")
                replies[mid] = rep[0]
        primary = models[0]
        out: dict[str, Any] = {"for_seat": seat, "models": list(dict.fromkeys(models)),
                               "ply": int(ply), "moves": [], "chosen": None, "entropy": None,
                               "uniform_prob": None, "top1_prob": None, "n_legal": 0,
                               "heads": {}}
        probs_by: dict[str, np.ndarray] = {}
        if acting:
            for mid, rep in replies.items():
                pri = rep.get("priors") if isinstance(rep, Mapping) else rep.priors
                if pri is None:
                    raise SchemaError(f"Analyzer: model {mid!r} reply has no priors")
                probs_by[mid] = infoset_policy(pri, obs.cell_head, obs.cell_flat, 1.0,
                                               actions=self.actions)
            p = probs_by[primary]
            labels, anchors = self._labels(state, seat, obs.moves)
            heads = [h.name for h in self.actions.heads]
            moves = []
            for i, m in enumerate(obs.moves):
                d = {"id": f"m{i}", "label": labels[i], "prob": _jsonf(p[i]),
                     "primary_anchor": anchors[i], "head": heads[int(obs.cell_head[i])]}
                if len(probs_by) > 1:
                    d["probs"] = {k: _jsonf(v[i]) for k, v in probs_by.items()}
                moves.append(d)
            out["moves"] = moves
            out["n_legal"] = len(moves)
            out["entropy"] = _jsonf(norm_entropy(p))
            out["uniform_prob"] = _jsonf(1.0 / len(moves))
            out["top1_prob"] = _jsonf(float(p.max()))
            hm: dict[str, float] = {}
            for i, h in enumerate(obs.cell_head):
                hm[heads[int(h)]] = hm.get(heads[int(h)], 0.0) + float(p[i])
            out["heads"] = {k: _jsonf(v) for k, v in hm.items()} if len(hm) > 1 else {}
            if chosen_move is not None:
                want_k = move_key(chosen_move)
                for i, m in enumerate(obs.moves):
                    if move_key(m) == want_k:
                        out["chosen"] = f"m{i}"
                        break
        out["values"] = self.final_values(state) if terminal else \
            ({} if chance else self.viewer_values(replies[primary], seat, n))
        if len(replies) > 1:
            out["values_by_model"] = {k: self.viewer_values(r, seat, n)
                                      for k, r in replies.items()}
        out["heuristic"] = self.heuristic(state, seat, ply)
        ex: list[dict[str, Any]] = []
        fn = getattr(getattr(self.gm, "hooks", None), "analyzer_extras", None)
        if extras and fn is not None:
            outputs = {"replies": replies, "probs": {k: v.tolist() for k, v in probs_by.items()},
                       "values": out["values"]}
            raw = fn(state, seat, outputs) if _hook_arity(fn) >= 3 else fn(state, seat)
            ex = normalize_extras(raw)
        out["extras"] = ex
        out["mass"] = {a: _jsonf(v) for a, v in sorted(mass_by_anchor(out["moves"]).items())}
        return out

    # ------------------------------------------------------------------ saliency
    def saliency(self, state: Any, seat: int, model: str, *, stream: str | None = None,
                 max_rows: int = SALIENCY_MAX_ROWS, n: int | None = None) -> dict[str, Any]:
        """Occlusion saliency of `seat`'s value: each row of every
        'entities:*' tensor of the seat's information-set encoding is zeroed
        in turn and delta = value(base) - value(row zeroed), in the SEAT's
        terms: > 0 means the entity supports the seat's value. 'prob' streams
        in logit units, others in game units. One batched forward of
        1 + min(rows, max_rows) value requests; rows past the budget are
        reported, not computed. Rows map to board anchors through the
        anchor_of_entity(state, seat, tensor, row) hook; 'heat' sums deltas
        per anchor (rows without one are listed in 'items' only)."""
        seat = int(seat)
        n = self._n(state, n)
        stream = self.gm.primary_stream if stream is None else str(stream)
        kinds = {s.name: s.kind for s in self.gm.streams}
        if stream not in kinds:
            raise SchemaError(f"saliency: unknown stream {stream!r}; have {sorted(kinds)}")
        units = "logit" if kinds[stream] == "prob" else "units"
        out: dict[str, Any] = {"for_seat": seat, "model": str(model), "stream": stream,
                               "units": units, "method": "occlusion:zero-row", "base": None,
                               "items": [], "heat": {}, "peak": 0.0, "n_rows": 0,
                               "n_forwards": 0, "truncated": 0}
        if state.is_terminal() or int(state.current_player) == CHANCE_PLAYER:
            out["reason"] = "terminal" if state.is_terminal() else "chance node"
            return out
        obs = observe(self.gm, state, seat, with_moves=False)
        rows = [(t.name, r) for t in self.gm.encoder.schema.tensors
                if (t.role or "").startswith("entities:") and t.name in obs.enc
                for r in range(int(np.asarray(obs.enc[t.name]).shape[0]))]
        out["n_rows"] = len(rows)
        budget = max(0, int(max_rows))
        out["truncated"] = max(0, len(rows) - budget)
        rows = rows[:budget]
        reqs = [InferRequest(model, obs.enc, obs.legal, want="value",
                             player_count=obs.num_players)]
        for name, r in rows:
            enc = dict(obs.enc)
            a = np.array(enc[name], copy=True)
            a[r] = 0
            enc[name] = a
            reqs.append(InferRequest(model, enc, obs.legal, want="value",
                                     player_count=obs.num_players))
        reps = self.forward(model, reqs)
        if len(reps) != len(reqs):
            raise SchemaError(f"saliency: {len(reps)} replies for {len(reqs)} requests")
        out["n_forwards"] = len(reqs)
        raw = []
        for rep in reps:
            v = self.viewer_values(rep, seat, n).get(stream, {}).get(seat)
            if v is None:
                raise SchemaError(f"saliency: model {model!r} gives no {stream!r} value")
            raw.append(float(v))
        vals = [_logit(v) for v in raw] if units == "logit" else raw
        out["base"] = _jsonf(raw[0])
        fn = getattr(getattr(self.gm, "hooks", None), "anchor_of_entity", None)
        items, heat = [], {}
        for (name, r), v in zip(rows, vals[1:]):
            d = vals[0] - v
            anchor = fn(state, seat, name, r) if fn is not None else None
            anchor = None if anchor is None else str(anchor)
            items.append({"tensor": name, "row": int(r), "anchor": anchor, "delta": _jsonf(d)})
            if anchor is not None:
                heat[anchor] = heat.get(anchor, 0.0) + d
        items.sort(key=lambda it: -abs(it["delta"]))
        out["items"] = items
        out["heat"] = {a: _jsonf(v) for a, v in sorted(heat.items())}
        out["peak"] = _jsonf(max((abs(v) for v in heat.values()), default=0.0))
        return out

    # ------------------------------------------------------------------ series
    def value_series(self, states: Sequence[Any], seat: int, model: str, *,
                     n: int | None = None) -> list[dict[str, dict[int, float]]]:
        """Viewer-term values of `seat` at each state, one batched forward
        (value-only requests on the seat's information set); terminal
        states give their returns."""
        out: list[Any] = [None] * len(states)
        reqs, idx = [], []
        for i, st in enumerate(states):
            if st.is_terminal():
                out[i] = self.final_values(st)
                continue
            if int(st.current_player) == CHANCE_PLAYER:
                continue                            # an explicit chance node: no value (None)
            o = observe(self.gm, st, int(seat), with_moves=False)
            reqs.append(InferRequest(model, o.enc, o.legal, want="value",
                                     player_count=o.num_players))
            idx.append(i)
        if reqs:
            reps = self.forward(model, reqs)
            if len(reps) != len(reqs):
                raise SchemaError(f"Analyzer: {len(reps)} replies for {len(reqs)} requests")
            for i, r in zip(idx, reps):
                out[i] = self.viewer_values(r, seat, self._n(states[i], n))
        return out


__all__ = ["Analyzer", "norm_entropy", "primary_anchor", "mass_by_anchor", "mass_overlay",
           "normalize_extras", "saliency_overlay", "SALIENCY_MAX_ROWS"]
