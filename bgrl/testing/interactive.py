"""Interactive-play conformance checks: group 'interactive', registered into bgrl.testing.conformance on
import (the kit imports this module the first time its checks are listed or
run, so nobody has to).

  T14 trace neutrality      engine trace off vs on: same legal lists,
                            digests, returns and rng stream states
  T15 hidden information    trajectory form: for a principal at ply k, an
                            alternative history that differs only in moves
                            the principal cannot know (checked with the
                            encoder: encode(state_k, seat) identical) must
                            give byte-identical payloads -- snapshot, text,
                            log, history, error messages; hidden_tokens and
                            the seed never appear
  T17 save / load           round trip, load(ply=k), branch + replay ==
                            head, variations preserved, a corrupted ply
                            reported at that ply
  T18 undo                  normal mode never crosses an engine-flagged ply
                            or another controller's ply; state after undo
                            == state_at(ply - 1); diagnostic mode undoes
                            anything
  T19 session drive         a random client finishes games through
                            LocalClient and through the CLI (--local,
                            scripted stdin) with identical GameLogs; two
                            threads stepping one manual session: one wins,
                            the other gets stale_version
  T20 purity                observing consumes no randomness (engine
                            streams, numpy global state); describe_move
                            total over legal moves, every viewer and form;
                            the text fallback renders in every phase
  T16 anchors               every anchor-path prefix exists in the render;
                            anchors inside the frame; size constant per
                            (spec, ViewSpec) over 3 games
  T22 HTTP security         bad Host, secret, token, save name, non-JSON,
                            oversized body, cross Origin, unlisted controller
T21 (the external agent protocol) is not part of this group.

A game without interactive hooks (no describe_move) gets "not applicable"
for the whole group. Sessions run with all slots 'external:human' driven by
the host principal (seeded random moves), capability probing skipped
(Capabilities()), runs_root in a temporary directory. numpy only.
"""

from __future__ import annotations

import io
import json
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np

from bgrl.core.game import CHANCE_PLAYER
from bgrl.core.gamelog import canonical_json
from bgrl.core.play import game_path
from bgrl.testing.conformance import (CheckResult, KitConfig, _Fails, _na, _rng, _small,
                                      _specs, register_check)

F04 = "interactive contract"
SVG_NS = "http://www.w3.org/2000/svg"   # contains "2000": not a seed leak


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _applicable(gm: Any) -> str | None:
    if getattr(gm.hooks, "describe_move", None) is None:
        return "the game has no interactive hooks (describe_move)"
    return None


@contextmanager
def _root() -> Iterator[str]:
    with tempfile.TemporaryDirectory(prefix="bgrl_t1x_") as d:
        yield d


def infoset_forward(gm: Any) -> Any:
    """A deterministic stand-in model (no torch): priors and values are a
    hash of the request's encoding + legal masks only, so anything an
    Analyzer payload derives from it is a function of the seat's
    information set. T15 uses it to cover diagnostics payloads."""
    import hashlib
    streams = [s.name for s in gm.streams]

    def fwd(model_id: str, requests: list) -> list:
        out = []
        for r in requests:
            h = hashlib.sha256(str(model_id).encode())
            for k in sorted(r.enc):
                a = np.ascontiguousarray(np.asarray(r.enc[k]))
                h.update(f"{k}|{a.dtype}|{a.shape}".encode())
                h.update(a.tobytes())
            for k in sorted(r.legal or {}):
                h.update(k.encode() + np.packbits(np.asarray(r.legal[k], dtype=bool)).tobytes())
            g = np.random.default_rng(int.from_bytes(h.digest()[:8], "little"))
            pri = None
            if r.want != "value":
                pri = {}
                for k, m in (r.legal or {}).items():
                    m = np.asarray(m, dtype=bool).ravel()
                    p = (g.random(m.size) + 0.05) * m
                    pri[k] = (p / p.sum() if p.sum() > 0 else p).astype(np.float32)
            out.append({"priors": pri, "values": {s: float(g.random()) for s in streams}})
        return out
    return fwd


T15_MODEL = "t15:infoset-hash"


def _session(gm: Any, spec: dict, seed: int, root: str, slots: tuple[str, ...] | None = None,
             play_mode: str = "normal"):
    from bgrl.play.session import Session
    from bgrl.play.types import Capabilities, Playback, SessionSettings
    n = gm.num_players(spec)
    st = SessionSettings(spec=dict(spec), seed=int(seed),
                         slots=slots or ("external:human",) * n, play_mode=play_mode,
                         playback=Playback("manual", 0))
    return Session(gm, st, runs_root=root, capabilities=Capabilities(),
                   forward=infoset_forward(gm), analysis_models=(T15_MODEL,))


def _step(sess: Any, rng: np.random.Generator) -> bool:
    """One decision by whoever is awaited (host drives external seats with a
    random legal move; agents are stepped); False when the game is over."""
    snap = sess.observe(sess.host).snapshot
    if snap.over is not None or snap.awaiting.kind in ("over", "crashed"):
        return False
    if snap.awaiting.kind == "agent":
        sess.step_agent(sess.host, snap.version, n=1)
        return True
    v = snap.legal[int(rng.integers(len(snap.legal)))]
    sess.submit(sess.host, v.id, snap.version)
    return True


def _engine_moves(sess: Any) -> list[Any]:
    h = sess.history
    return [h.engine_move(i) for i in range(h.head_ply)]


def _digest(state: Any) -> str:
    from bgrl.play.hooks import digest
    return canonical_json(digest(state))


def _rng_states(state: Any) -> str:
    streams = getattr(state, "_streams", {}) or {}
    return canonical_json({k: g.bit_generator.state for k, g in sorted(streams.items())})


def _first_diff(a: Any, b: Any, path: str = "") -> str:
    if type(a) is not type(b):
        return f"{path or '<root>'}: {type(a).__name__} vs {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}.{k}: present on one side only"
            if a[k] != b[k]:
                return _first_diff(a[k], b[k], f"{path}.{k}")
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y:
                return _first_diff(x, y, f"{path}[{i}]")
    return f"{path or '<root>'}: {str(a)[:120]!r} vs {str(b)[:120]!r}"


def _payload(sess: Any, p: Any) -> dict[str, Any]:
    """Everything principal p can receive, as plain JSON."""
    from bgrl.play.types import PlayError
    obs = sess.observe(p, forms=("json", "text", "text_delta"))
    out = {"snapshot": obs.snapshot.to_json(), "text": obs.forms.get("text"),
           "text_delta": obs.forms.get("text_delta"),
           "log": [e.to_json() for e in sess.log(p)["events"]],
           "history": sess.history_view(p)}
    try:
        sess.submit(p, "zz-not-a-move", obs.snapshot.version)
        out["illegal_ref"] = "accepted?!"
    except PlayError as e:
        out["illegal_ref"] = e.to_json()
    try:                                         # Analyzer payload
        out["diagnostics"] = sess.diagnostics(p)
    except PlayError as e:
        out["diagnostics"] = e.to_json()
    if sess.hooks.has_render:                    # render, anchors, tooltips (T15)
        from bgrl.render.svg import canonical
        r = sess.render(p, layer="full", overlays=("last_move", "recent", "mass"))
        out["render"] = canonical(r.data)
        out["anchors"] = sorted(r.anchors)
        out["describe_anchor"] = {a: sess.describe_anchor(p, a) for a in sorted(r.anchors)}
        out["queries"] = _query_payload(sess, p, r.anchors)
    return json.loads(json.dumps(out, sort_keys=True, default=str))


QUERY_ANCHORS = 8


def _query_payload(sess: Any, p: Any, anchors: Any) -> dict[str, Any]:
    """{query: {anchor: result | error envelope}} for every registered
    query on the first QUERY_ANCHORS matching render anchors (T15
    compares it across hidden histories, T20 checks it is pure)."""
    from bgrl.play.types import PlayError
    out: dict[str, Any] = {}
    for q in sess.query_list():
        hits = [a for a in sorted(anchors) if a.startswith(q["anchor_prefix"])]
        res: dict[str, Any] = {}
        for a in hits[:QUERY_ANCHORS]:
            try:
                res[a] = sess.query(p, q["name"], a)
            except PlayError as e:
                res[a] = e.to_json()
        out[q["name"]] = res
    return out


def _budget(kit: KitConfig, t0: float, frac: float = 1.0) -> bool:
    return time.monotonic() - t0 < kit.max_seconds * frac


# ----------------------------------------------------------------------------
# T14 trace neutrality
# ----------------------------------------------------------------------------
def check_t14(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T14", why, t0)
    fails = _Fails()
    games = 0
    for i, (fam, spec) in enumerate(_specs(gm, kit, "T14", _small(kit, 10), 1)):
        seed = 1000 + i
        a = gm.new_state(dict(spec), seed, gm.config_cls())
        b = gm.new_state(dict(spec), seed, gm.config_cls())
        b.trace = []
        rng = _rng(kit, "T14", str(i))
        ply = 0
        while not a.is_terminal() and ply < 2000:
            if a.current_player == CHANCE_PLAYER:
                break
            la, lb = list(a.legal_moves()), list(b.legal_moves())
            if canonical_json(la) != canonical_json(lb) or _digest(a) != _digest(b) \
                    or _rng_states(a) != _rng_states(b):
                fails.add(f"T14: trace on/off diverged at ply {ply} (spec {spec}, seed {seed}): "
                          f"the engine trace must not change legal moves, the digest or rng "
                          f"use [{F04} T14]")
                break
            m = la[int(rng.integers(len(la)))]
            a.apply(m)
            b.apply(m)
            ply += 1
        else:
            ra, rb = a.returns(), b.returns()
            if canonical_json({k: list(map(float, v)) for k, v in (ra or {}).items()}) != \
                    canonical_json({k: list(map(float, v)) for k, v in (rb or {}).items()}):
                fails.add(f"T14: returns differ with the trace on (spec {spec}, seed {seed}) "
                          f"[{F04} T14]")
        games += 1
    return fails.result("T14", {"games": games, "seconds": round(time.monotonic() - t0, 2)})


# ----------------------------------------------------------------------------
# T15 hidden information (trajectory form)
# ----------------------------------------------------------------------------
def _encode_eq(gm: Any, a: Any, b: Any, seat: int) -> bool:
    ea, eb = gm.encoder.encode(a, seat), gm.encoder.encode(b, seat)
    return set(ea) == set(eb) and all(np.array_equal(np.asarray(ea[k]), np.asarray(eb[k]))
                                      for k in ea)


def _is_legal(state: Any, move: Any) -> bool:
    want = canonical_json(move)
    return any(canonical_json(x) == want for x in state.legal_moves())


def _same_observations(gm: Any, spec: dict, seed_a: int, moves_a: list[Any], seed_b: int,
                       moves_b: list[Any], seats: list[int]) -> bool:
    """Every seat in `seats` has identical encodings at EVERY ply 0..k of
    the two histories (its whole observation sequence, not just the
    position at k: an encoder describes the current position, so equal
    encodings at k alone can hide different public pasts)."""
    a = gm.new_state(dict(spec), seed_a, gm.config_cls())
    b = gm.new_state(dict(spec), seed_b, gm.config_cls())
    for i in range(len(moves_a) + 1):
        if a.is_terminal() != b.is_terminal():
            return False
        if not a.is_terminal() and not all(_encode_eq(gm, a, b, s) for s in seats):
            return False
        if i == len(moves_a):
            return True
        if not _is_legal(b, moves_b[i]):
            return False
        a.apply(moves_a[i])
        b.apply(moves_b[i])
    return True


def _replay(gm: Any, spec: dict, seed: int, moves: list[Any]) -> Any | None:
    s = gm.new_state(dict(spec), seed, gm.config_cls())
    for m in moves:
        if s.is_terminal() or not _is_legal(s, m):
            return None
        s.apply(m)
    return s


def _visible_to(vis: Any, seats: list[int]) -> bool:
    """True when a move with visibility `vis` is shown to every seat in
    `seats` (then no other move can look the same to them)."""
    if vis == "public":
        return True
    if isinstance(vis, dict):
        return set(seats) <= set(vis.get("seats", ()))
    return False                                       # 'reveal_later': hidden for now


def _visibilities(gm: Any, hooks: Any, spec: dict, seed: int, moves: list[Any]) -> list[Any]:
    """hooks.move_visibility of every recorded move (one replay)."""
    s = gm.new_state(dict(spec), seed, gm.config_cls())
    out = []
    for m in moves:
        out.append(hooks.move_visibility(s, m))
        s.apply(m)
    return out


def _alternatives(gm: Any, spec: dict, seed: int, moves: list[Any], seats: list[int], k: int,
                  hide_from: list[int], rng: np.random.Generator, limit: int,
                  vis: list[Any] | None = None, deadline: float | None = None
                  ) -> list[list[Any]]:
    """Move lists of length k that differ from moves[:k] in one ply whose
    mover is NOT in hide_from, such that every seat in hide_from has the
    same encoding at ply k (its information set is unchanged). Plies whose
    move is visible to every seat in hide_from (`vis`, from
    move_visibility) are skipped: changing a move the principal sees can
    never be indistinguishable. Stops at `deadline` (time.monotonic)."""
    cands = [j for j in range(k) if seats[j] not in hide_from and seats[j] != CHANCE_PLAYER
             and not (vis is not None and _visible_to(vis[j], hide_from))]
    if not cands:
        return []
    true_k = _replay(gm, spec, seed, moves[:k])
    if true_k is None:
        return []
    out: list[list[Any]] = []
    rng.shuffle(cands)
    for j in cands:
        if deadline is not None and time.monotonic() > deadline:
            break
        st = _replay(gm, spec, seed, moves[:j])
        if st is None:
            continue
        others = [m for m in st.legal_moves() if canonical_json(m) != canonical_json(moves[j])]
        rng.shuffle(others)
        for alt in others:
            if deadline is not None and time.monotonic() > deadline:
                break
            cand = moves[:j] + [alt] + moves[j + 1:k]
            alt_k = _replay(gm, spec, seed, cand)
            if alt_k is None or alt_k.is_terminal() != true_k.is_terminal():
                continue
            if _same_observations(gm, spec, seed, moves[:k], seed, cand, hide_from):
                out.append(cand)
                break
        if len(out) >= limit:
            break
    return out


def _seed_alternatives(gm: Any, spec: dict, seed: int, moves: list[Any], k: int,
                       hide_from: list[int], limit: int, tries: int = 300) -> list[int]:
    """Other seeds under which moves[:k] replay and every seat in hide_from
    has the same encoding at ply k: hidden SETUP (deal, deck order) differs,
    the principal's information does not."""
    true_k = _replay(gm, spec, seed, moves[:k])
    if true_k is None:
        return []
    out = []
    for s2 in range(seed + 1, seed + 1 + tries):
        alt_k = _replay(gm, spec, s2, moves[:k])
        if alt_k is None or alt_k.is_terminal() != true_k.is_terminal():
            continue
        # (no "digest differs" filter: digests may omit hidden cards, e.g. Kuhn)
        if _same_observations(gm, spec, seed, moves[:k], s2, moves[:k], hide_from):
            out.append(s2)
            if len(out) >= limit:
                break
    return out


def _strip_seed(payload: dict) -> dict:
    """The seed fingerprint names the game (shown to everyone by design);
    seed alternatives differ in it and nothing else may differ."""
    p = json.loads(json.dumps(payload))
    p.get("snapshot", {}).pop("seed_fingerprint", None)
    return p


def check_t15(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T15", why, t0)
    if not gm.hidden_info:
        return _na("T15", "perfect-information game (nothing to hide)", t0)
    from bgrl.play.hooks import Hooks
    hooks = Hooks(gm)
    fails = _Fails()
    n_cmp = n_points = n_res = n_skipped_public = 0
    point_s = max(5.0, kit.max_seconds / 20)       # time cap per alternative search
    with _root() as root:
        for gi, (fam, spec) in enumerate(_specs(gm, kit, "T15", _small(kit, 3), 1)):
            if not _budget(kit, t0):
                break
            seed = 2000 + gi
            rng = _rng(kit, "T15", str(gi))
            base = _session(gm, spec, seed, root)
            try:
                while _step(base, rng):
                    pass
                moves = _engine_moves(base)
                seats = [base.history.plies[i].seat for i in range(len(moves))]
            finally:
                base.close()
            n = gm.num_players(spec)
            vis = _visibilities(gm, hooks, spec, seed, moves)
            plies = sorted(set(int(x) for x in rng.choice(len(moves), size=min(6, len(moves)),
                                                           replace=False))) if moves else []
            seed_search = True
            for k in plies:
                if not _budget(kit, t0):
                    break
                principals = [(f"slot{s}", [s]) for s in range(n)] + \
                    [("spectator", list(range(n)))]
                n_res += _resample_compare(gm, spec, seed, moves[:k], principals, rng, fails, k)
                for pid, hide in principals:
                    if all(_visible_to(vis[j], hide) for j in range(k)
                           if seats[j] not in hide and seats[j] != CHANCE_PLAYER):
                        n_skipped_public += 1
                    alts = [(seed, c) for c in
                            _alternatives(gm, spec, seed, moves, seats, k, hide, rng, limit=2,
                                          vis=vis, deadline=time.monotonic() + point_s)]
                    if seed_search:
                        found = _seed_alternatives(gm, spec, seed, moves, k, hide, limit=2)
                        seed_search = bool(found)      # a fruitless search is not retried
                        alts += [(s2, moves[:k]) for s2 in found]
                    if not alts:
                        continue
                    n_points += 1
                    ref_s = _session(gm, spec, seed, root)
                    try:
                        for m in moves[:k]:
                            ref_s.submit(ref_s.host, m, ref_s.version)
                        p = ref_s.principals[pid]
                        ref = _payload(ref_s, p)
                        text = canonical_json(ref)
                        st = ref_s.history.state
                        toks = set()
                        for s in (hide if pid != "spectator" else range(n)):
                            toks |= set(hooks.hidden_tokens(st, s))
                        for t in sorted(toks):
                            if t and t in text:
                                fails.add(f"T15 hidden_tokens: {t!r} (hidden from {pid}) appears "
                                          f"in its payload at ply {k}, spec {spec} "
                                          f"[{F04} T15: hidden information]")
                        if str(ref_s.seed) in text.replace(SVG_NS, ""):
                            fails.add(f"T15: the session seed appears in {pid}'s payload at "
                                      f"ply {k} [{F04} T15]")
                    finally:
                        ref_s.close()
                    for alt_seed, cand in alts:
                        alt_s = _session(gm, spec, alt_seed, root)
                        try:
                            for m in cand:
                                alt_s.submit(alt_s.host, m, alt_s.version)
                            got = _payload(alt_s, alt_s.principals[pid])
                        finally:
                            alt_s.close()
                        n_cmp += 1
                        want = ref
                        if alt_seed != seed:
                            got, want = _strip_seed(got), _strip_seed(ref)
                        if got != want:
                            fails.add(f"T15 leak: {pid} at ply {k} sees a difference between "
                                      f"two histories it cannot tell apart (same encoding): "
                                      f"{_first_diff(want, got)}; spec {spec}, seed {seed} "
                                      f"vs {alt_seed} "
                                      f"[{F04} T15: hidden information]")
                            break
    stats = {"points": n_points, "comparisons": n_cmp, "resample_comparisons": n_res,
             "public_skips": n_skipped_public, "seconds": round(time.monotonic() - t0, 2)}
    note = ""
    if n_points == 0:
        stats["alternatives"] = "not exercised"
        note = ("alternative-history search NOT EXERCISED: no indistinguishable history was "
                "found" + (" (every earlier move was visible to the principal)"
                           if n_skipped_public else "")
                + "; only the resample comparisons and hidden_tokens tested anything")
    return fails.result("T15", stats, note)


def _state_payload(gm: Any, hooks: Any, state: Any, seats: list[int], n: int | None = None
                   ) -> dict[str, Any]:
    """What a principal holding `seats` receives that is a function of the
    state alone: view_json, prompt, legal labels / notations / paths (when
    it is to move), render (canonical SVG + anchor ids), describe_anchor
    of every anchor and the seat's Analyzer payload."""
    viewer = seats[0] if len(seats) == 1 else None
    out: dict[str, Any] = {"view": hooks.view_json(state, viewer),
                           "prompt": hooks.prompt(state, viewer)}
    if viewer is not None and not state.is_terminal() and int(state.current_player) == viewer:
        views, _ = hooks.legal_views(state, viewer)
        out["legal"] = [v.to_json() for v in views]
    if viewer is not None:                       # the seat's Analyzer payload
        from bgrl.play.analyzer import Analyzer
        out["diagnostics"] = Analyzer(gm, infoset_forward(gm), hooks=hooks).position(
            state, viewer, [T15_MODEL], n=n)
    if hooks.has_render:
        from bgrl.render.output import ViewSpec
        from bgrl.render.svg import canonical
        vs = ViewSpec(viewer={"kind": "seat" if viewer is not None else "spectator",
                              "seats": list(seats) if viewer is not None else []})
        r = hooks.render(state, vs)
        out["render"] = canonical(r.data)
        out["anchors"] = sorted(r.anchors)
        out["describe_anchor"] = {a: hooks.describe_anchor(state, a, viewer)
                                  for a in sorted(r.anchors)}
    return json.loads(json.dumps(out, sort_keys=True, default=str))


def _resample_compare(gm: Any, spec: dict, seed: int, moves: list[Any], principals: list,
                      rng: np.random.Generator, fails: Any, k: int, reps: int = 2) -> int:
    """For card games: re-deal the hidden cards consistent
    with the principal's information (resample_hidden for the principal's
    own seat; for the spectator, for every seat in turn) and require the
    state-derived payload to be unchanged. Covers games whose moves are all
    public, where move substitution and seed search find no
    alternative history. Returns the number of comparisons."""
    st = _replay(gm, spec, seed, moves)
    if st is None or not callable(getattr(st, "resample_hidden", None)):
        return 0
    from bgrl.play.hooks import Hooks
    hooks = Hooks(gm)
    n = 0
    for pid, hide in principals:
        seats = [] if pid == "spectator" else list(hide)
        want = _state_payload(gm, hooks, st, seats or [], gm.num_players(spec))
        for _ in range(reps):
            alt = st
            for s in (seats or range(gm.num_players(spec))):
                alt = alt.resample_hidden(int(s), np.random.default_rng(int(rng.integers(2**31))))
            got = _state_payload(gm, hooks, alt, seats or [], gm.num_players(spec))
            n += 1
            if got != want:
                fails.add(f"T15 leak (resample): {pid} at ply {k}: re-dealing cards it cannot "
                          f"see changes {_first_diff(want, got)}; spec {spec}, seed {seed} "
                          f"[{F04} T15: hidden information]")
                break
    return n


# ----------------------------------------------------------------------------
# T17 save / load
# ----------------------------------------------------------------------------
def check_t17(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T17", why, t0)
    from bgrl.play.types import PlayError
    fails = _Fails()
    games = 0
    with _root() as root:
        for gi, (fam, spec) in enumerate(_specs(gm, kit, "T17", _small(kit, 4), 1)):
            if not _budget(kit, t0):
                break
            seed, rng = 3000 + gi, _rng(kit, "T17", str(gi))
            a = _session(gm, spec, seed, root, play_mode="diagnostic")
            b = c = None
            try:
                while _step(a, rng):
                    pass
                head = a.history.head_ply
                if head < 2:
                    continue
                games += 1
                where = f"spec {spec}, seed {seed}"
                glog = a.save(a.host).to_json()
                b = _session(gm, spec, seed + 1, root)
                b.load(b.host, glog)
                if _digest(b.history.state) != _digest(a.history.state):
                    fails.add(f"T17: save/load round trip changed the head digest ({where}) "
                              f"[{F04} T17]")
                k = int(rng.integers(1, head))
                b.load(b.host, glog, ply=k)
                if _digest(b.history.state) != _digest(a.history.state_at(k)):
                    fails.add(f"T17: load(ply={k}) != state_at({k}) ({where}) [{F04} T17]")
                # branch(k) + the same moves == head; the old line is a variation
                moves = _engine_moves(a)
                before = _digest(a.history.state)
                ret_before = canonical_json(a.observe(a.host).snapshot.over.to_json()
                                            if a.observe(a.host).snapshot.over else None)
                a.branch(a.host, k, a.version)
                for m in moves[k:]:
                    a.submit(a.host, m, a.version)
                snap = a.observe(a.host).snapshot
                if _digest(a.history.state) != before or \
                        canonical_json(snap.over.to_json() if snap.over else None) != ret_before:
                    fails.add(f"T17: branch({k}) + the same moves != the old head ({where}) "
                              f"[{F04} T17]")
                var = a.history.list_variations()
                if not var:
                    fails.add(f"T17: branch({k}) kept no variation ({where}) [{F04} T17]")
                glog2 = a.save(a.host).to_json()
                c = _session(gm, spec, seed + 2, root)
                c.load(c.host, glog2)
                if canonical_json([(v["at_ply"], v["length"]) for v in c.history.list_variations()]) \
                        != canonical_json([(v["at_ply"], v["length"]) for v in var]):
                    fails.add(f"T17: variations not preserved by save/load ({where}) "
                              f"[{F04} T17]")
                # a corrupted ply is reported at that ply
                j = int(rng.integers(0, head))
                bad = json.loads(json.dumps(glog))
                st = _replay(gm, spec, int(glog["seed"]), moves[:j])
                others = [m for m in st.legal_moves()
                          if canonical_json(m) != canonical_json(moves[j])] if st else []
                if others:
                    from bgrl.core.records import move_to_json
                    bad["plies"][j]["move"] = move_to_json(others[0])
                    try:
                        c.load(c.host, bad)
                        fails.add(f"T17: a corrupted move at ply {j} loaded without error "
                                  f"({where}) [{F04} T17]")
                    except PlayError as e:
                        rep = (e.details or {}).get("report") or e.details or {}
                        got = rep.get("ply") if isinstance(rep, dict) else None
                        if got != j:
                            fails.add(f"T17: a corrupted move at ply {j} was reported at ply "
                                      f"{got!r} ({where}; details {str(e.details)[:200]}) "
                                      f"[{F04} T17]")
            finally:
                for s in (a, b, c):
                    if s is not None:
                        s.close()
    return fails.result("T17", {"games": games, "seconds": round(time.monotonic() - t0, 2)})


# ----------------------------------------------------------------------------
# T18 undo
# ----------------------------------------------------------------------------
def _max_normal_depth(sess: Any, seats: frozenset) -> int:
    h, d = sess.history, 0
    for i in range(h.head_ply - 1, -1, -1):
        rec = h.plies[i]
        if rec.seat not in seats or rec.blocks_undo:
            break
        d += 1
    return d


def check_t18(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T18", why, t0)
    fails = _Fails()
    checks = games = 0
    with _root() as root:
        for gi, (fam, spec) in enumerate(_specs(gm, kit, "T18", _small(kit, 4), 1)):
            if not _budget(kit, t0):
                break
            seed, rng = 4000 + gi, _rng(kit, "T18", str(gi))
            n = gm.num_players(spec)
            slots = ("external:human",) + ("bot:random",) * (n - 1)
            s = _session(gm, spec, seed, root, slots=slots)
            try:
                me = s.principal_for_slot(0)
                games += 1
                while _step(s, rng):
                    d = s.undo_depth(me)
                    mx = _max_normal_depth(s, me.seats)
                    checks += 1
                    if d > mx:
                        fails.add(f"T18: normal-mode undo depth {d} crosses an engine-flagged "
                                  f"ply or another controller's ply (allowed {mx}) at ply "
                                  f"{s.history.head_ply}, spec {spec} [{F04} T18]")
                        break
                    if d >= 1:
                        k = s.history.head_ply
                        want = _digest(s.history.state_at(k - 1))
                        m = s.history.engine_move(k - 1)
                        s.undo(me, s.version)
                        if _digest(s.history.state) != want:
                            fails.add(f"T18: state after undo != state_at({k - 1}) (spec "
                                      f"{spec}) [{F04} T18]")
                            break
                        s.submit(me, m, s.version)             # play it again
                # diagnostic mode: anything can be undone
                s.set(s.host, s.version, play_mode="diagnostic")
                head = s.history.head_ply
                d = s.undo_depth(s.host)
                n_chance = sum(1 for r in s.history.plies if r.seat == CHANCE_PLAYER)
                if d < head - n_chance:
                    fails.add(f"T18: diagnostic undo depth {d} < {head - n_chance} decision "
                              f"plies (spec {spec}) [{F04} T18]")
                elif head:
                    want = _digest(s.history.state_at(head - 1))
                    s.undo(s.host, s.version)
                    if _digest(s.history.state) != want:
                        fails.add(f"T18: diagnostic undo != state_at({head - 1}) (spec {spec}) "
                                  f"[{F04} T18]")
            finally:
                s.close()
    return fails.result("T18", {"games": games, "undo_checks": checks,
                                "seconds": round(time.monotonic() - t0, 2)})


# ----------------------------------------------------------------------------
# T19 session drive
# ----------------------------------------------------------------------------
def _comparable(glog: dict) -> str:
    keep = {k: glog.get(k) for k in ("game", "spec", "seed", "result", "slots")}
    keep["moves"] = [p.get("move") for p in glog.get("plies", [])]
    return canonical_json(keep)


def check_t19(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T19", why, t0)
    from bgrl.play.client import LocalClient
    from bgrl.play.manager import AUTOSAVE, SessionManager
    from bgrl.play.types import Playback, PlayError, SessionSettings
    fails = _Fails()
    path = game_path(gm)
    games = cli_games = 0
    notes = []
    with _root() as root:
        for gi, (fam, spec) in enumerate(_specs(gm, kit, "T19", _small(kit, 3), 1)):
            if not _budget(kit, t0):
                break
            seed, rng = 5000 + gi, _rng(kit, "T19", str(gi))
            n = gm.num_players(spec)
            slots = ("external:human",) + ("bot:random",) * (n - 1)
            mgr = SessionManager(gm, game=path, runs_root=f"{root}/lc{gi}", reaper_interval_s=None,
                                 resume=False)
            ids: list[str] = []
            try:
                cr = mgr.create(SessionSettings(spec=dict(spec), seed=seed, slots=slots,
                                                playback=Playback("manual", 0)))
                c = LocalClient(cr.session, cr.session.host, mgr.session_dir(cr.sid))
                for _ in range(5000):
                    snap = c.state()
                    if snap.over is not None:
                        break
                    if snap.awaiting.kind == "agent":
                        c.ai(None)
                        continue
                    v = snap.legal[int(rng.integers(len(snap.legal)))]
                    ids.append(v.id)
                    c.move(v.id)
                games += 1
                if c.state().over is None:
                    fails.add(f"T19: the LocalClient game did not finish (spec {spec}) "
                              f"[{F04} T19]")
                    continue
                local_log = cr.session.save(cr.session.host).to_json()
            finally:
                mgr.shutdown()
            if path is None or ":" not in path:
                notes.append("CLI part skipped (game not bound to module:attr)")
                continue
            from bgrl.play.cli import main as cli_main
            out = io.StringIO()
            croot = f"{root}/cli{gi}"
            code = cli_main(["--game", path, "--spec", json.dumps(spec), "--seed", str(seed),
                             "--seat", "0", "--vs", "bot:random", "--runs-root", croot,
                             "--exit-on-error"],
                            stdin=io.StringIO("".join(f"move {i}\n" for i in ids)), stdout=out)
            cli_games += 1
            import pathlib
            autos = list(pathlib.Path(croot, "sessions").glob(f"*/{AUTOSAVE}"))
            if code != 0 or len(autos) != 1:
                fails.add(f"T19: the scripted CLI game failed (exit {code}): "
                          f"{out.getvalue()[-300:]!r} [{F04} T19]")
                continue
            cli_log = json.loads(autos[0].read_text(encoding="utf-8"))
            if _comparable(cli_log) != _comparable(local_log):
                fails.add(f"T19: the CLI and LocalClient GameLogs differ for the same seed and "
                          f"moves: {_first_diff(json.loads(_comparable(local_log)), json.loads(_comparable(cli_log)))} "
                          f"[{F04} T19]")
        # two threads stepping one manual session
        fam, spec = _specs(gm, kit, "T19c", 1, 0)[0] if gm.spec_generators else ("", {})
        n = gm.num_players(spec)
        s = _session(gm, spec, 5999, root, slots=("bot:random",) * n)
        try:
            v = s.version
            bar = threading.Barrier(2)
            res: list[str] = []

            def go() -> None:
                bar.wait()
                try:
                    s.step_agent(s.host, v, n=1)
                    res.append("ok")
                except PlayError as e:
                    res.append(e.code)
            ts = [threading.Thread(target=go) for _ in range(2)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(30)
            if sorted(res) != ["ok", "stale_version"]:
                fails.add(f"T19: two threads stepping one manual session gave {res}; expected "
                          f"one success and one stale_version [{F04} T19]")
        finally:
            s.close()
    return fails.result("T19", {"games": games, "cli_games": cli_games,
                                "seconds": round(time.monotonic() - t0, 2)}, "; ".join(notes))


# ----------------------------------------------------------------------------
# T20 purity
# ----------------------------------------------------------------------------
def check_t20(gm: Any, kit: KitConfig) -> CheckResult:
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T20", why, t0)
    from bgrl.play.hooks import Hooks
    hooks = Hooks(gm)
    fails = _Fails()
    points = 0
    phases: set[str] = set()
    with _root() as root:
        for gi, (fam, spec) in enumerate(_specs(gm, kit, "T20", _small(kit, 4), 1)):
            if not _budget(kit, t0):
                break
            seed, rng = 6000 + gi, _rng(kit, "T20", str(gi))
            s = _session(gm, spec, seed, root)
            try:
                n = gm.num_players(spec)
                ps = [s.host, s.spectator] + [s.principal_for_slot(i) for i in range(n)]
                while True:
                    st = s.history.state
                    before = (_rng_states(st), _digest(st))
                    np_before = np.random.get_state()[1].copy()
                    for p in ps:
                        obs = s.observe(p, forms=("json", "text"))
                        if not obs.forms.get("text"):
                            fails.add(f"T20: empty text form for {p.id} in phase "
                                      f"{obs.snapshot.phase!r} [{F04} T20]")
                        s.log(p)
                        s.history_view(p)
                        phases.add(str(obs.snapshot.phase))
                        if s.hooks.has_render and s.query_list():      # render queries
                            anchors = s.render(p, layer="full", overlays=()).anchors
                            for qn, res in _query_payload(s, p, anchors).items():
                                for a, r in res.items():
                                    if "error" in r:
                                        fails.add(f"T20: query {qn!r} on {a!r} failed for "
                                                  f"{p.id}: {r['error']['message']} "
                                                  f"[{F04} T20]")
                    if (_rng_states(st), _digest(st)) != before:
                        fails.add(f"T20: observing / querying changed the engine rng / state (spec {spec}, "
                                  f"ply {s.history.head_ply}) [{F04} T20]")
                        break
                    if not np.array_equal(np.random.get_state()[1], np_before):
                        fails.add(f"T20: observing used numpy's global random state "
                                  f"[{F04} T20]")
                        break
                    if not st.is_terminal():
                        for m in st.legal_moves():
                            for viewer in [None, *range(n)]:
                                for form in ("long", "short"):
                                    try:
                                        txt = hooks.describe_move(st, m, viewer, form)
                                    except Exception as exc:  # noqa: BLE001
                                        txt = None
                                        fails.add(f"T20: describe_move raised "
                                                  f"{type(exc).__name__}: {exc} for move {m!r} "
                                                  f"[{F04} T20]")
                                    if txt is not None and not txt.strip():
                                        fails.add(f"T20: describe_move empty for move {m!r} "
                                                  f"[{F04} T20]")
                    points += 1
                    if not _step(s, rng):
                        break
            finally:
                s.close()
    return fails.result("T20", {"points": points, "phases": len(phases),
                                "seconds": round(time.monotonic() - t0, 2)})


# ----------------------------------------------------------------------------
# T16 anchors and render size
# ----------------------------------------------------------------------------
def check_t16(gm: Any, kit: KitConfig) -> CheckResult:
    """Every anchor-path prefix of every legal move exists in the awaited
    principal's render anchors; anchors lie inside the frame; every legal
    move is reachable (path, set selection or the action bar -- the action
    bar always is, so moves without a path are only counted); render size
    is constant per (spec, ViewSpec) over 3 games."""
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T16", why, t0)
    if getattr(gm.hooks, "render", None) is None:
        return _na("T16", "the game has no render hook (text only)", t0)
    from bgrl.core.errors import EngineError
    fails = _Fails()
    points = no_path = with_path = 0
    sizes: dict[tuple[str, str], tuple[int, int]] = {}
    specs = _specs(gm, kit, "T16", 1, 1)
    with _root() as root:
        for _fam, spec in specs:
            for gi in range(3):
                if not _budget(kit, t0):
                    break
                seed, rng = 16000 + gi, _rng(kit, "T16", str(gi))
                s = _session(gm, spec, seed, root)
                try:
                    n = gm.num_players(spec)
                    ps = [s.host, s.spectator] + [s.principal_for_slot(i) for i in range(n)]
                    while True:
                        for p in ps:
                            try:
                                r = s.render(p, layer="full", overlays=("last_move",))
                            except EngineError as exc:
                                fails.add(f"T16: render failed for {p.id}: {exc} "
                                          f"[{F04} T16]")
                                continue
                            key = (canonical_json(spec), s.view_spec(p).key())
                            got = (r.width, r.height)
                            if sizes.setdefault(key, got) != got:
                                fails.add(f"T16: render size {got} != {sizes[key]} for one "
                                          f"(spec, ViewSpec) ({p.id}) [{F04} T16]")
                            for aid, a in r.anchors.items():
                                x, y, w, h = a.bbox
                                if x < -1 or y < -1 or x + w > r.width + 1 or \
                                        y + h > r.height + 1:
                                    fails.add(f"T16: anchor {aid!r} bbox {a.bbox} outside "
                                              f"the {got} frame [{F04} T16]")
                            snap = s.observe(p).snapshot
                            for v in snap.legal:
                                if not v.anchor_paths:
                                    no_path += 1
                                    continue
                                with_path += 1
                                for path in v.anchor_paths:
                                    if not path:
                                        fails.add(f"T16: empty anchor path for {v.label!r}")
                                    for a in path:
                                        if a not in r.anchors:
                                            fails.add(f"T16: move {v.label!r} path {list(path)}"
                                                      f": anchor {a!r} not in the render "
                                                      f"({p.id}) [{F04} T16]")
                        points += 1
                        if not _step(s, rng):
                            break
                finally:
                    s.close()
    return fails.result("T16", {"points": points, "moves_with_path": with_path,
                                "moves_action_bar_only": no_path,
                                "seconds": round(time.monotonic() - t0, 2)})


# ----------------------------------------------------------------------------
# T22 HTTP security
# ----------------------------------------------------------------------------
def _raw(port: int, method: str, path: str, headers: dict[str, str] | None = None,
         body: bytes | None = None, claim_len: int | None = None) -> tuple[int, dict]:
    """One raw request (headers fully controlled); (status, JSON or {})."""
    import http.client
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        hs = {"Host": f"127.0.0.1:{port}", **(headers or {})}
        if body is not None or claim_len is not None:
            hs["Content-Length"] = str(claim_len if claim_len is not None else len(body or b""))
        for k, v in hs.items():
            if v is not None:
                c.putheader(k, v)
        c.endheaders()
        if body:
            try:
                c.send(body)
            except OSError:
                pass
        r = c.getresponse()
        raw = r.read()
        try:
            return r.status, json.loads(raw.decode("utf-8")) if raw else {}
        except (UnicodeDecodeError, ValueError):
            return r.status, {}
    finally:
        c.close()


def check_t22(gm: Any, kit: KitConfig) -> CheckResult:
    """bad Host, missing secret, wrong token, path-traversal save name,
    non-JSON mutator, oversized body, cross Origin and a controller that is
    not a listed id are refused with the right status and code; a good
    request passes."""
    t0 = time.monotonic()
    why = _applicable(gm)
    if why:
        return _na("T22", why, t0)
    from bgrl.play.http import MAX_BODY, PlayServer
    from bgrl.play.manager import SessionManager
    fails = _Fails()
    cases = 0
    spec = _specs(gm, kit, "T22", 1, 1)[0][1]
    with _root() as root:
        mgr = SessionManager(gm, runs_root=root, reaper_interval_s=None, resume=False)
        with PlayServer(mgr, long_poll_s=1.0) as srv:
            port, sec = srv.port, srv.secret
            api = {"X-BGRL-Secret": sec}
            js = {**api, "Content-Type": "application/json"}
            n = gm.num_players(spec)
            good = json.dumps({"spec": spec, "seed": 1, "slots": ["external:human"] * n,
                               "playback": {"mode": "manual", "delay_ms": 0}}).encode()
            st, d = _raw(port, "POST", "/api/v1/sessions", js, good)
            if st != 200:
                fails.add(f"T22: creating a session failed ({st} {d})")
                return fails.result("T22", {"cases": 0})
            sid, host = d["sid"], d["tokens"]["host"]
            base = f"/api/v1/sessions/{sid}"
            expect = [
                ("bad Host", "GET", "/api/v1/meta", {**api, "Host": "evil.example"}, None,
                 None, 403, "unauthorized"),
                ("Host with another port", "GET", "/api/v1/meta",
                 {**api, "Host": f"127.0.0.1:{port + 1}"}, None, None, 403, "unauthorized"),
                ("missing secret", "GET", "/api/v1/meta", {}, None, None, 403, "unauthorized"),
                ("wrong secret", "GET", "/api/v1/meta", {"X-BGRL-Secret": "x" + sec}, None,
                 None, 403, "unauthorized"),
                ("wrong token", "GET", base + "/state",
                 {**api, "Authorization": "Bearer nope"}, None, None, 403, "unauthorized"),
                ("path traversal save", "POST", base + "/save",
                 {**js, "Authorization": f"Bearer {host}"}, b'{"name": "../../evil"}', None,
                 400, "bad_request"),
                ("separator in save name", "POST", base + "/save",
                 {**js, "Authorization": f"Bearer {host}"}, b'{"name": "a\\\\b"}', None,
                 400, "bad_request"),
                ("non-JSON mutator", "POST", base + "/undo",
                 {**api, "Authorization": f"Bearer {host}", "Content-Type": "text/plain"},
                 b"version=0", None, 415, "bad_request"),
                ("oversized body", "POST", base + "/move",
                 {**js, "Authorization": f"Bearer {host}"}, b"{", MAX_BODY + 1, 413,
                 "bad_request"),
                ("cross Origin", "POST", base + "/undo",
                 {**js, "Authorization": f"Bearer {host}", "Origin": "http://evil.example"},
                 b'{"version": 0}', None, 403, "unauthorized"),
                ("unlisted controller", "POST", "/api/v1/sessions", js,
                 json.dumps({"spec": spec, "slots": ["py:os:system"] * n}).encode(), None,
                 400, "bad_request"),
                ("spectator mutation", "POST", base + "/undo", js, b'{"version": 0}', None,
                 403, "unauthorized"),
                ("static traversal", "GET", "/web/..%5c..%5chttp.py", {}, None, None, 404,
                 "not_found"),
            ]
            for name, method, path, hs, body, claim, want_st, want_code in expect:
                cases += 1
                try:
                    st, d = _raw(port, method, path, hs, body, claim)
                except OSError as exc:
                    fails.add(f"T22 {name}: transport error {exc}")
                    continue
                code = (d.get("error") or {}).get("code") if isinstance(d, dict) else None
                if st != want_st or code != want_code:
                    fails.add(f"T22 {name}: got {st} {code!r}, want {want_st} {want_code!r} "
                              f"[{F04} T22]")
            cases += 1
            st, d = _raw(port, "GET", base + "/state", {**api, "Authorization": f"Bearer {host}"})
            if st != 200 or "snapshot" not in d:
                fails.add(f"T22: a good request was refused ({st})")
            st, _ = _raw(port, "GET", f"/?k={sec}")
            if st != 303:
                fails.add(f"T22: GET /?k=secret should 303 (got {st})")
    return fails.result("T22", {"cases": cases, "seconds": round(time.monotonic() - t0, 2)})


# ----------------------------------------------------------------------------
# registration
# ----------------------------------------------------------------------------
INTERACTIVE_CHECKS: list[tuple[str, Callable[..., Any], str]] = [
    ("T14", check_t14, "interactive: engine trace neutrality"),
    ("T15", check_t15, "interactive: hidden information over trajectories"),
    ("T16", check_t16, "interactive: anchors, anchor paths, constant render size"),
    ("T17", check_t17, "interactive: save / load / branch / corrupted log"),
    ("T18", check_t18, "interactive: undo rules"),
    ("T19", check_t19, "interactive: session drive (LocalClient, CLI, concurrency)"),
    ("T20", check_t20, "interactive: purity, describe_move totality, text in every phase"),
    ("T22", check_t22, "interactive: HTTP local security refusals"),
]
GROUP = tuple(n for n, _, _ in INTERACTIVE_CHECKS)


def register() -> list[str]:
    """Register INTERACTIVE_CHECKS (idempotent); returns their names."""
    for name, fn, title in INTERACTIVE_CHECKS:
        register_check(name, fn, title)
    return [n for n, _, _ in INTERACTIVE_CHECKS]


register()

__all__ = ["INTERACTIVE_CHECKS", "GROUP", "register", "check_t14", "check_t15", "check_t16",
           "check_t17", "check_t22",
           "check_t18", "check_t19", "check_t20"]
