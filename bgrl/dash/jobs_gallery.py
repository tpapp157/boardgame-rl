"""The gallery job.

INPUTS   one per STATE SET of the run's (module, schema) (dash.states
         list_sets: the frozen labelled / stratified / contested sets and
         user/states/*.json); the game's declared states are frozen first.
         No set at all: nothing to compute (never a silent sample; the UI
         offers `bgrl-dash states sample`). InputsSpec.set_hash = the set's
         content hash, so one result per (weights_hash, set_hash).
RESULT   one JSON per (checkpoint, set): {set_hash, set_kind, label, n, n_ok,
         value_seats, states: {name: PAYLOAD}, labelled: SUMMARY, summary}.
PAYLOAD  the Analyzer (play.analyzer, the same numbers bgrl-serve shows) at
         the entry's position for the ACTING seat:
           seat, phase, ply, n_legal, entropy (normalised), top1_prob,
           moves [{key (core.records.move_key: canonical text, stable
                   across checkpoints), move (its JSON), label
                   (hooks.describe_move), prob, anchor, head}],
           top [indices of the TOP_K moves by prob],
           values {stream: {seat: v}} in game units,
           value_seats {stream: 'vector' (a seat_vector reply: every
             seat's value as the acting seat's information set sees it) |
             'slot0' (the model replies the acting seat's value only; any
             other seat's number is derived -- 1 - v for a 2p prob stream --
             or absent: the UI shows a "slot 0 only" chip, never a silent
             number)}; PER STREAM, since one model may mix heads (e.g. 'win'
             seat_vector, 'margin' scalar). The record's value_seats is the
             same per stream over its states ('mixed' if they differ),
           heads {head: mass}, mass {anchor: prob} (the MASS RULE),
           heuristic, extras (hooks.analyzer_extras), board (its cache key),
           label scores (labelled entries, below);
         or {error} for an entry that no longer replays / has no decision.
LABELS   an entry's labels {expected | dominated | suspect: [moves]}:
           expected_mass, dominated_mass, suspect_mass (policy mass on them),
           blunder: the top move is dominated, or expected moves are given
             and the top move is none of them (None: neither list given),
           suspect_top1: the top move is a suspect one.
         SUMMARY: n_scored, blunder_rate, suspect_rate and the mean masses.
BOARDS   rendered once per (state, viewer) by dash.boards (the entry's viewer;
         null = omniscient); the policy is always the acting seat's.
Torch-free at import; torch arrives with analysis.infer inside run().
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from bgrl.core.errors import ConfigError

JOB_NAME = "gallery"
GALLERY_VERSION = 3            # part of the inputs hash: raise it when the payload changes
TOP_K = 5


# ---- label scoring (pure) -------------------------------------------------------------------
def score_labels(labels: Mapping[str, Any] | None, moves: Sequence[Mapping[str, Any]]
                 ) -> dict[str, Any] | None:
    """Scores of one labelled position (module doc); None without labels
    naming moves. moves: payload moves (key, prob)."""
    from bgrl.core.records import move_key
    if not labels or not moves:
        return None
    sets = {k: {move_key(m) for m in (labels.get(k) or [])}
            for k in ("expected", "dominated", "suspect")}
    if not any(sets.values()):
        return None
    probs = {m["key"]: float(m["prob"]) for m in moves}
    top = max(moves, key=lambda m: float(m["prob"]))["key"]

    def mass(k: str) -> float | None:
        return round(sum(probs.get(x, 0.0) for x in sets[k]), 6) if sets[k] else None
    blunder = None
    if sets["dominated"] or sets["expected"]:
        blunder = top in sets["dominated"] or bool(sets["expected"]) and top not in \
            sets["expected"]
    return {"expected_mass": mass("expected"), "dominated_mass": mass("dominated"),
            "suspect_mass": mass("suspect"), "blunder": blunder,
            "suspect_top1": (top in sets["suspect"]) if sets["suspect"] else None,
            "top": top}


def _mean(xs: Sequence[Any]) -> float | None:
    v = [float(x) for x in xs if x is not None]
    return round(float(np.mean(v)), 6) if v else None


def summarise_labels(scores: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-checkpoint labelled-set metrics over the scored entries."""
    bl = [s["blunder"] for s in scores if s.get("blunder") is not None]
    su = [s["suspect_top1"] for s in scores if s.get("suspect_top1") is not None]
    return {"n_scored": len(scores),
            "blunder_rate": _mean(bl), "n_blunder": int(sum(bl)), "n_blunder_scored": len(bl),
            "suspect_rate": _mean(su), "n_suspect": int(sum(su)), "n_suspect_scored": len(su),
            "expected_mass": _mean([s.get("expected_mass") for s in scores]),
            "dominated_mass": _mean([s.get("dominated_mass") for s in scores]),
            "suspect_mass": _mean([s.get("suspect_mass") for s in scores])}


# ---- inputs ----------------------------------------------------------------------------
def inputs_for(meta: Any, s: Mapping[str, Any]) -> Any:
    """The InputsSpec of one state set (content hash recomputed: a
    hand-edited file is a new set)."""
    from bgrl.dash.jobs import InputsSpec, game_source_hash
    from bgrl.dash.states import set_hash
    return InputsSpec(set_hash=set_hash(s), game_source_hash=game_source_hash(meta.path),
                      viewer=None, extra={"job": JOB_NAME, "version": GALLERY_VERSION})


def run_sets(meta: Any, store: Any) -> list[dict]:
    """Every readable state set of the run's (module, schema), loaded."""
    from bgrl.dash import states as S
    out = []
    for row in S.list_sets(store, meta):
        if row.get("error"):
            continue
        try:
            out.append(S.read_set(row["path"]))
        except Exception:                             # noqa: BLE001 - listed, then broken
            continue
    return out


def current_inputs(meta: Any, store: Any) -> list[tuple[dict, Any]]:
    """[(set, InputsSpec)] the gallery results of this run have NOW (no
    freezing, no rendering): what the views read."""
    return [(s, inputs_for(meta, s)) for s in run_sets(meta, store)]


class GalleryJob:
    name = JOB_NAME

    def __init__(self, top_k: int = TOP_K):
        self.top_k = int(top_k)
        self.empty_reason = ""
        self._sets: dict[str, dict] = {}            # inputs hash -> {set, ...}
        self._states: dict[str, dict[str, Any]] = {}  # set hash -> {name: state | Exception}
        self._ctx: dict[str, Any] = {}
        self._local: Any = None
        self._local_key: tuple | None = None

    def inputs_list(self, meta: Any, store: Any) -> list[Any]:
        from bgrl.core.game import load_game
        from bgrl.dash import states as S
        gm = load_game(meta.game)
        if gm.outcome not in ("ffa", "coop"):
            # the analyzer reads values for ffa / coop outcomes only
            self.empty_reason = (f"the gallery does not support {gm.outcome!r} outcomes yet "
                                 "(team values have no per-seat reading)")
            return []
        S.freeze_declared(store, meta, gm)
        sets = run_sets(meta, store)
        self._ctx = {"gm": gm, "store": store, "runs_root": Path(meta.path).parent}
        self._sets = {}
        out = []
        for s in sets:
            spec = inputs_for(meta, s)
            self._sets[spec.hash] = s
            out.append(spec)
        self.empty_reason = "" if out else (
            "no state set for this run; draw one with `bgrl-dash states sample "
            f"{meta.run_id}`")
        return out

    def inputs(self, meta: Any, store: Any) -> Any:
        """The first set's InputsSpec (the Job protocol; run_compute uses
        inputs_list)."""
        got = self.inputs_list(meta, store)
        if not got:
            raise ConfigError(self.empty_reason)
        return got[0]

    # ---- per set state cache -------------------------------------------------------------
    def _state(self, s: Mapping[str, Any], e: Mapping[str, Any]) -> Any:
        from bgrl.dash.states import state_of
        cache = self._states.setdefault(s["hash_key"], {})
        if e["name"] not in cache:
            try:
                cache[e["name"]] = state_of(self._ctx["gm"], e)
            except Exception as exc:                   # noqa: BLE001 - reported per entry
                cache[e["name"]] = exc
        return cache[e["name"]]

    def _local_for(self, guard: Any) -> Any:
        from bgrl.analysis import infer
        key = (id(self._ctx["gm"]), str(self._ctx["runs_root"]), guard.device)
        if self._local is None or self._local_key != key:
            self._local = infer.make_local(self._ctx["gm"], guard,
                                           runs_root_=self._ctx["runs_root"], max_models=1)
            self._local_key = key
        return self._local

    # ---- one checkpoint -------------------------------------------------------------------
    def run(self, ckpt: Any, inputs: Any, guard: Any) -> tuple[dict, dict | None]:
        from bgrl.play.analyzer import Analyzer
        from bgrl.play.hooks import Hooks
        s = self._sets.get(inputs.hash)
        if s is None:
            raise ConfigError("gallery job: inputs_list() was not called for this set")
        s = dict(s, hash_key=inputs.set_hash)
        gm, store = self._ctx["gm"], self._ctx["store"]
        hooks = Hooks(gm)
        local = self._local_for(guard)
        cid = f"{ckpt.run}/{ckpt.step}"
        seen: list[Any] = []

        def forward(mid: str, reqs: list) -> list:
            reps = local.forward(mid, reqs)
            seen[:] = reps
            return reps
        ana = Analyzer(gm, forward, hooks=hooks)
        payloads: dict[str, dict] = {}
        scores: list[dict] = []
        kinds: dict[str, set[str]] = {}
        try:
            for e in s.get("entries") or []:
                p = self._payload(ana, hooks, gm, store, s, e, cid, seen)
                payloads[e["name"]] = p
                for stream, k in (p.get("value_seats") or {}).items():
                    kinds.setdefault(stream, set()).add(k)
                if p.get("labels_score"):
                    scores.append(p["labels_score"])
        finally:
            try:
                local.remove_model(cid)          # one model resident at a time
            except Exception:                    # never loaded: nothing to remove
                pass
            if getattr(guard, "device", "cpu") == "cuda":
                import torch
                torch.cuda.empty_cache()
        ok = [p for p in payloads.values() if "error" not in p]
        rec = {"set_hash": inputs.set_hash, "set_kind": s.get("set_kind"),
               "label": s.get("label"), "n": len(payloads), "n_ok": len(ok),
               "value_seats": {s: (ks.pop() if len(ks) == 1 else "mixed")
                               for s, ks in sorted(kinds.items())},
               "states": payloads, "labelled": summarise_labels(scores),
               "summary": {"entropy": _mean([p.get("entropy") for p in ok]),
                           "top1_prob": _mean([p.get("top1_prob") for p in ok])}}
        return rec, None

    def _payload(self, ana: Any, hooks: Any, gm: Any, store: Any, s: Mapping[str, Any],
                 e: Mapping[str, Any], cid: str, seen: list) -> dict[str, Any]:
        from bgrl.core.game import CHANCE_PLAYER
        from bgrl.core.records import move_key, move_to_json
        from bgrl.dash import boards
        st = self._state(s, e)
        if isinstance(st, Exception):
            return {"error": f"does not replay: {type(st).__name__}: {st}"}
        if st.is_terminal() or int(st.current_player) == CHANCE_PLAYER:
            return {"error": "no decision here (terminal or chance)"}
        seat = int(st.current_player)
        # the entry's viewer (omniscient by default) and, in a hidden-information
        # game, also the acting seat's own view
        views_ = [e.get("viewer")]
        if gm.hidden_info and e.get("viewer") is None:
            views_.append([seat])
        bkeys: list[str] = []
        board: dict[str, Any] = {}
        for vw in views_:
            try:
                b = boards.ensure_board(store, gm, s["hash_key"], {**e, "viewer": vw},
                                        state=st, hooks=hooks)
                bkeys.append(b["viewer_key"])
            except Exception as exc:                   # noqa: BLE001 - a board is optional
                board = {"error": f"{type(exc).__name__}: {exc}"}
        bkey = bkeys[0] if bkeys else None
        n = gm.num_players(dict(e["spec"]))
        a = ana.position(st, seat, [cid], n=n, ply=len(e.get("moves") or []))
        legal = list(st.legal_moves())
        if len(legal) != len(a["moves"]):               # pragma: no cover - engine bug
            raise ConfigError(f"{e['name']}: {len(a['moves'])} analysed moves for "
                              f"{len(legal)} legal ones")
        moves = [{"key": move_key(legal[i]), "move": move_to_json(legal[i]),
                  "label": m["label"], "prob": m["prob"],
                  "anchor": m.get("primary_anchor"), "head": m.get("head")}
                 for i, m in enumerate(a["moves"])]
        order = sorted(range(len(moves)), key=lambda i: -moves[i]["prob"])
        rep = seen[0] if seen else {}
        block = rep.get("seat") if isinstance(rep, Mapping) else None
        block = block if isinstance(block, Mapping) else {}
        out = {"seat": seat, "phase": str(getattr(st, "phase", "")), "ply": a["ply"],
               "n_legal": a["n_legal"], "entropy": a["entropy"], "top1_prob": a["top1_prob"],
               "moves": moves, "top": order[:self.top_k], "values": a["values"],
               "value_seats": {s: "vector" if s in block else "slot0" for s in a["values"]},
               "heads": a["heads"],
               "mass": a["mass"], "heuristic": a.get("heuristic"), "extras": a["extras"],
               "board": bkey, "boards": bkeys}
        if "error" in board:
            out["board_error"] = board["error"]
        sc = score_labels(e.get("labels"), moves)
        if sc is not None:
            out["labels_score"] = sc
        return out


def load_results(store: Any, index: Mapping[int, Mapping[str, Any]], inputs_hash: str
                 ) -> dict[int, dict]:
    """{step: gallery record} of the computed checkpoints of an index."""
    from bgrl.dash import computed
    out = {}
    for step, c in index.items():
        wh = c.get("weights_hash")
        try:
            got = computed.load_result(store, wh, JOB_NAME, inputs_hash) if wh else None
        except ValueError:
            got = None
        if got is not None:
            out[int(step)] = got[0]
    return out


__all__ = ["GalleryJob", "score_labels", "summarise_labels", "inputs_for", "run_sets",
           "current_inputs", "load_results", "JOB_NAME", "TOP_K", "GALLERY_VERSION"]
