"""Family-gated verdicts. Pure functions over a run's strength result and
its episodes; no views, no torch.

STRENGTH CELL. One anchor series trending down is not enough to turn the
Health Strength cell amber: with ~10 series at ~2.5% one-sided error each,
about 1 healthy run in 5 would be amber by chance. It is amber only when
  * the PRIMARY series is down (recent trend down, or the drawdown flag):
    the learner-among-bots series at the most-played N (most games over
    its points); without one, the headline anchor (the strongest bot, the
    one with the lowest latest score / ceiling) vs learners at its
    most-played N. The config has no setting for a primary design; or
  * a series of the FAMILY (every anchor series with a trend) is down with
    a Benjamini-Hochberg q < 0.05.
Otherwise the cell is OK and says "k of n series down (expected by chance:
x)", x = n x 0.025 (a 95% two-sided CI below 0 by chance).

Per-series p of "down": one-sided, from the recent trend's CI read as
normal (SE = CI width / 3.92, p = Phi(slope / SE)) and from the drawdown's
z (p = Phi(z)); with both, twice the smaller (Bonferroni over the two
tests), capped at 1.

SYNTHESIS (Run page): instability > 3 on a strength series AND probe
KL > 3x kl_target (latest, or a chronic probe-KL episode whose worst /
current ratio exceeds 3) -> one line naming the trust region as the first
suspect, with its inputs for the hover.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any, Mapping, Sequence

from bgrl.dash.strength import n_label, series_info

STRENGTH_Q = 0.05            # BH q for a family series to turn the cell amber
CHANCE_RATE = 0.025          # per series: a 95% CI below 0 by chance
SYNTH_INSTABILITY = 3.0
SYNTH_KL_X = 3.0
_N01 = NormalDist()


def _f(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def series_label(sid: str, a: Mapping[str, Any]) -> str:
    """'bot:greedy 4p' / 'learner among bots 3p'."""
    info = series_info(sid, a)
    if info is None:
        return sid
    anchor, n, design = info
    last = (a.get("points") or [{}])[-1]
    nl = n_label(n, last.get("fair_from"))
    return f"learner among bots {nl}" if design == "learner_vs_bots" else f"{anchor} {nl}"


def is_down(a: Mapping[str, Any]) -> str | None:
    """'trend down' / 'down from peak' / None."""
    if (a.get("drawdown") or {}).get("flagged"):
        return "down from peak"
    if (a.get("trend") or {}).get("verdict") == "down":
        return "trend down"
    return None


def p_down(a: Mapping[str, Any]) -> float | None:
    """One-sided p of 'this series went down' (module docstring); None
    without a trend CI and without a drawdown z."""
    ps = []
    t = a.get("trend") or {}
    s, lo, hi = _f(t.get("slope")), _f(t.get("lo")), _f(t.get("hi"))
    if s is not None and lo is not None and hi is not None:
        se = (hi - lo) / 3.92
        if se > 0:
            ps.append(_N01.cdf(s / se))
        else:
            ps.append(0.0 if s < 0 else 1.0)
    z = _f((a.get("drawdown") or {}).get("z"))
    if z is not None and not (a.get("saturated")):
        ps.append(_N01.cdf(z))
    if not ps:
        return None
    return min(1.0, len(ps) * min(ps))


def _games(a: Mapping[str, Any]) -> int:
    return sum(int(p.get("n_games") or 0) for p in a.get("points") or [])


def primary_series(anchors: Mapping[str, Any]) -> str | None:
    """The primary strength series of a run (module docstring)."""
    lvb = [(sid, a) for sid, a in anchors.items()
           if (series_info(sid, a) or ("", "", ""))[2] == "learner_vs_bots"]
    if lvb:
        return max(lvb, key=lambda t: (_games(t[1]), t[0]))[0]
    by: dict[str, list[float]] = {}
    for sid, a in anchors.items():
        info = series_info(sid, a)
        if not info or info[2] != "bot_vs_learners":
            continue
        s = _f(((a.get("points") or [{}])[-1]).get("score"))
        if s is not None:
            by.setdefault(info[0], []).append(s / (_f(a.get("ceiling")) or 1.0))
    if not by:
        return None
    head = min(sorted(by), key=lambda k: sum(by[k]) / len(by[k]))
    cands = [(sid, a) for sid, a in anchors.items()
             if (series_info(sid, a) or ("",))[0] == head
             and (series_info(sid, a) or ("", "", ""))[2] == "bot_vs_learners"]
    return max(cands, key=lambda t: (_games(t[1]), t[0]))[0] if cands else None


def strength_verdict(s: Mapping[str, Any] | None) -> dict[str, Any]:
    """{level: ok|warn|muted, word, primary: {sid, label, down} | None,
    family: [{sid, label, down, p, q}], k, n, expected, elo, bits}. bits =
    the subtitle's subjects ("Elo flat", "bot:greedy 4p down", "1 of 10
    series down (expected by chance: 0.25)")."""
    from bgrl.eval.stats import bh_qvalues
    s = s or {}
    anchors = s.get("anchors") or {}
    ref = s.get("refit") or {}
    elo = (ref.get("trend") or {}).get("verdict")
    out: dict[str, Any] = {"level": "ok", "word": "ok", "primary": None, "family": [],
                           "k": 0, "n": 0, "expected": 0.0,
                           "elo": elo if elo and elo != "unknown" else None, "bits": []}
    if not (ref or anchors):
        out.update(level="muted", word="no eval")
        return out
    fam = []
    for sid in sorted(anchors):
        a = anchors[sid]
        if (a.get("trend") or {}).get("verdict") in (None, "unknown") and \
                not (a.get("drawdown") or {}).get("flagged"):
            continue
        fam.append({"sid": sid, "label": series_label(sid, a), "down": is_down(a),
                    "p": p_down(a)})
    for row, q in zip(fam, bh_qvalues([r["p"] for r in fam])):
        row["q"] = q
    n = len(fam)
    k = sum(1 for r in fam if r["down"])
    out.update(family=fam, n=n, k=k, expected=round(n * CHANCE_RATE, 2))
    psid = primary_series(anchors)
    if psid is not None:
        pa = anchors[psid]
        out["primary"] = {"sid": psid, "label": series_label(psid, pa), "down": is_down(pa)}
    if out["elo"]:
        out["bits"].append(f"Elo {out['elo']}")
    downs = [r for r in fam if r["down"]]
    out["bits"] += [f"{r['label']} {'down from peak' if r['down'] == 'down from peak' else 'down'}"
                    for r in downs]
    if n and k:
        out["bits"].append(f"{k} of {n} series down (expected by chance: {out['expected']:g})")
    prim = out["primary"]
    sig = [r for r in fam if r["down"] and r["q"] is not None and r["q"] < STRENGTH_Q]
    if prim and prim["down"]:
        out.update(level="warn", word=f"{prim['label']} {prim['down']} (primary series)")
    elif sig:
        out.update(level="warn", word=", ".join(r["label"] for r in sig) +
                   f" down (q < {STRENGTH_Q:g} over {n} series)")
    elif k:
        out["word"] = f"{k} of {n} series down (expected by chance: {out['expected']:g})"
    return out


def synthesis(s: Mapping[str, Any] | None, episodes: Sequence[Any], kl_x: float | None
              ) -> dict[str, Any] | None:
    """The Run page's one-line synthesis or None. kl_x = the latest
    probe KL as a multiple of kl_target."""
    anchors = (s or {}).get("anchors") or {}
    ins = [(series_label(sid, a), _f(a.get("instability"))) for sid, a in anchors.items()]
    ins = [(lab, x) for lab, x in ins if x is not None]
    if not ins:
        return None
    lab, worst = max(ins, key=lambda t: t[1])
    chronic = [e for e in episodes if str(getattr(e, "alarm", "")).startswith("probe_kl")
               and getattr(e, "state", "") != "CLEARED"]
    ep_x = max((r for e in chronic for r in (e.worst_ratio, e.current_ratio)
                if r is not None), default=None)
    kl_hit = (kl_x is not None and kl_x > SYNTH_KL_X) or (ep_x is not None and ep_x > SYNTH_KL_X)
    if not (worst > SYNTH_INSTABILITY and kl_hit):
        return None
    kl_stop = any("kl_stop off" in (getattr(e, "badges", None) or []) for e in chronic)
    inputs = [f"instability {worst:.1f} ({lab}; rule: > {SYNTH_INSTABILITY:g})"]
    if kl_x is not None:
        inputs.append(f"probe KL now {kl_x:.1f}x kl_target (rule: > {SYNTH_KL_X:g}x)")
    if ep_x is not None:
        e0 = chronic[0]
        inputs.append(f"{e0.alarm} episode {e0.state.lower()}, worst / current "
                      f"{fmt_x(e0.worst_ratio)} / {fmt_x(e0.current_ratio)} of its threshold")
    return {"text": "large per-cycle policy moves AND strength oscillation: the trust region "
                    "is the first suspect" + (" (kl_stop off)" if kl_stop else ""),
            "inputs": inputs, "cls": "warn"}


def fmt_x(r: float | None) -> str:
    return f"{r:.1f}x" if r is not None else "?"


__all__ = ["strength_verdict", "primary_series", "p_down", "is_down", "series_label",
           "synthesis", "STRENGTH_Q", "CHANCE_RATE", "SYNTH_INSTABILITY", "SYNTH_KL_X"]
