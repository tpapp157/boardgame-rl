"""Scale ids.

Every plotted series carries a scale id naming what its numbers measure,
including how strength was measured (the table design). Two series share
an axis only when their ids are EQUAL (compatible()); figures refuse
otherwise (figures.base.ScaleMismatch).

  elo_mini(run, refit_cycle)    'elo_mini:<run>:refit@c<k>' -- the mini-eval
                                Elo of one refit; a later refit is another
                                scale (anchoring and pool changed)
  elo_mini(run, asof=True)      'elo_mini:<run>:asof' -- each checkpoint's
                                rating as of its own eval event
  elo_study(fit)                'elo_study:<fit id>' -- one pooled study fit
  anchor_score(anchor, n, design)
                                'anchor_score:<anchor>:<n>p:<design>' with
                                design 'learner_vs_bots' (1 learner seat
                                among bots) or 'bot_vs_learners' (1 bot
                                among learner copies): fair share x N.
                                n = 'mix' (learner_vs_bots over several
                                table sizes): the share is normalised by
                                the same cycle's mirror share, E[1/N], when
                                every cycle has one (points fair_from
                                'mirror'), else left unscaled
  vs_prev(n)                    'anchor_score:prev:<n>p:learners_vs_prev'
                                -- the newest checkpoint's N-1 seats against
                                the previous checkpoint's one seat, from the
                                mini ledgers: the newest seats' fair share
                                x N (1.0 = as strong as its predecessor).
                                Its design (PREV_DESIGN) is not in DESIGNS:
                                the series lives in
                                strength['vs_prev_n'], not with the bot
                                anchors
  role_score(anchor, n, design, role)
                                '<anchor_score id>@role=<role>' -- the newest
                                checkpoint's seats of one GAME role
                                (GameModule.role_of); its own scale:
                                a role's fair share is the role's self-play
                                share x N, not 1.0
  prob, unit, count, ms, seconds, mb
                                generic quantities
  game_units(unit)              'game_units:<unit>' (e.g. money)
  key(k)                        'key:<k>': a quantity only comparable with
                                itself (the default for an unknown key)
Torch-free.
"""

from __future__ import annotations

DESIGNS = ("learner_vs_bots", "bot_vs_learners")
PREV_DESIGN = "learners_vs_prev"     # newest x (N-1) vs the previous checkpoint
PREV_ANCHOR = "prev"

PROB = "prob"            # a probability / share in [0, 1]
UNIT = "unit"            # another [0, 1] quantity (normalised entropy, coverage)
COUNT = "count"
MS = "ms"
SECONDS = "seconds"
MB = "mb"
GENERIC = (PROB, UNIT, COUNT, MS, SECONDS, MB)


def elo_mini(run: str, refit_cycle: int | None = None, *, asof: bool = False) -> str:
    if asof:
        return f"elo_mini:{run}:asof"
    if refit_cycle is None:
        raise ValueError("elo_mini: pass refit_cycle (or asof=True)")
    return f"elo_mini:{run}:refit@c{int(refit_cycle)}"


def elo_study(fit: str) -> str:
    return f"elo_study:{fit}"


def anchor_score(anchor: str, n: int | str, design: str) -> str:
    """n: the table size, or 'mix' for a share pooled over sizes (normalised
    by the mirror E[1/N] when available, else unscaled; dash.strength)."""
    if design not in DESIGNS + (PREV_DESIGN,):
        raise ValueError(f"anchor_score design must be one of {DESIGNS + (PREV_DESIGN,)}, "
                         f"got {design!r}")
    if n != "mix":
        n = int(n)
    return f"anchor_score:{anchor}:{n}p:{design}"


def vs_prev(n: int | str) -> str:
    """The newest checkpoint vs its predecessor at table size n (fair share,
    1.0 = equal; dash.strength vs_prev_n)."""
    return anchor_score(PREV_ANCHOR, n, PREV_DESIGN)


def vs_prev_rank(n: int | str) -> str:
    """The same question as logged by the mini-eval at N > 2 (kind
    'rank_score'): finishing places, 0.5 = even. Another unit than
    vs_prev's fair share, so never on its axis."""
    return f"rank_score:{PREV_ANCHOR}:{int(n)}p"


def role_score(anchor: str, n: int | str, design: str, role: str) -> str:
    """One GAME ROLE's anchor score: 'anchor_score:<anchor>:<n>p:
    <design>@role=<role>' -- the newest checkpoint's seats of that role only,
    fair share x N; its own scale (a role's fair share is not 1.0)."""
    return f"{anchor_score(anchor, n, design)}@role={role}"


def context_gap(anchor: str, n: int | str) -> str:
    """Clones vs `anchor` minus learner among bots at table size n
    (dash.strength.context_gap): a difference of fair shares."""
    return f"context_gap:{anchor}:{n}p"


def game_units(unit: str) -> str:
    return f"game_units:{unit}"


def key(k: str) -> str:
    return f"key:{k}"


def compatible(a: str | None, b: str | None) -> bool:
    """Same axis allowed? Only for equal ids (None = unscaled helper)."""
    return a is None or b is None or a == b


def family(scale: str) -> str:
    """'elo_mini', 'anchor_score', 'prob', ...: the kind, for labels."""
    return scale.split(":", 1)[0]


__all__ = ["elo_mini", "elo_study", "anchor_score", "role_score", "context_gap", "game_units", "key", "compatible",
           "family", "vs_prev", "vs_prev_rank", "DESIGNS", "PREV_DESIGN", "PREV_ANCHOR", "PROB", "UNIT", "COUNT", "MS", "SECONDS", "MB", "GENERIC"]
