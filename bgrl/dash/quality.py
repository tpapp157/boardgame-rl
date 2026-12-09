"""Data-quality warnings for a run card. Each is {code, severity: info|warn,
text, fix}.

  degenerate_split   a summary_splits field whose only value is 'None': the
                     key names no spec key, the split is one bucket
  eval_families      the mini-eval plays other spec families than self-play
                     trains on (strength then measures something else)
  single_seed        one run per configuration: a difference between runs
                     smaller than the run-to-run spread cannot be resolved
                     (one quiet note per scope, not a badge per run)
Torch-free.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

from bgrl.dash.tables import degenerate_splits


def _train_families(config: Mapping[str, Any]) -> set[str]:
    fams = set()
    for k, v in config.items():
        m = re.match(r"^selfplay\.specs\.(\d+)\.family$", k)
        if m and isinstance(v, str):
            w = config.get(f"selfplay.specs.{m.group(1)}.weight", 1)
            if not isinstance(w, (int, float)) or w > 0:
                fams.add(v)
    return fams


# What each warning means for the reader, in plain words: the Runs page shows
# this, with the technical text behind a (?).
PLAIN = {
    "degenerate_split": "a per-game breakdown has only one group, so it splits nothing",
    "eval_families": "strength is measured on table types that training does not play",
    "collect_failed": "the dashboard could not read this run's latest files",
    "single_seed": "one run per setup: small differences between runs may be luck",
}


def plain_of(w: Mapping[str, Any]) -> str:
    """The plain-language line of a warning: its own 'plain', else PLAIN by
    code, else its technical text."""
    return str(w.get("plain") or PLAIN.get(str(w.get("code")), "") or w.get("text") or "")


def warnings(tables: Mapping[str, Any] | None, config: Mapping[str, Any] | None
             ) -> list[dict[str, str]]:
    out = [{**w, "plain": PLAIN[w["code"]]} for w in _warnings(tables, config)]
    return out


def _warnings(tables: Mapping[str, Any] | None, config: Mapping[str, Any] | None
              ) -> list[dict[str, str]]:
    out = []
    for f in degenerate_splits(tables or {}):
        out.append({"code": "degenerate_split", "severity": "warn",
                    "text": f"game_diag split '{f}' has one bucket ('None'): the "
                            f"summary_splits key names no spec key",
                    "fix": f"use a spec key in GameHooks.summary_splits (e.g. "
                           f"'num_players' instead of '{f}')"})
    cfg = config or {}
    ev = cfg.get("eval.families")
    train = _train_families(cfg)
    missing = sorted(set(map(str, ev)) - train) if isinstance(ev, list) and train else []
    if missing:
        out.append({"code": "eval_families", "severity": "warn",
                    "text": f"the mini-eval plays {', '.join(missing)}, which self-play does "
                            f"not train on",
                    "fix": "align eval.families with selfplay.specs families"})
    return out


def single_seed_note(n_runs_by_config: Mapping[str, int]) -> dict[str, str] | None:
    """One note when every configuration has a single run."""
    if n_runs_by_config and max(n_runs_by_config.values()) <= 1:
        return {"code": "single_seed", "severity": "info",
                "text": "one seed per configuration: differences smaller than the "
                        "run-to-run spread cannot be told from luck",
                "fix": "add a seed replicate (fork with another learner.seed) for a "
                       "decision that matters"}
    return None


__all__ = ["warnings", "single_seed_note", "plain_of", "PLAIN"]
