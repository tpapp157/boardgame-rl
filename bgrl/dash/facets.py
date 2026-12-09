"""Facets, seed groups and comparability classes.

FACETS     what differs among the listed runs, from each run's config at its
           LATEST segment (RunMeta.config, flattened), grouped:
             module · encoder · model · specs · rules · learner · seating ·
             eval · other   (seeds are not facets: they make seed groups)
           Noise is left out by a deny list (paths, devices, thread / actor /
           worker counts, bookkeeping, retention, GPU monitoring). The
           self-play spec list is not shown index by index: it becomes
             specs.mix          "3p 0.2 · 3p_aug (aug) 0.2 · 4p 0.175 ..."
             specs.table_sizes  "3" | "3, 4, 5"
             rules.<param>      each spec param other than num_players, as
                                the set of values the run trains on
           A value that changed after the run started training (RunMeta.
           changed_mid_run) is flagged.

SEED GROUPS  runs whose facet values are equal once seed keys are ignored
           (replicates). single_seed_note() when no group has two runs.

COMPARABILITY of two runs -> H2H | ANCHOR | NONE (+ the table sizes it
           holds at and the reason):
             NONE    the runs share no table size, a game.* rule key
                     differs, or the spec rule params differ at every shared
                     table size; or a rules declaration says the modules do
                     not share rules
             H2H     same module (pkg.mod:ATTR) and encoder schema: the
                     checkpoints can play each other
             ANCHOR  same rules, another module or encoder: compare through
                     scores against shared fixed bots
           Rules come from GameHooks.dash.rules (RulesDecl: rule_keys globs
           over spec params and game.* keys; shares_rules_with modules).
           Without a declaration every spec param and every game.* key is a
           rule, and another module is ANCHOR (the conservative default). The
           table-size MIX is never a rule: strength is compared per table size, so a 3p run and a 3-5p run compare at
           3p.
Torch-free, stdlib only.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from fnmatch import fnmatchcase
from typing import Any, Mapping, Sequence

H2H, ANCHOR, NONE = "H2H", "ANCHOR", "NONE"
GROUPS = ("module", "encoder", "model", "specs", "rules", "learner", "seating", "eval",
          "other")
GROUP_LABELS = {"module": "Module", "encoder": "Encoder", "model": "Model",
                "specs": "Self-play specs", "rules": "Game rules", "learner": "Learner",
                "seating": "Seating", "eval": "Evaluation", "other": "Other"}
MAX_FACETS = 24
_SPEC = re.compile(r"^selfplay\.specs\.(\d+)\.(.+)$")
_SEED = re.compile(r"seed", re.I)
# keys that never make a facet: where things are, how many workers, bookkeeping
_NOISE = re.compile(
    r"(^|\.)(run_id|device|devices|actors|workers|num_workers|threads|num_threads|"
    r"config_version|_doc|notes?|tags|path|dir|root|file|out|log_every|print_every)$"
    r"|(_path|_dir|_root|_file)$"
    r"|^(retention|gpumon)\.")


def _short(v: Any, n: int = 48) -> str:
    s = v if isinstance(v, str) else json.dumps(v, sort_keys=True, default=str)
    return s if len(s) <= n else s[:n - 1] + "…"


def group_of(key: str) -> str:
    if key == "module":
        return "module"
    if key == "schema" or key.startswith("game.encoder") or key.startswith("encoder"):
        return "encoder"
    head = key.split(".", 1)[0]
    if head == "model":
        return "model"
    if key.startswith("specs."):
        return "specs"
    if key.startswith("rules.") or head == "game":
        return "rules"
    if "seating" in key:
        return "seating"
    if head in ("learner", "train"):
        return "learner"
    if head == "eval":
        return "eval"
    if head == "selfplay":
        return "specs"
    return "other"


_LABELS = {"module": "module", "schema": "encoder schema", "specs.mix": "self-play mix",
           "specs.table_sizes": "table sizes"}


def label_of(key: str) -> str:
    """Column header of a facet: config keys as they are (the names users
    write in run files); the derived facets in words."""
    if key in _LABELS:
        return _LABELS[key]
    if key.startswith("rules."):
        return "spec param " + key[len("rules."):]
    return key


# ---- per run values -----------------------------------------------------------------------
def specs_of(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The self-play spec list back from the flattened config:
    [{family, gen, weight, params: {...}}] (weight-0 specs included)."""
    by: dict[int, dict[str, Any]] = {}
    for k, v in config.items():
        m = _SPEC.match(k)
        if not m:
            continue
        i, rest = int(m.group(1)), m.group(2)
        d = by.setdefault(i, {"params": {}})
        if rest.startswith("params."):
            d["params"][rest[len("params."):]] = v
        elif "." not in rest:
            d[rest] = v
    return [by[i] for i in sorted(by)]


def _n_of(spec: Mapping[str, Any]) -> Any:
    return spec["params"].get("num_players")


def _mix(specs: Sequence[Mapping[str, Any]]) -> str:
    parts = []
    for s in specs:
        w = s.get("weight", 1)
        if isinstance(w, (int, float)) and w <= 0:
            continue
        gen = s.get("gen")
        tag = f" ({gen})" if gen not in (None, "", "classic") else ""
        parts.append(f"{s.get('family', '?')}{tag} {w:g}" if isinstance(w, (int, float))
                     else f"{s.get('family', '?')}{tag}")
    return " · ".join(parts) or "–"


def values_of(meta: Any, pkg: str = "") -> dict[str, str]:
    """{facet key: value text} of one run (seed keys and noise left out)."""
    cfg = meta.config or {}
    out: dict[str, str] = {}
    mod = str(meta.module or "")
    out["module"] = mod.removeprefix(pkg + ".") if pkg else mod
    if meta.schema_hash:
        out["schema"] = str(meta.schema_hash)[:12]
    for k, v in cfg.items():
        if _SPEC.match(k) or _SEED.search(k) or _NOISE.search(k):
            continue
        if k.startswith("selfplay.specs"):
            continue
        out[k] = _short(v)
    specs = specs_of(cfg)
    if specs:
        out["specs.mix"] = _mix(specs)
        ns = sorted({_n_of(s) for s in specs if _n_of(s) is not None}, key=str)
        out["specs.table_sizes"] = ", ".join(map(str, ns)) or "–"
        params: dict[str, set[str]] = {}
        for s in specs:
            for p, pv in s["params"].items():
                if p != "num_players":
                    params.setdefault(p, set()).add(_short(pv, 24))
        for p, vals in params.items():
            out[f"rules.{p}"] = ", ".join(sorted(vals))
    return out


def seeds_of(meta: Any) -> dict[str, Any]:
    return {k: v for k, v in (meta.config or {}).items() if _SEED.search(k)}


# ---- facets ---------------------------------------------------------------------------
@dataclass
class Facet:
    key: str
    group: str
    values: dict[str, str]                  # run -> value text ('–' unset)
    changed: dict[str, bool] = field(default_factory=dict)   # run -> changed mid-run

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "group_label": GROUP_LABELS[self.group],
                "label": label_of(self.key)}


def _changed(meta: Any, key: str) -> bool:
    keys = set(meta.changed_keys or ())
    if key in keys:
        return True
    if key.startswith(("specs.", "rules.")):
        return any(k.startswith("selfplay.specs") for k in keys)
    return False


def facets(metas: Mapping[str, Any], pkg: str = "", *, limit: int = MAX_FACETS
           ) -> list[Facet]:
    """The facets that differ among the runs, in group order (module first);
    an unset key counts as a value ('–')."""
    if len(metas) < 2:
        return []
    vals = {r: values_of(m, pkg) for r, m in metas.items()}
    keys = sorted(set().union(*[set(v) for v in vals.values()]))
    out = []
    for k in keys:
        per = {r: vals[r].get(k, "–") for r in metas}
        if len(set(per.values())) > 1:
            out.append(Facet(k, group_of(k), per,
                             {r: _changed(metas[r], k) for r in metas}))
    out.sort(key=lambda f: (GROUPS.index(f.group), f.key))
    return out[:limit]


# ---- seed groups ------------------------------------------------------------------------
@dataclass
class SeedGroup:
    label: str
    runs: list[str]
    seeds: dict[str, dict[str, Any]]        # run -> its seed keys

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def seed_groups(metas: Mapping[str, Any], pkg: str = "") -> list[SeedGroup]:
    """Runs equal in every facet value once seeds are ignored (replicates).
    Singletons are not groups."""
    sig: dict[str, list[str]] = {}
    for r, m in metas.items():
        sig.setdefault(json.dumps(values_of(m, pkg), sort_keys=True), []).append(r)
    out = []
    for runs in sig.values():
        if len(runs) > 1:
            runs = sorted(runs)
            out.append(SeedGroup(f"{runs[0]} ×{len(runs)}", runs,
                                 {r: seeds_of(metas[r]) for r in runs}))
    return sorted(out, key=lambda g: g.label)


def single_seed_note(metas: Mapping[str, Any], pkg: str = "") -> str | None:
    """The note shown when no configuration has a replicate."""
    if len(metas) < 2 or seed_groups(metas, pkg):
        return None
    return ("one seed per configuration: a difference smaller than the run-to-run spread "
            "cannot be told from luck")


# ---- comparability ----------------------------------------------------------------------
@dataclass(frozen=True)
class Comparability:
    cls: str                                # H2H | ANCHOR | NONE
    reason: str
    shared_ns: tuple[Any, ...] = ()         # table sizes the comparison holds at
    rule_diffs: tuple[str, ...] = ()        # rule keys that differ

    def to_json(self) -> dict[str, Any]:
        return {"cls": self.cls, "reason": self.reason, "shared_ns": list(self.shared_ns),
                "rule_diffs": list(self.rule_diffs)}


def _is_rule(name: str, decl: Any) -> bool:
    """Is spec param / game.* key `name` a rule? Undeclared: every one is."""
    if decl is None:
        return True
    globs = tuple(getattr(decl, "rule_keys", ()) or ())
    bare = name.split(".", 1)[1] if name.startswith(("params.", "game.")) else name
    return any(fnmatchcase(name, g) or fnmatchcase(bare, g) for g in globs)


def _rules_by_n(meta: Any, decl: Any) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s in specs_of(meta.config or {}):
        n = _n_of(s)
        if n is None:
            continue
        rp = {p: v for p, v in s["params"].items()
              if p != "num_players" and _is_rule(f"params.{p}", decl)}
        out.setdefault(str(n), set()).add(json.dumps(rp, sort_keys=True, default=str))
    return out


def _game_rules(meta: Any, decl: Any) -> dict[str, Any]:
    return {k: v for k, v in (meta.config or {}).items()
            if k.startswith("game.") and not _SEED.search(k) and _is_rule(k, decl)}


def _mod_parts(ref: str) -> tuple[str, str]:
    mod, _, attr = str(ref or "").partition(":")
    return mod, attr


def _shares(decl: Any, other_ref: str, pkg: str) -> bool:
    mod, attr = _mod_parts(other_ref)
    for e in tuple(getattr(decl, "shares_rules_with", ()) or ()):
        em, _, ea = e.partition(":")
        if pkg and not em.startswith(pkg + ".") and em != pkg:
            em = f"{pkg}.{em}"
        if em == mod and (not ea or ea == attr):
            return True
    return False


def comparability(a: Any, b: Any, *, rules_a: Any = None, rules_b: Any = None,
                  pkg: str = "") -> Comparability:
    """H2H / ANCHOR / NONE for two RunMeta (module docstring). rules_a /
    rules_b: the RulesDecl of each run's module (None: undeclared)."""
    decl = rules_a if rules_a is not None else rules_b
    ga, gb = _game_rules(a, decl), _game_rules(b, decl)
    gdiff = sorted(k for k in set(ga) | set(gb) if ga.get(k) != gb.get(k))
    if gdiff:
        return Comparability(NONE, "game rules differ: " + ", ".join(gdiff[:4]),
                             rule_diffs=tuple(gdiff))
    ra, rb = _rules_by_n(a, decl), _rules_by_n(b, decl)
    shared = sorted(set(ra) & set(rb), key=lambda x: (len(x), x))
    if (ra or rb) and not shared:
        return Comparability(NONE, "no table size in common ("
                             f"{', '.join(sorted(ra)) or '–'} vs {', '.join(sorted(rb)) or '–'})")
    same_at = tuple(n for n in shared if ra[n] & rb[n])
    if shared and not same_at:
        diffs = sorted({p for n in shared for sig in ra[n] ^ rb[n]
                        for p in json.loads(sig)})
        return Comparability(NONE, "spec rule params differ at every shared table size"
                             + (f": {', '.join(diffs[:4])}" if diffs else ""),
                             rule_diffs=tuple(diffs))
    ns = tuple(int(n) if n.isdigit() else n for n in same_at)
    same_mod = str(a.module or "") == str(b.module or "")
    same_schema = (a.schema_hash or None) == (b.schema_hash or None)
    if same_mod and same_schema:
        return Comparability(H2H, "same module and rules: checkpoints can play each other",
                             ns)
    declared = [d for d in (rules_a, rules_b) if d is not None]
    if not same_mod and declared:
        ok = (rules_a is not None and _shares(rules_a, b.module, pkg)) or \
             (rules_b is not None and _shares(rules_b, a.module, pkg))
        if not ok:
            return Comparability(NONE, "the game declares that these modules do not share "
                                       "rules", ns)
    why = ("another module" if not same_mod else "another encoder schema")
    return Comparability(ANCHOR, f"same rules, {why}: compare through scores against "
                                 f"shared bots", ns)


def matrix(metas: Mapping[str, Any], *, rules: Mapping[str, Any] | None = None,
           pkg: str = "") -> dict[str, dict[str, dict[str, Any]]]:
    """{a: {b: comparability(a, b).to_json()}} over every ordered pair;
    rules maps a run to its module's RulesDecl."""
    rules = rules or {}
    runs = list(metas)
    out: dict[str, dict[str, dict[str, Any]]] = {r: {} for r in runs}
    for i, a in enumerate(runs):
        for b in runs[i + 1:]:
            c = comparability(metas[a], metas[b], rules_a=rules.get(a), rules_b=rules.get(b),
                              pkg=pkg).to_json()
            out[a][b] = out[b][a] = c
    return out


__all__ = ["Facet", "SeedGroup", "Comparability", "facets", "seed_groups", "single_seed_note",
           "comparability", "matrix", "values_of", "specs_of", "seeds_of", "group_of", "label_of",
           "GROUPS", "GROUP_LABELS", "H2H", "ANCHOR", "NONE"]
