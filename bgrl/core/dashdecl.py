"""Dashboard declarations of a game: GameHooks.dash.

A game describes, as PLAIN DATA, what the training dashboard (bgrl.dash)
should know about it beyond what it finds on its own. Games never import
bgrl.dash: they set GameHooks(dash={...}) (a dict, or a DashDecl) and the
dashboard validates it with DashDecl.from_value. Every field is optional:

  panels   [PanelDecl] extra charts:
             id        unique, [a-z0-9_]
             title     shown above the chart (default: the id)
             tab       'game' (default) | 'health'
             kind      line | area | stacked | bar | heatmap | table | stat
             series    [glob over metric keys], e.g. 'game_diag.premium_*'
             x         step (default) | cycle | time
             split_by  family | phase | num_players | role | row_role |
                       seating_entry | none (default), or a dimension the
                       declaration's own `fanout` names:
                         role      the GAME role of a seat (GameModule.role_of:
                                   'side_a' / 'side_b'), e.g. the per_role
                                   results of each round
                         row_role  learner vs other training rows
                       `seat` is not an option: no framework key is logged per
                       seat (use role or a declared fanout)
             scale     a scale id (optional; the dashboard refuses to draw
                       two scales on one axis)
             thresholds [number | {value, label}] horizontal guide lines
             help      one or two sentences: what to look for
  labels   {key glob: LabelDecl(label, unit, fmt, kind, help)}; kind is one of
           rate | per_seat_share | game_units | count; help is the key's
           info text (one or two sentences: what it measures, how to read
           it), shown instead of the generic one. per_seat_share keys
           are drawn as share x N with a fair-share line. A glob containing
           '=' names a split VALUE ('family=big_*': 'big board'), never
           a key (dash.decl.split_label).
  passive  [head / move glob] moves that mean "do nothing" (pass, stop,
           discard): the generic retreat-to-inaction panel
  rules    RulesDecl(rule_keys [dotted game.* / spec params that are RULES],
           shares_rules_with ['module' or 'module:attr' of the package whose
           engine plays the same game]) -> comparability between runs
  states   'module:fn' (or a callable) -> labelled states for the gallery
  metrics  {name: 'module:fn'} (ctx) -> table rows, run for the Game view off
           the request thread (never by the collector)
  figures  {name: 'module:fn'} (ctx) -> a Plotly figure dict or an SVG string
           A metrics / figures entry is 'module:fn', a callable, or a dict
           FnDecl {fn, title?, help?, columns?}:
             fn        'module:fn' or a callable (required)
             title     the card's title (default: the name in words)
             help      the card's info text (one or two sentences); default:
                       the dashboard's generic text for a declared table /
                       figure
             columns   {column: help} info texts for the table's own columns
                       (metrics); a column without one shows no icon
           DashDecl.metrics / .figures keep {name: fn ref} either way;
           DashDecl.fn_decl(kind, name) gives the FnDecl
  timeout_s  seconds a metrics / figures call may take (default 20); a call
           that runs longer shows "timed out after N s" in its card
  fanout   {container glob: [dim names]}: the ids under a
           container of the game's own metrics become DIMENSIONS of one key
           instead of one key each, like the framework's per_family.<f>:
           {'game_diag.cards_by_role': ['role', 'card']} turns
           game_diag.cards_by_role.side_a.scout.bought into the key
           game_diag.cards_by_role.bought with dims {role, card}. The glob is
           matched against the key's leading segments (as many as the glob
           has); dim names are [a-z0-9_] and become split_by options
  allow    [key glob]: metric subtrees the dashboard skips by default (its
           DENY list: per-actor perf, shutdown, ...) that this game wants
           read; a glob matches a key or any key under it
  display_name  the game's name in the page header ('Side Game'); default:
           the GameModule's name, else the package name as written

The `ctx` a metrics / figures function receives is a DeclCtx of version
CTX_API_VERSION: plain lists / dicts through
ctx.series(key, split=None), ctx.keys(glob), ctx.config, ctx.spec_families,
ctx.shards(cycle=None), ctx.run_dir, ctx.run, ctx.game, ctx.api_version.
docs/reference/dashboard.md has the reference.

validate() checks types, kinds, globs and the 'module:attr' form. It never
imports the callables (that would pull the game's heavy code into the
dashboard's collector); the dashboard resolves them lazily. stdlib only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields
from typing import Any, Mapping

from bgrl.core.errors import ConfigError

PANEL_KINDS = ("line", "area", "stacked", "bar", "heatmap", "table", "stat")
PANEL_TABS = ("game", "health")
PANEL_X = ("step", "cycle", "time")
# 'role' = the game's role of a seat (GameModule.role_of); 'row_role' = learner vs
# other training rows. 'seat' is missing on purpose: no framework key carries a
# seat dimension
SPLIT_BY = ("family", "phase", "num_players", "role", "row_role", "seating_entry", "none")
SEAT_HINT = "no framework key has a seat dimension; use role or a declared fanout"
LABEL_KINDS = ("rate", "per_seat_share", "game_units", "count")
CTX_API_VERSION = 2               # DeclCtx: what a metrics / figures function receives
DEFAULT_TIMEOUT_S = 20.0          # a declared call's time-out unless dash.timeout_s says
MAX_TIMEOUT_S = 600.0
_ID = re.compile(r"^[a-z0-9_]+$")


def _err(path: str, msg: str, **ctx: Any) -> ConfigError:
    return ConfigError(f"GameHooks.dash{path}: {msg}", context={"field": f"dash{path}", **ctx})


def check_glob(g: Any, path: str) -> str:
    """A key glob: a non-empty string without whitespace whose '[' sets are
    closed (fnmatch would silently treat an open '[' as a literal)."""
    if not isinstance(g, str) or not g or any(c.isspace() for c in g):
        raise _err(path, f"glob must be a non-empty string without spaces, got {g!r}")
    i = 0
    while i < len(g):
        if g[i] == "[":
            j = g.find("]", i + 2 if g[i + 1:i + 2] in ("!", "]") else i + 1)
            if j < 0:
                raise _err(path, f"glob {g!r} has an unclosed '['")
            i = j
        i += 1
    return g


def check_ref(v: Any, path: str) -> Any:
    """'module:attr' (both parts non-empty) or a callable."""
    if callable(v):
        return v
    if not isinstance(v, str) or v.count(":") != 1 or not all(v.split(":")):
        raise _err(path, f"expected 'module:attr' or a callable, got {v!r}")
    return v


def _str(v: Any, path: str) -> str:
    if not isinstance(v, str):
        raise _err(path, f"expected a string, got {type(v).__name__}")
    return v


def _seq(v: Any, path: str) -> tuple:
    if isinstance(v, (str, bytes)) or not isinstance(v, (list, tuple)):
        raise _err(path, f"expected a list, got {type(v).__name__}")
    return tuple(v)


def _choice(v: Any, allowed: tuple[str, ...], path: str) -> str:
    if v not in allowed:
        raise _err(path, f"{v!r} is not one of {', '.join(allowed)}")
    return v


def _from_dict(cls: type, d: Any, path: str) -> dict:
    """Mapping -> kwargs for cls; unknown keys are errors (like GameHooks)."""
    if isinstance(d, cls):
        return {f.name: getattr(d, f.name) for f in fields(cls)}
    if not isinstance(d, Mapping):
        raise _err(path, f"expected a dict, got {type(d).__name__}")
    known = {f.name for f in fields(cls)}
    bad = sorted(set(d) - known)
    if bad:
        raise _err(path, f"unknown field(s) {bad}; known: {sorted(known)}")
    return dict(d)


@dataclass(frozen=True)
class LabelDecl:
    label: str = ""
    unit: str = ""
    fmt: str = ""
    kind: str | None = None
    help: str = ""                 # the key's info text in the dashboard

    @classmethod
    def parse(cls, d: Any, path: str) -> "LabelDecl":
        if isinstance(d, str):                       # shorthand: just the label
            d = {"label": d}
        kw = _from_dict(cls, d, path)
        for k in ("label", "unit", "fmt", "help"):
            if k in kw:
                _str(kw[k], f"{path}.{k}")
        if kw.get("kind") is not None:
            _choice(kw["kind"], LABEL_KINDS, f"{path}.kind")
        return cls(**kw)


@dataclass(frozen=True)
class PanelDecl:
    id: str
    title: str = ""
    tab: str = "game"
    kind: str = "line"
    series: tuple[str, ...] = ()
    x: str = "step"
    split_by: str = "none"
    scale: str | None = None
    thresholds: tuple = ()
    help: str = ""

    @classmethod
    def parse(cls, d: Any, path: str, dims: tuple[str, ...] = ()) -> "PanelDecl":
        """dims: the dimension names the declaration's fanout adds (valid
        split_by values besides SPLIT_BY)."""
        kw = _from_dict(cls, d, path)
        if "id" not in kw:
            raise _err(path, "a panel needs an 'id'")
        pid = _str(kw["id"], f"{path}.id")
        if not _ID.match(pid):
            raise _err(f"{path}.id", f"{pid!r}: use lower-case letters, digits and '_'")
        for k in ("title", "help"):
            if k in kw:
                _str(kw[k], f"{path}.{k}")
        _choice(kw.get("tab", "game"), PANEL_TABS, f"{path}.tab")
        _choice(kw.get("kind", "line"), PANEL_KINDS, f"{path}.kind")
        _choice(kw.get("x", "step"), PANEL_X, f"{path}.x")
        split = kw.get("split_by", "none")
        if split == "seat" and "seat" not in dims:
            raise _err(f"{path}.split_by", f"'seat' is not a split: {SEAT_HINT}")
        if split not in dims:
            _choice(split, SPLIT_BY, f"{path}.split_by")
        series = _seq(kw.get("series", ()), f"{path}.series")
        if not series:
            raise _err(f"{path}.series", "a panel needs at least one series glob")
        kw["series"] = tuple(check_glob(g, f"{path}.series[{i}]") for i, g in enumerate(series))
        if kw.get("scale") is not None:
            _str(kw["scale"], f"{path}.scale")
        th = _seq(kw.get("thresholds", ()), f"{path}.thresholds")
        for i, t in enumerate(th):
            tp = f"{path}.thresholds[{i}]"
            if isinstance(t, Mapping):
                if set(t) - {"value", "label"} or not _num(t.get("value")):
                    raise _err(tp, "expected a number or {value, label}")
                if "label" in t:
                    _str(t["label"], f"{tp}.label")
            elif not _num(t):
                raise _err(tp, f"expected a number or {{value, label}}, got {t!r}")
        kw["thresholds"] = th
        return cls(**kw)


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


@dataclass(frozen=True)
class FnDecl:
    """One declared metrics / figures function and its reader-facing text.
    The plain 'module:fn' / callable form is FnDecl(fn=ref)."""
    fn: Any
    title: str = ""
    help: str = ""
    columns: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def parse(cls, d: Any, path: str) -> "FnDecl":
        if not isinstance(d, (Mapping, FnDecl)):                  # the short form
            return cls(fn=check_ref(d, path))
        kw = _from_dict(cls, d, path)
        if "fn" not in kw:
            raise _err(path, "a dict entry needs 'fn' ('module:fn' or a callable)")
        kw["fn"] = check_ref(kw["fn"], f"{path}.fn")
        for k in ("title", "help"):
            if k in kw:
                _str(kw[k], f"{path}.{k}")
        cols = kw.get("columns")
        cols = {} if cols is None else cols
        if not isinstance(cols, Mapping):
            raise _err(f"{path}.columns", "expected a dict {column: help}")
        for c, t in cols.items():
            if not isinstance(c, str) or not c:
                raise _err(f"{path}.columns", f"column name {c!r}: expected a non-empty string")
            _str(t, f"{path}.columns[{c!r}]")
        kw["columns"] = dict(cols)
        return cls(**kw)


@dataclass(frozen=True)
class RulesDecl:
    rule_keys: tuple[str, ...] = ()
    shares_rules_with: tuple[str, ...] = ()

    @classmethod
    def parse(cls, d: Any, path: str) -> "RulesDecl":
        kw = _from_dict(cls, d, path)
        keys = _seq(kw.get("rule_keys", ()), f"{path}.rule_keys")
        kw["rule_keys"] = tuple(check_glob(k, f"{path}.rule_keys[{i}]")
                                for i, k in enumerate(keys))
        mods = _seq(kw.get("shares_rules_with", ()), f"{path}.shares_rules_with")
        for i, m in enumerate(mods):
            mp = f"{path}.shares_rules_with[{i}]"
            if not isinstance(m, str) or not m or any(c.isspace() for c in m) \
                    or m.count(":") > 1:
                raise _err(mp, f"expected 'module' or 'module:attr', got {m!r}")
        kw["shares_rules_with"] = mods
        return cls(**kw)


@dataclass(frozen=True)
class DashDecl:
    """The validated GameHooks.dash (module docstring)."""
    panels: tuple[PanelDecl, ...] = ()
    labels: Mapping[str, LabelDecl] = field(default_factory=dict)
    passive: tuple[str, ...] = ()
    rules: RulesDecl | None = None
    states: Any = None
    metrics: Mapping[str, Any] = field(default_factory=dict)
    figures: Mapping[str, Any] = field(default_factory=dict)
    timeout_s: float = DEFAULT_TIMEOUT_S
    fanout: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    allow: tuple[str, ...] = ()
    display_name: str | None = None
    # {'metrics' | 'figures': {name: FnDecl}}: every entry's fn, title, help
    # and column help (filled by from_value; not a GameHooks.dash field)
    fn_decls: Mapping[str, Mapping[str, FnDecl]] = field(default_factory=dict)

    @property
    def fanout_dims(self) -> tuple[str, ...]:
        """Every dimension name the declared fanout adds (sorted)."""
        return tuple(sorted({d for ds in self.fanout.values() for d in ds}))

    def fn_decl(self, kind: str, name: str) -> FnDecl | None:
        """The FnDecl of a declared metrics / figures entry (None: not declared)."""
        ref = getattr(self, kind, {}).get(name) if kind in ("metrics", "figures") else None
        if ref is None:
            return None
        return (self.fn_decls.get(kind) or {}).get(name) or FnDecl(fn=ref)

    @classmethod
    def from_value(cls, v: Any) -> "DashDecl":
        """GameHooks.dash (None, a dict or a DashDecl) -> a validated DashDecl."""
        if v is None:
            return cls()
        if isinstance(v, Mapping) and "fn_decls" in v:
            raise _err("", "unknown field(s) ['fn_decls']: give metrics / figures entries "
                           "as {fn, title, help, columns}")
        kw = _from_dict(cls, v, "")
        if isinstance(v, DashDecl):                  # round-trip: the entries with their text
            for name in ("metrics", "figures"):
                fd = v.fn_decls.get(name) or {}
                kw[name] = {n: fd.get(n, ref) for n, ref in (kw.get(name) or {}).items()}
        fanout = _fanout(kw.get("fanout"))
        dims = tuple(sorted({d for ds in fanout.values() for d in ds}))
        panels = tuple(PanelDecl.parse(p, f".panels[{i}]", dims)
                       for i, p in enumerate(_seq(kw.get("panels", ()), ".panels")))
        ids = [p.id for p in panels]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise _err(".panels", f"duplicate panel id(s) {dup}")
        labels_in = kw.get("labels") or {}
        if not isinstance(labels_in, Mapping):
            raise _err(".labels", "expected a dict {key glob: label}")
        labels = {check_glob(g, f".labels[{g!r}]"): LabelDecl.parse(d, f".labels[{g!r}]")
                  for g, d in labels_in.items()}
        passive = tuple(check_glob(g, f".passive[{i}]")
                        for i, g in enumerate(_seq(kw.get("passive", ()), ".passive")))
        rules = None if kw.get("rules") is None else RulesDecl.parse(kw["rules"], ".rules")
        states = None if kw.get("states") is None else check_ref(kw["states"], ".states")
        out: dict[str, dict] = {}
        fns: dict[str, dict[str, FnDecl]] = {}
        for name in ("metrics", "figures"):
            m = kw.get(name) or {}
            if not isinstance(m, Mapping):
                raise _err(f".{name}", "expected a dict {name: 'module:fn' | {fn, title, "
                                       "help, columns}}")
            fns[name] = {}
            for k, ent in m.items():
                if not isinstance(k, str) or not _ID.match(k):
                    raise _err(f".{name}", f"name {k!r}: use lower-case letters, digits, '_'")
                fns[name][k] = FnDecl.parse(ent, f".{name}[{k!r}]")
            out[name] = {k: f.fn for k, f in fns[name].items()}
        to = kw.get("timeout_s", DEFAULT_TIMEOUT_S)
        if not _num(to) or not 0 < to <= MAX_TIMEOUT_S:
            raise _err(".timeout_s", f"expected seconds in (0, {MAX_TIMEOUT_S:g}], got {to!r}")
        allow = tuple(check_glob(g, f".allow[{i}]")
                      for i, g in enumerate(_seq(kw.get("allow", ()), ".allow")))
        name = kw.get("display_name")
        if name is not None and (not isinstance(name, str) or not name.strip()
                                 or "\n" in name or len(name) > 60):
            raise _err(".display_name", f"expected a one-line name (1-60 characters), "
                                        f"got {name!r}")
        return cls(panels=panels, labels=labels, passive=passive, rules=rules,
                   states=states, metrics=out["metrics"], figures=out["figures"],
                   timeout_s=float(to), fanout=fanout, allow=allow,
                   display_name=name.strip() if name is not None else None, fn_decls=fns)

    def validate(self) -> "DashDecl":
        """Re-run the checks (a DashDecl built by hand); returns self."""
        DashDecl.from_value(self)
        return self


def _fanout(v: Any) -> dict[str, tuple[str, ...]]:
    """{container glob: [dim names]} -> validated {glob: (dims...)}."""
    if v is None:
        return {}
    if not isinstance(v, Mapping):
        raise _err(".fanout", "expected a dict {container glob: [dim names]}")
    out = {}
    for g, ds in v.items():
        p = f".fanout[{g!r}]"
        check_glob(g, p)
        if g.startswith(".") or g.endswith(".") or ".." in g:
            raise _err(p, f"container glob {g!r}: dotted segments, no empty ones")
        names = _seq(ds, p)
        if not names:
            raise _err(p, "name at least one dimension")
        for i, d in enumerate(names):
            if not isinstance(d, str) or not _ID.match(d):
                raise _err(f"{p}[{i}]", f"dimension {d!r}: use lower-case letters, digits, '_'")
        if len(set(names)) != len(names):
            raise _err(p, f"repeated dimension in {list(names)}")
        out[g] = tuple(names)
    return out


def validate(value: Any) -> DashDecl:
    """GameHooks.dash value -> DashDecl; ConfigError naming the field path."""
    return DashDecl.from_value(value)


__all__ = ["DashDecl", "PanelDecl", "LabelDecl", "FnDecl", "RulesDecl", "validate", "check_glob",
           "check_ref", "PANEL_KINDS", "PANEL_TABS", "PANEL_X", "SPLIT_BY", "LABEL_KINDS",
           "CTX_API_VERSION", "DEFAULT_TIMEOUT_S", "SEAT_HINT"]
