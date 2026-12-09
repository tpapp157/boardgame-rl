"""Config machinery, schedules, run clocks and PlayConfig.

One frozen config object holds all settings, so self-play and training always
read the same numbers. Every field is a `knob` whose metadata carries its
class:
  free        applied at the next stage boundary
  data        feeds data_hash; a change opens a new config segment
              (`compatible=True`: the learner may mix segments across it)
  structural  refused on resume
and a `doc` rationale shown by `explain`.

Field types allowed in a @config_section (checked at class definition):
  bool, int, float, str, None; tuple/list of those (tuple[X, ...] or
  fixed tuple[X, Y]); dict[str, X]; bare `dict` / `list` / `tuple` (any
  JSON value inside); nested config sections; Schedule; tuples of
  sections; unions of any of these (`float | Schedule`, `X | None`).

Effective class of a nested leaf = the stricter of its own class and the
class of every enclosing field (free < data < structural), so a section
embedded with cls='structural' is structural throughout.
"""

from __future__ import annotations

import bisect
import copy
import dataclasses
import hashlib
import json
import math
import sys
import types
import typing
from collections.abc import Callable, Mapping
from typing import Any

from bgrl.core.errors import ConfigError

CLASSES = ("free", "data", "structural")
_RANK = {c: i for i, c in enumerate(CLASSES)}
CLOCKS = ("step", "epoch", "cycle")
_META_KEY = "bgrl"
_SECTION_FLAG = "__bgrl_config_section__"
_MISSING = dataclasses.MISSING

# config_version -> fn(dict at that version) -> dict at version + 1.
# RunConfig carries `config_version`; from_dict migrates any
# section that has that field up to the class default before checking keys.
MIGRATIONS: dict[int, Callable[[dict], dict]] = {}


# ----------------------------------------------------------------------------
# knob metadata
# ----------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class KnobMeta:
    cls: str = "free"
    doc: str = ""
    compatible: bool = False
    choices: tuple | None = None
    unit: str = ""


_DEFAULT_META = KnobMeta()


def knob(default: Any = _MISSING, *, cls: str = "free", doc: str = "",
         compatible: bool = False, choices: tuple | list | None = None,
         unit: str = "") -> Any:
    """A dataclass field with bgrl metadata. Mutable defaults (dict, list)
    are deep-copied per instance. Omit `default` for a required field."""
    if cls not in CLASSES:
        raise ConfigError(f"knob cls must be one of {CLASSES}, got {cls!r}")
    if compatible and cls != "data":
        raise ConfigError("knob(compatible=True) is only meaningful for cls='data'")
    meta = {_META_KEY: KnobMeta(cls=cls, doc=doc, compatible=compatible,
                                choices=None if choices is None else tuple(choices),
                                unit=unit)}
    if default is _MISSING:
        return dataclasses.field(metadata=meta)
    if isinstance(default, (dict, list, set)):
        return dataclasses.field(default_factory=lambda d=default: copy.deepcopy(d),
                                 metadata=meta)
    return dataclasses.field(default=default, metadata=meta)


def knob_meta(f: dataclasses.Field) -> KnobMeta:
    return f.metadata.get(_META_KEY, _DEFAULT_META)


def is_section(obj: Any) -> bool:
    """True for a @config_section class or instance."""
    cls = obj if isinstance(obj, type) else type(obj)
    return bool(cls.__dict__.get(_SECTION_FLAG, False))


# ----------------------------------------------------------------------------
# schedules and clocks
# ----------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Schedule:
    """Piecewise-linear value over a run clock; holds value[0] before at[0]
    and value[-1] after at[-1]. JSON: {"clock": .., "at": [..], "value": [..]}.
    A schedule edited mid-run is evaluated at the CURRENT clock value."""
    clock: str
    at: tuple[float, ...]
    value: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.clock not in CLOCKS:
            raise ConfigError(f"Schedule.clock must be one of {CLOCKS}, got {self.clock!r}")
        try:
            at = tuple(float(a) for a in self.at)
            value = tuple(float(v) for v in self.value)
        except (TypeError, ValueError) as e:
            raise ConfigError(f"Schedule at/value must be numbers: {e}") from None
        if not at or len(at) != len(value):
            raise ConfigError("Schedule needs len(at) == len(value) >= 1",
                              context={"at": list(at), "value": list(value)})
        if not all(math.isfinite(x) for x in at + value):
            raise ConfigError("Schedule at/value must be finite")
        if any(b <= a for a, b in zip(at, at[1:])):
            raise ConfigError("Schedule.at must be strictly increasing",
                              context={"at": list(at)})
        object.__setattr__(self, "at", at)
        object.__setattr__(self, "value", value)

    def __call__(self, clocks: RunClocks | Mapping[str, float]) -> float:
        t = float(clocks[self.clock] if isinstance(clocks, Mapping)
                  else getattr(clocks, self.clock))
        at, val = self.at, self.value
        if t <= at[0]:
            return val[0]
        if t >= at[-1]:
            return val[-1]
        i = bisect.bisect_right(at, t)          # at[i-1] <= t < at[i]
        a0, a1, v0, v1 = at[i - 1], at[i], val[i - 1], val[i]
        return v0 + (v1 - v0) * (t - a0) / (a1 - a0)

    value_at = __call__     # not `.at(t)`: `at` is a field

    @property
    def final(self) -> float:
        return self.value[-1]

    def to_json(self) -> dict:
        return {"clock": self.clock, "at": list(self.at), "value": list(self.value)}

    @classmethod
    def from_json(cls, d: Any, path: str = "") -> Schedule:
        if not isinstance(d, Mapping) or set(d) != {"clock", "at", "value"}:
            raise ConfigError(f"{path or 'schedule'}: expected "
                              "{'clock', 'at', 'value'}, got " + repr(d))
        if not isinstance(d["at"], (list, tuple)) or not isinstance(d["value"], (list, tuple)):
            raise ConfigError(f"{path or 'schedule'}: at/value must be lists")
        try:
            return cls(clock=d["clock"], at=tuple(d["at"]), value=tuple(d["value"]))
        except ConfigError as e:
            raise ConfigError(f"{path}: {e}" if path else str(e), context=e.context) from None


def resolve(x: float | Schedule, clocks: RunClocks | Mapping[str, float]) -> float:
    """A plain number, or a Schedule evaluated at `clocks`."""
    if isinstance(x, Schedule):
        return x(clocks)
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ConfigError(f"resolve() needs a number or Schedule, got {x!r}")
    return float(x)


# ----------------------------------------------------------------------------
# type nodes: annotations compiled once at class definition
# ----------------------------------------------------------------------------
_PRIMS = (bool, int, float, str)


def _compile(tp: Any, where: str) -> tuple:
    if tp is None or tp is type(None):
        return ("none",)
    if tp in _PRIMS:
        return ("prim", tp)
    if tp is Schedule:
        return ("sched",)
    if isinstance(tp, type) and is_section(tp):
        return ("sec", tp)
    if tp is dict:
        return ("json_map",)
    if tp in (list, tuple):
        return ("json_seq", tp)
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    if origin in (typing.Union, types.UnionType):
        return ("union", tuple(_compile(a, where) for a in args))
    if origin in (list, tuple):
        if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
            return ("seq", tuple, _compile(args[0], where))
        if origin is list and len(args) == 1:
            return ("seq", list, _compile(args[0], where))
        if origin is tuple and args and Ellipsis not in args:
            return ("fixed", tuple(_compile(a, where) for a in args))
    if origin is dict and len(args) == 2:
        if args[0] is not str:
            raise ConfigError(f"{where}: dict keys must be str (JSON), got {args[0]!r}")
        return ("map", _compile(args[1], where))
    raise ConfigError(f"{where}: unsupported config field type {tp!r}")


def _is_json(v: Any) -> bool:
    if v is None or isinstance(v, _PRIMS):
        return True
    if isinstance(v, (list, tuple)):
        return all(_is_json(x) for x in v)
    if isinstance(v, dict):
        return all(isinstance(k, str) and _is_json(x) for k, x in v.items())
    return False


def _describe(node: tuple) -> str:
    kind = node[0]
    if kind == "none":
        return "None"
    if kind == "prim":
        return node[1].__name__
    if kind == "sched":
        return "Schedule"
    if kind == "sec":
        return node[1].__name__
    if kind == "json_map":
        return "dict"
    if kind == "json_seq":
        return node[1].__name__
    if kind == "seq":
        return f"{node[1].__name__}[{_describe(node[2])}]"
    if kind == "fixed":
        return "tuple[" + ", ".join(_describe(n) for n in node[1]) + "]"
    if kind == "map":
        return f"dict[str, {_describe(node[1])}]"
    return " | ".join(_describe(n) for n in node[1])


def _convert(node: tuple, v: Any, path: str, from_json: bool) -> Any:
    """Type-check `v` against `node`, returning the canonical value (ints
    widened to float, lists frozen to tuples, JSON dicts to sections /
    schedules when `from_json`). ConfigError names `path`."""
    kind = node[0]
    if kind == "none":
        if v is None:
            return None
    elif kind == "prim":
        tp = node[1]
        if tp is bool:
            if isinstance(v, bool):
                return v
        elif tp is int:
            if isinstance(v, int) and not isinstance(v, bool):
                return v
        elif tp is float:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v)
        elif isinstance(v, str):
            return v
    elif kind == "sched":
        if isinstance(v, Schedule):
            return v
        if from_json and isinstance(v, Mapping):
            return Schedule.from_json(v, path)
    elif kind == "sec":
        if isinstance(v, node[1]):
            return v
        if from_json and isinstance(v, Mapping):
            return _from_dict(node[1], v, True, None, None, path)
    elif kind == "json_map":
        if isinstance(v, dict) and _is_json(v):
            return copy.deepcopy(v)
    elif kind == "json_seq":
        if isinstance(v, (list, tuple)) and _is_json(v):
            return node[1](copy.deepcopy(list(v)))
    elif kind == "seq":
        if isinstance(v, (list, tuple)):
            return node[1](_convert(node[2], x, f"{path}.{i}", from_json)
                           for i, x in enumerate(v))
    elif kind == "fixed":
        if isinstance(v, (list, tuple)) and len(v) == len(node[1]):
            return tuple(_convert(n, x, f"{path}.{i}", from_json)
                         for i, (n, x) in enumerate(zip(node[1], v)))
    elif kind == "map":
        if isinstance(v, Mapping) and all(isinstance(k, str) for k in v):
            return {k: _convert(node[1], x, f"{path}.{k}", from_json) for k, x in v.items()}
    elif kind == "union":
        errors = []
        # members are tried in declared order; the first that accepts wins
        for member in node[1]:
            try:
                return _convert(member, v, path, from_json)
            except ConfigError as e:
                errors.append(e)
        # a member that matched the value's shape but rejected its contents
        # (bad Schedule, bad nested key) says more than "expected X | Y"
        specific = [e for e in errors if not e.context.get("type_mismatch")
                    or e.context.get("path") != path]
        if specific:
            raise specific[0]
    raise ConfigError(f"{path}: expected {_describe(node)}, got {v!r}",
                      context={"path": path, "type_mismatch": True})


# ----------------------------------------------------------------------------
# @config_section
# ----------------------------------------------------------------------------
def config_section(cls: type) -> type:
    """Make `cls` a frozen, kw_only dataclass whose field types are checked
    at definition (ConfigError for unsupported types) and whose values are
    checked and canonicalised on construction. A user __post_init__ runs
    after the field checks (put cross-field validation there; raise
    ConfigError)."""
    caller = sys._getframe(1)
    localns = dict(caller.f_locals)
    for name, val in list(cls.__dict__.items()):
        if name.startswith("__") or isinstance(val, dataclasses.Field):
            continue
        if isinstance(val, (dict, list, set)) and name in cls.__dict__.get("__annotations__", {}):
            setattr(cls, name, dataclasses.field(
                default_factory=lambda d=val: copy.deepcopy(d)))
    user_post = cls.__dict__.get("__post_init__")

    def __post_init__(self) -> None:
        for f in dataclasses.fields(self):
            node = type(self).__bgrl_types__[f.name]
            v = getattr(self, f.name)
            path = f"{type(self).__name__}.{f.name}"
            cv = _convert(node, v, path, from_json=False)
            choices = knob_meta(f).choices
            if choices is not None and cv not in choices:
                raise ConfigError(f"{path}: {cv!r} not in {choices}",
                                  context={"path": path})
            if cv is not v:
                object.__setattr__(self, f.name, cv)
        if user_post is not None:
            user_post(self)

    cls.__post_init__ = __post_init__
    setattr(cls, _SECTION_FLAG, True)
    dc = dataclasses.dataclass(frozen=True, kw_only=True)(cls)
    try:
        hints = typing.get_type_hints(dc, globalns=vars(sys.modules[dc.__module__]),
                                      localns={**localns, dc.__name__: dc})
    except Exception as e:  # NameError on an unresolvable forward reference
        raise ConfigError(f"{dc.__name__}: cannot resolve field types: {e}") from None
    dc.__bgrl_types__ = {f.name: _compile(hints[f.name], f"{dc.__name__}.{f.name}")
                         for f in dataclasses.fields(dc)}
    return dc


def _fields(obj: Any) -> tuple[dataclasses.Field, ...]:
    return dataclasses.fields(obj)


# ----------------------------------------------------------------------------
# JSON IO
# ----------------------------------------------------------------------------
def _to_json(v: Any) -> Any:
    if isinstance(v, Schedule):
        return v.to_json()
    if is_section(v):
        return to_dict(v)
    if isinstance(v, (list, tuple)):
        return [_to_json(x) for x in v]
    if isinstance(v, dict):
        return {k: _to_json(x) for k, x in v.items()}
    return v


def to_dict(cfg: Any) -> dict:
    """JSON-ready dict of every field (sections nested, tuples as lists)."""
    if isinstance(cfg, Schedule):
        return cfg.to_json()
    if not is_section(cfg) or isinstance(cfg, type):
        raise ConfigError(f"to_dict needs a config section instance, got {cfg!r}")
    return {f.name: _to_json(getattr(cfg, f.name)) for f in _fields(cfg)}


def migrate(d: dict, target: int, migrations: Mapping[int, Callable[[dict], dict]] | None = None
            ) -> dict:
    """Run MIGRATIONS from d['config_version'] (missing = target) to target."""
    migrations = MIGRATIONS if migrations is None else migrations
    v = d.get("config_version", target)
    if isinstance(v, bool) or not isinstance(v, int):
        raise ConfigError(f"config_version must be an int, got {v!r}")
    if v > target:
        raise ConfigError(f"config_version {v} is newer than this code ({target})")
    while v < target:
        if v not in migrations:
            raise ConfigError(f"no migration from config_version {v}",
                              context={"from": v, "to": target})
        d = migrations[v](dict(d))
        v += 1
        d["config_version"] = v
    return d


def _from_dict(cls: type, d: Any, strict: bool, defaults_applied: list | None,
               ignored: list | None, prefix: str) -> Any:
    if not isinstance(d, Mapping):
        raise ConfigError(f"{prefix or cls.__name__}: expected an object for "
                          f"{cls.__name__}, got {d!r}", context={"path": prefix})
    d = dict(d)
    fields = {f.name: f for f in dataclasses.fields(cls)}
    if "config_version" in fields:
        f = fields["config_version"]
        if f.default is not _MISSING:
            d = migrate(d, f.default)
    dot = f"{prefix}." if prefix else ""
    unknown = sorted(k for k in d if k not in fields)
    if unknown:
        paths = [dot + str(k) for k in unknown]
        if strict:
            raise ConfigError(f"unknown config key(s): {', '.join(paths)}",
                              context={"paths": paths})
        if ignored is not None:
            ignored.extend(paths)
    kwargs = {}
    for name, f in fields.items():
        path = dot + name
        if name in d:
            node = cls.__bgrl_types__[name]
            if node[0] == "sec" or (node[0] == "union" and any(n[0] == "sec" for n in node[1])):
                kwargs[name] = _convert_nested(node, d[name], path, strict,
                                               defaults_applied, ignored)
            else:
                kwargs[name] = _convert(node, d[name], path, from_json=True)
        elif f.default is _MISSING and f.default_factory is _MISSING:
            raise ConfigError(f"missing required config key {path}", context={"path": path})
        elif defaults_applied is not None:
            defaults_applied.append(path)
    try:
        return cls(**kwargs)
    except ConfigError as e:
        if prefix:
            raise ConfigError(f"{prefix}: {e}", context=e.context) from None
        raise
    except (TypeError, ValueError) as e:
        raise ConfigError(f"{prefix or cls.__name__}: {e}") from None


def _convert_nested(node: tuple, v: Any, path: str, strict: bool,
                    defaults_applied: list | None, ignored: list | None) -> Any:
    """Like _convert for section-typed fields, but threads strict and the
    report lists into the nested section."""
    secs = [node] if node[0] == "sec" else [n for n in node[1] if n[0] == "sec"]
    if isinstance(v, Mapping) and len(secs) == 1:
        return _from_dict(secs[0][1], v, strict, defaults_applied, ignored, path)
    return _convert(node, v, path, from_json=True)


def from_dict(cls: type, d: Mapping, *, strict: bool = True,
              defaults_applied: list[str] | None = None,
              ignored: list[str] | None = None) -> Any:
    """Build `cls` from a JSON dict. Unknown keys raise ConfigError (strict)
    or are appended to `ignored`. Missing keys take their defaults and their
    dotted paths are appended to `defaults_applied` so the caller logs them.
    A section with a `config_version` field is migrated first."""
    if not is_section(cls):
        raise ConfigError(f"from_dict needs a config section class, got {cls!r}")
    return _from_dict(cls, d, strict, defaults_applied, ignored, "")


def dumps(cfg: Any, *, indent: int | None = 1) -> str:
    return json.dumps(to_dict(cfg), indent=indent, sort_keys=False)


def loads(cls: type, text: str, **kw: Any) -> Any:
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        raise ConfigError(f"config is not valid JSON: {e}") from None
    return from_dict(cls, d, **kw)


# ----------------------------------------------------------------------------
# overrides  ('a.b.c=VALUE')
# ----------------------------------------------------------------------------
def _parse_override(item: str) -> tuple[list[str], str]:
    if "=" not in item:
        raise ConfigError(f"override {item!r} is not 'path=value'")
    path, raw = item.split("=", 1)
    keys = path.strip().split(".")
    if not path.strip() or any(not k for k in keys):
        raise ConfigError(f"override {item!r}: bad path")
    return keys, raw


def _set_path(d: dict, keys: list[str], value: Any, full: str) -> None:
    """Set `value` at `keys` inside the JSON tree of a config. Sections are
    dicts here; unknown section keys are caught by the strict from_dict that
    follows (which names the path), so this only walks existing nodes."""
    node: Any = d
    for i, k in enumerate(keys):
        here = ".".join(keys[: i + 1])
        last = i == len(keys) - 1
        if isinstance(node, dict):
            if last:
                node[k] = value
                return
            if not isinstance(node.get(k), (dict, list)):
                raise ConfigError(f"override {full}: {here} is not a section, "
                                  "mapping or list (set it whole)", context={"path": here})
            node = node[k]
        elif isinstance(node, list):
            if not k.isdigit() or int(k) >= len(node):
                raise ConfigError(f"override {full}: bad index {here}", context={"path": here})
            if last:
                node[int(k)] = value
                return
            node = node[int(k)]
        else:  # pragma: no cover - guarded above
            raise ConfigError(f"override {full}: cannot descend into {here}",
                              context={"path": here})


def apply_overrides(cfg: Any, overrides: list[str] | tuple[str, ...]) -> Any:
    """Apply 'a.b.c=VALUE' strings (VALUE parsed as JSON, else a bare
    string) and return a new, fully re-validated config. All overrides are
    applied before validation, so mutually dependent knobs can change
    together. Errors are ConfigError naming the path."""
    if not overrides:
        return cfg
    cls = type(cfg)
    d = to_dict(cfg)
    for item in overrides:
        keys, raw = _parse_override(item)
        try:
            val = json.loads(raw)
        except json.JSONDecodeError:
            val = raw
        if not isinstance(val, str):
            # a str field given a JSON-looking value ('tag=123') keeps the
            # raw text when the parsed value does not fit the field
            node = _node_at(cls, keys)
            if node is not None and _accepts_str(node):
                try:
                    _convert(node, val, item, from_json=True)
                except ConfigError:
                    val = raw
        _set_path(d, keys, val, item)
    return from_dict(cls, d)


def _accepts_str(node: tuple) -> bool:
    if node == ("prim", str):
        return True
    return node[0] == "union" and any(_accepts_str(n) for n in node[1])


def _node_at(cls: type, keys: list[str]) -> tuple | None:
    """The type node at a dotted path, or None when it cannot be told."""
    node: tuple = ("sec", cls)
    for k in keys:
        cands = [node] if node[0] != "union" else list(node[1])
        nxt = None
        for n in cands:
            if n[0] == "sec":
                if k in n[1].__bgrl_types__:
                    nxt = n[1].__bgrl_types__[k]
            elif n[0] == "map":
                nxt = n[1]
            elif n[0] == "seq" and k.isdigit():
                nxt = n[2]
            elif n[0] == "fixed" and k.isdigit() and int(k) < len(n[1]):
                nxt = n[1][int(k)]
            if nxt is not None:
                break
        if nxt is None:
            return None
        node = nxt
    return node


# ----------------------------------------------------------------------------
# flatten, hashes, diff, explain
# ----------------------------------------------------------------------------
def _stricter(a: str, b: str) -> str:
    return a if _RANK[a] >= _RANK[b] else b


def _leaves(cfg: Any, prefix: str = "", inherited: str = "free",
            game_cfg_cls: type | None = None) -> list[tuple[str, Any, str, KnobMeta]]:
    """(path, json_value, effective_cls, meta) for every leaf knob."""
    out = []
    for f in _fields(cfg):
        meta = knob_meta(f)
        eff = _stricter(meta.cls, inherited)
        path = f"{prefix}{f.name}"
        v = getattr(cfg, f.name)
        if (game_cfg_cls is not None and not prefix and f.name == "game"
                and isinstance(v, dict)):
            v = from_dict(game_cfg_cls, v)
        if is_section(v):
            out.extend(_leaves(v, path + ".", eff))
        elif (isinstance(v, tuple) and v and all(is_section(x) for x in v)):
            for i, x in enumerate(v):
                out.extend(_leaves(x, f"{path}.{i}.", eff))
        else:
            out.append((path, _to_json(v), eff, meta))
    return out


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_hashes(cfg: Any, game_cfg_cls: type | None = None) -> tuple[str, str]:
    """(data_hash, full_hash): sha256 hex of the canonical JSON of the
    'data'-class leaves only / of every leaf. If `game_cfg_cls` is given, a
    top-level `game` field held as a plain dict is read as that class, so
    its data fields (and defaults) count. Display with short_hash()."""
    leaves = _leaves(cfg, game_cfg_cls=game_cfg_cls)
    data = {p: v for p, v, c, _ in leaves if c == "data"}
    full = {p: v for p, v, _, _ in leaves}
    return (hashlib.sha256(_canonical(data).encode()).hexdigest(),
            hashlib.sha256(_canonical(full).encode()).hexdigest())


def short_hash(h: str) -> str:
    return h[:16]


def _diff(old: Any, new: Any, prefix: str, inherited: str,
          game_cfg_cls: type | None, out: list) -> None:
    for f in _fields(old):
        meta = knob_meta(f)
        eff = _stricter(meta.cls, inherited)
        path = f"{prefix}{f.name}"
        a, b = getattr(old, f.name), getattr(new, f.name)
        if game_cfg_cls is not None and not prefix and f.name == "game":
            a = from_dict(game_cfg_cls, a) if isinstance(a, dict) else a
            b = from_dict(game_cfg_cls, b) if isinstance(b, dict) else b
        if is_section(a) and type(a) is type(b):
            _diff(a, b, path + ".", eff, None, out)
        elif (isinstance(a, tuple) and isinstance(b, tuple) and len(a) == len(b) and a
              and all(is_section(x) and type(x) is type(y) for x, y in zip(a, b))):
            for i, (x, y) in enumerate(zip(a, b)):
                _diff(x, y, f"{path}.{i}.", eff, None, out)
        else:
            ja, jb = _to_json(a), _to_json(b)
            if _canonical(ja) != _canonical(jb):
                out.append((path, ja, jb, eff))


def diff(old: Any, new: Any, *, game_cfg_cls: type | None = None
         ) -> list[tuple[str, Any, Any, str]]:
    """[(path, old_json, new_json, cls)] for every changed leaf; cls is the
    effective class. Use meta_at(cfg, path) for `compatible`."""
    if type(old) is not type(new):
        raise ConfigError(f"diff of different config classes {type(old).__name__} "
                          f"and {type(new).__name__}")
    out: list = []
    _diff(old, new, "", "free", game_cfg_cls, out)
    return out


def meta_at(cfg_or_cls: Any, path: str, *, game_cfg_cls: type | None = None
            ) -> tuple[str, KnobMeta]:
    """(effective_cls, meta of the innermost field) for a dotted path as
    diff() reports it. List indices into tuples of sections descend; any
    other key below a non-section field resolves to that field."""
    sec: type | None = cfg_or_cls if isinstance(cfg_or_cls, type) else type(cfg_or_cls)
    eff, meta = "free", _DEFAULT_META
    keys = path.split(".")
    i = 0
    while i < len(keys) and sec is not None:
        k = keys[i]
        fields = {f.name: f for f in dataclasses.fields(sec)}
        if k not in fields:
            raise ConfigError(f"no config field {'.'.join(keys[: i + 1])}",
                              context={"path": path})
        meta = knob_meta(fields[k])
        eff = _stricter(meta.cls, eff)
        if i == 0 and k == "game" and game_cfg_cls is not None:
            sec, i = game_cfg_cls, i + 1
            continue
        node = sec.__bgrl_types__[k]
        cands = [node] if node[0] != "union" else list(node[1])
        sec = next((n[1] for n in cands if n[0] == "sec"), None)
        if sec is None and i + 1 < len(keys) and keys[i + 1].isdigit():
            sec = next((n[2][1] for n in cands if n[0] == "seq" and n[2][0] == "sec"), None)
            if sec is not None:
                i += 1
        i += 1
    return eff, meta


def _explain_rows(obj: Any, prefix: str, inherited: str, rows: list) -> None:
    is_cls = isinstance(obj, type)
    for f in dataclasses.fields(obj):
        meta = knob_meta(f)
        eff = _stricter(meta.cls, inherited)
        path = f"{prefix}{f.name}"
        if is_cls:
            if f.default is not _MISSING:
                v = f.default
            elif f.default_factory is not _MISSING:
                v = f.default_factory()
            else:
                v = _MISSING
        else:
            v = getattr(obj, f.name)
        node = (obj if is_cls else type(obj)).__bgrl_types__[f.name]
        if is_section(v) and not isinstance(v, type):
            _explain_rows(v, path + ".", eff, rows)
            continue
        if v is _MISSING and node[0] == "sec":
            _explain_rows(node[1], path + ".", eff, rows)
            continue
        shown = "<required>" if v is _MISSING else _canonical(_to_json(v))
        extra = []
        if meta.unit:
            extra.append(f"unit={meta.unit}")
        if meta.choices is not None:
            extra.append("choices=" + "|".join(str(c) for c in meta.choices))
        if meta.compatible:
            extra.append("compatible")
        rows.append((path, shown, eff, " ".join(extra), meta.doc))


def explain(cfg_or_cls: Any) -> str:
    """One line per leaf knob: path = value  [class extra]  doc."""
    if not is_section(cfg_or_cls):
        raise ConfigError(f"explain needs a config section, got {cfg_or_cls!r}")
    rows: list = []
    _explain_rows(cfg_or_cls, "", "free", rows)
    lines = []
    for path, shown, eff, extra, doc in rows:
        tag = f"[{eff}{' ' + extra if extra else ''}]"
        lines.append(f"{path} = {shown}  {tag}  {doc}".rstrip())
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# RunClocks and PlayConfig
# ----------------------------------------------------------------------------
@config_section
class RunClocks:
    """Run clocks; stored in every checkpoint and continued on resume."""
    step: int = knob(0, doc="learner optimiser steps", unit="steps")
    epoch: int = knob(0, doc="learner epochs", unit="epochs")
    cycle: int = knob(0, doc="run-driver cycles (self-play + train + eval)",
                      unit="cycles")

    def __post_init__(self) -> None:
        for name in CLOCKS:
            if getattr(self, name) < 0:
                raise ConfigError(f"RunClocks.{name} must be >= 0")

    def __getitem__(self, name: str) -> int:
        if name not in CLOCKS:
            raise KeyError(name)
        return getattr(self, name)

    def advance(self, **deltas: int) -> RunClocks:
        unknown = set(deltas) - set(CLOCKS)
        if unknown:
            raise ConfigError(f"unknown clock(s) {sorted(unknown)}")
        return dataclasses.replace(self, **{k: getattr(self, k) + v
                                            for k, v in deltas.items()})


def _positive(x: float | Schedule) -> bool:
    vals = x.value if isinstance(x, Schedule) else (x,)
    return all(v > 0 for v in vals)


@config_section
class PlayConfig:
    """How games are played (embedded as `play` by SelfPlayConfig and
    EvalConfig)."""
    temperature: float | Schedule = knob(
        1.0, doc="sampling temperature T; the logged mu is the TEMPERED "
                 "distribution, so learner ratios stay correct")
    greedy: bool = knob(
        False, doc="argmax decisions; such steps are logged sampled=False")
    random_opening_plies: int = knob(
        0, cls="data", unit="plies",
        doc="uniform-random opening plies, logged sampled=False (opening "
            "diversity; changes the state distribution in shards)")
    turn_cap: int | None = knob(
        None, unit="turns",
        doc="truncate games after this many turns; None: GameModule.turn_cap(spec)")
    max_decisions: int = knob(
        100_000, unit="decisions",
        doc="guard against endless games: EngineError if a game exceeds it")
    bootstrap: str = knob(
        "value", cls="data", choices=("value", "none", "heuristic_blend"),
        doc="what truncated games bootstrap from: the model's value, nothing, "
            "or a blend with the game's heuristic (needs bootstrap_blend)")
    bootstrap_blend: Schedule | None = knob(
        None, doc="weight on the heuristic in heuristic_blend; required with "
                  "it and must anneal to 0, so the model's own value takes over")
    symmetry: bool = knob(
        False, cls="data",
        doc="apply a random game symmetry at encode time")
    log_others: str = knob(
        "none", choices=("none", "value", "value+policy"),
        doc="also log rows for non-learner seats (role='other'); they do not "
            "count toward the self-play quota")

    def __post_init__(self) -> None:
        if not _positive(self.temperature):
            raise ConfigError("temperature must be > 0 (use greedy=True for argmax)",
                              context={"field": "temperature"})
        if self.random_opening_plies < 0:
            raise ConfigError("random_opening_plies must be >= 0")
        if self.turn_cap is not None and self.turn_cap < 1:
            raise ConfigError("turn_cap must be >= 1 or None")
        if self.max_decisions < 1:
            raise ConfigError("max_decisions must be >= 1")
        if self.bootstrap == "heuristic_blend":
            if self.bootstrap_blend is None:
                raise ConfigError("bootstrap='heuristic_blend' needs bootstrap_blend",
                                  context={"field": "bootstrap_blend"})
            if self.bootstrap_blend.final != 0.0:
                raise ConfigError("bootstrap_blend must anneal to 0.0 "
                                  f"(final value {self.bootstrap_blend.final})",
                                  context={"field": "bootstrap_blend"})
        if self.bootstrap_blend is not None and not all(
                0.0 <= v <= 1.0 for v in self.bootstrap_blend.value):
            raise ConfigError("bootstrap_blend values must lie in [0, 1]")


__all__ = ["CLASSES", "CLOCKS", "MIGRATIONS", "KnobMeta", "knob", "knob_meta",
           "is_section", "config_section", "Schedule", "RunClocks", "resolve",
           "to_dict", "from_dict", "dumps", "loads", "migrate", "apply_overrides",
           "config_hashes", "short_hash", "diff", "meta_at", "explain", "PlayConfig"]
