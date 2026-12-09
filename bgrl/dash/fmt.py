"""Number formatting for tables and tooltips. Applied in Python: the page
shows the strings it is given.

  elo(v)       signed integer ('+123', '-45'; '>+800' / '<-800' for a bound)
  prob(v)      percent, 1 dp ('45.2%')
  ms(v)        milliseconds, 1 dp below 10 ms, else 0 ('8.4 ms', '120 ms')
  mb(v)        megabytes, integer with thin-space thousands ('1 234 MB')
  count(n)     integer with thin-space thousands; compact from 1e6 ('1.2M')
  step(n)      training step: count, compact from 1e4 ('130k')
  num(v, sig)  general number, `sig` significant digits
  dur(s)       wall duration ('45 s', '12 min', '3 h 05 min')
  ci(lo, hi, f) '[lo, hi]' formatted with f
  datetime(ts) epoch seconds -> local '2026-11-28 23:34' (DATETIME_FORMAT)
A None / NaN / inf value formats as the en dash MISSING.

datetime() is THE date format of the dashboard: lib.js
datetime() mirrors it for the times the page formats itself (snapshot taken,
fitted at), and no page module uses toLocaleString (a test greps for it).

hover(rows) builds a Plotly hovertemplate from labelled customdata columns;
the builders put pre-formatted strings into customdata, so Plotly never
formats a number. Torch-free.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Sequence

THIN = " "              # thin space: thousands separator
MISSING = "–"           # en dash


def _ok(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _group(n: int) -> str:
    s = f"{abs(n):,}".replace(",", THIN)
    return ("-" if n < 0 else "") + s


def elo(v: Any, bound: str | None = None) -> str:
    if not _ok(v):
        return MISSING
    s = f"{round(v):+d}" if round(v) != 0 else "0"
    return {"lower": ">", "upper": "<"}.get(bound or "", "") + s


def prob(v: Any, dp: int = 1) -> str:
    return f"{100.0 * v:.{dp}f}%" if _ok(v) else MISSING


def ms(v: Any) -> str:
    if not _ok(v):
        return MISSING
    return f"{v:.1f} ms" if abs(v) < 10 else f"{_group(int(round(v)))} ms"


def mb(v: Any) -> str:
    return f"{_group(int(round(v)))} MB" if _ok(v) else MISSING


def _compact(v: float) -> str:
    for div, suf in ((1e9, "G"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= div:
            x = v / div
            return (f"{x:.0f}" if abs(x) >= 100 or float(x).is_integer() else f"{x:.1f}") + suf
    return str(int(round(v)))


def count(v: Any) -> str:
    if not _ok(v):
        return MISSING
    return _compact(float(v)) if abs(v) >= 1e6 else _group(int(round(v)))


def step(v: Any) -> str:
    if not _ok(v):
        return MISSING
    return _compact(float(v)) if abs(v) >= 1e4 else _group(int(round(v)))


def num(v: Any, sig: int = 3) -> str:
    if not _ok(v):
        return MISSING
    if v == 0:
        return "0"
    if abs(v) >= 10 ** sig:
        return _group(int(round(v)))
    return f"{v:.{sig}g}"


def dur(seconds: Any) -> str:
    if not _ok(seconds):
        return MISSING
    s = int(round(seconds))
    if s < 90:
        return f"{s} s"
    m = s // 60
    if m < 90:
        return f"{m} min"
    return f"{m // 60} h {m % 60:02d} min"


DATETIME_FORMAT = "%Y-%m-%d %H:%M"     # lib.js datetime() writes the same, local time


def datetime(ts: Any) -> str:
    """Epoch seconds -> local '2026-11-28 23:34'; MISSING for no time."""
    if not _ok(ts):
        return MISSING
    return time.strftime(DATETIME_FORMAT, time.localtime(float(ts)))


def ci(lo: Any, hi: Any, f: Callable[[Any], str] = num) -> str:
    if not (_ok(lo) and _ok(hi)):
        return ""
    return f"[{f(lo)}, {f(hi)}]"


def iqr(q25: Any, q75: Any, f: Callable[[Any], str] = num) -> str:
    """A spread across values (checkpoints), 'IQR 487-554': never in CI
    brackets, which mean a measurement interval."""
    if not (_ok(q25) and _ok(q75)):
        return ""
    return f"IQR {f(q25)}–{f(q75)}"


FORMATS: dict[str, Callable[..., str]] = {"elo": elo, "prob": prob, "ms": ms, "mb": mb,
                                          "count": count, "step": step, "num": num,
                                          "dur": dur}


def span(lo: Any, hi: Any, sig: int = 3) -> str:
    """'lo .. hi' with ONE number of decimals for both ends, enough to show
    `sig` significant digits of the larger magnitude ('0.625 .. 1.250',
    '45.5 .. 63.8', '0.0052 .. 0.0104'); MISSING when either is missing."""
    if not (_ok(lo) and _ok(hi)):
        return MISSING
    big = max(abs(lo), abs(hi))
    if big >= 10 ** sig:
        return f"{_group(int(round(lo)))} .. {_group(int(round(hi)))}"
    ref = big if big > 0 else 1.0
    dp = max(0, sig - 1 - int(math.floor(math.log10(ref))))
    return f"{lo:.{dp}f} .. {hi:.{dp}f}"


def sig2(v: Any) -> str:
    """Two significant digits; exactly 0 reads MISSING (nothing to show)."""
    if not _ok(v) or v == 0:
        return MISSING
    return num(v, 2)


def by_kind(kind: str) -> Callable[..., str]:
    """The formatter for a value kind (scale / label kind names)."""
    return FORMATS.get(kind, num)


def hover(rows: Sequence[str], *, title: str = "%{fullData.name}") -> str:
    """hovertemplate: a bold title line, then 'label: %{customdata[i]}' per
    row; '<extra></extra>' hides Plotly's trace box. Rows whose value is ''
    still print the label: keep rows to what every point has."""
    parts = [f"<b>{title}</b>"] + [f"{lab}: %{{customdata[{i}]}}" for i, lab in enumerate(rows)]
    return "<br>".join(parts) + "<extra></extra>"


__all__ = ["elo", "prob", "ms", "mb", "count", "step", "num", "dur", "ci", "span", "sig2", "hover", "by_kind",
           "datetime", "DATETIME_FORMAT", "FORMATS", "THIN", "MISSING"]
