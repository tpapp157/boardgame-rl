"""The x range control: "all", "last 20 cycles" or "last 50 cycles" on every
page whose charts share a step / cycle x axis. The page keeps the choice in the hash (xr=20)
and passes it to /api/figure/...?xr=20; panels.build clips the figure here.

The window is set by the run that reaches furthest on x (the lead run): on
x = cycle it is that run's last N logged cycles, on x = step the steps from
the start of its N-th last cycle on. Every run's points before the window
are dropped (so the y axis fits what is shown) and every x axis of the figure
gets the window as its range (event spans, fork lines and reference lines
outside it are clipped). Fewer than N cycles: the figure is unchanged.
Torch-free.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from bgrl.play.httpcore import HttpError

CHOICES: tuple[int, ...] = (20, 50)
OPTIONS: tuple[tuple[str, str], ...] = (("", "all"), ("20", "last 20 cycles"),
                                        ("50", "last 50 cycles"))
LINE_TYPES = ("scatter", "scattergl")
_PAD = 0.02                       # of the window's width, each side


def parse(v: Any) -> int | None:
    """?xr= -> the number of cycles, or None for all ('', 'all')."""
    if v in (None, "", "all"):
        return None
    s = str(v)
    if not s.isdigit() or int(s) <= 0:
        raise HttpError("bad_request", f"xr must be all or a positive cycle count, got {v!r}",
                        {"field": "xr"})
    return int(s)


def _cycles(view: Any) -> list[tuple[int, float | None]]:
    cyc = (getattr(view, "tables", None) or {}).get("cycles") or {}
    cs = cyc.get("cycle") or []
    steps = cyc.get("step") or [None] * len(cs)
    out = [(c, s) for c, s in zip(cs, steps) if isinstance(c, int)]
    return sorted(out)


def window(views: Mapping[str, Any], runs: Iterable[str], n: int, x: str
           ) -> tuple[float, float] | None:
    """(lo, hi) on x of the last n cycles of the lead run (the one whose
    last point is furthest on x); None when it has n cycles or fewer."""
    best: tuple[float, float] | None = None
    for r in runs:
        v = views.get(r)
        pts = _cycles(v) if v is not None else []
        if x == "step":
            pts = [(c, s) for c, s in pts if isinstance(s, (int, float))]
            if not pts:
                continue
            last = float(pts[-1][1])
            lo = float(pts[-n][1]) if len(pts) > n else None
        else:
            if not pts:
                continue
            last = float(pts[-1][0])
            lo = float(pts[-n][0]) if len(pts) > n else None
        if best is None or last > best[1]:
            best = (lo if lo is not None else float("nan"), last)
    if best is None or best[0] != best[0]:          # NaN: the lead run is short
        return None
    return best


def _num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _filter(trace: dict[str, Any], keep: Sequence[bool]) -> None:
    n = len(keep)

    def cut(a: Any) -> Any:
        return [v for v, k in zip(a, keep) if k] if isinstance(a, list) and len(a) == n else a
    for k, v in list(trace.items()):
        if k == "meta":
            continue
        if isinstance(v, list):
            trace[k] = cut(v)
        elif isinstance(v, dict):
            trace[k] = {kk: cut(vv) for kk, vv in v.items()}


def clip(fig: dict[str, Any], lo: float, hi: float) -> dict[str, Any]:
    """Drop the points of every run's line / dot traces before lo and set the
    figure's x axes to [lo, hi] (padded). Traces that are not x-numeric
    scatters (heatmaps, bars, categorical x) are left alone."""
    if not isinstance(fig, dict) or (fig.get("meta") or {}).get("empty"):
        return fig
    axes: set[str] = set()
    clipped = False
    for tr in fig.get("data") or []:
        if tr.get("type", "scatter") not in LINE_TYPES:
            continue
        xs = tr.get("x")
        if not isinstance(xs, list) or not xs or not all(v is None or _num(v) for v in xs):
            continue
        axes.add(tr.get("xaxis") or "x")
        if not (tr.get("meta") or {}).get("run"):
            continue
        keep = [v is None or v >= lo for v in xs]
        if not all(keep):
            _filter(tr, keep)
            clipped = True
    if not axes:
        return fig
    pad = (hi - lo) * _PAD or 0.5
    lay = fig.setdefault("layout", {})
    for a in axes:
        key = "xaxis" + a[1:]
        ax = lay.setdefault(key, {})
        ax["range"] = [lo - pad, hi + pad]
        ax["autorange"] = False
    meta = fig.setdefault("meta", {})
    meta["x_window"] = {"lo": lo, "hi": hi, "clipped": clipped}
    return fig


def apply(fig: dict[str, Any], views: Mapping[str, Any], runs: Sequence[str],
          params: Mapping[str, Any]) -> dict[str, Any]:
    """panels.build's hook: clip fig when ?xr= asks for the last N cycles
    on an x = step | cycle chart."""
    n = parse(params.get("xr"))
    x = params.get("x") or "step"
    if n is None or x not in ("step", "cycle"):
        return fig
    w = window(views, runs, n, x)
    return clip(fig, *w) if w else fig


__all__ = ["CHOICES", "OPTIONS", "parse", "window", "clip", "apply"]
