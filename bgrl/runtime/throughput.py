"""Self-play throughput harness and gate.

    python -m bgrl.runtime.throughput sweep --run myrun --seconds 120 \\
        --vary selfplay.actors=4,6,8,10 --vary selfplay.k=32,64 [--repeats 2]
        [--set selfplay.server.max_batch=1024 ...] [--out PATH]
    python -m bgrl.runtime.throughput compare RESULT.json BASELINE.json
    (also: bgrl-bench throughput ...)

Every VARIANT is one REAL self-play round (runtime.selfplay.run_round: the
production Supervisor, actors, InferenceServer, spec mixture and seating)
run in its OWN subprocess on a scratch copy of the source run -- config.json
(+ the variant's overrides), state.json, segments.json and the latest
checkpoint -- under <runs_root>/_bench/throughput/<stamp>/<variant>/. The
source run is never written. A fresh process per variant releases every GPU
allocation between variants (the server also clears its cache every pass),
and the server keeps its memory_fraction cap. The round stops on selfplay.wall_minutes = seconds/60
(quota rows set out of reach).

Per variant and repeat (from the round summary and the GPU counters):
  decisions_per_s     NN decisions served / steady_s (server 'items')
  games_per_min       finished games / steady minutes
  steady_s            wall after the children were ready (startup excluded)
  server_fill         mean batch / max_batch;  mean_batch
  server_busy_share   (forward + collate) / steady_s
  actor_wait_share    actor round-trip time / (P * steady_s)
  ipc_bytes_per_s     None: not measured
  gpu_dedicated_max_mb, gpu_shared_max_mb   (Windows counters, run tree)
Results: one JSON (default <runs_root>/_bench/throughput/<stamp>.json) and a
table sorted by mean decisions/s.

compare(result, baseline): PASS if the mean decisions/s of the result's
best (or named) variant >= the baseline's mean (the gate's "matching or
beating"), with the ratio and a 95% normal CI over repeats.

GPU: with a variant whose server device is cuda a warning is printed first:
do not run it while a training job uses the GPU. The harness never runs two
variants at once.

Torch-free (torch lives in the spawned server).
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from bgrl.core.config import apply_overrides, to_dict
from bgrl.core.errors import BgrlError, ConfigError, InfraError
from bgrl.core.io import atomic_write_json, read_json
from bgrl.core.resolve import runs_root as _runs_root
from bgrl.runtime.config import RunConfig, load_run_config
from bgrl.runtime.gpumon import GpuMonitor
from bgrl.runtime.rundir import RunDir, RunState

log = logging.getLogger("bgrl.throughput")

BENCH_DIR = Path("_bench") / "throughput"
GPU_RULE = ("GPU throughput run: do not run it while a training job uses the GPU. "
            "Shared GPU memory is sampled; baseline ~150-200 MB, growth means it spills "
            "into system RAM.")
UNREACHABLE_ROWS = 10 ** 12


# ----------------------------------------------------------------------------
# variants
# ----------------------------------------------------------------------------
def parse_vary(items: Sequence[str]) -> list[tuple[str, list[str]]]:
    """['selfplay.actors=4,6'] -> [('selfplay.actors', ['4', '6'])]. A value
    list is split on commas outside brackets / braces (JSON values allowed)."""
    out = []
    for item in items:
        if "=" not in item:
            raise ConfigError(f"--vary {item!r}: expected key=v1,v2,...")
        key, raw = item.split("=", 1)
        vals, depth, cur = [], 0, ""
        for ch in raw:
            if ch in "[{":
                depth += 1
            elif ch in "]}":
                depth -= 1
            if ch == "," and depth == 0:
                vals.append(cur)
                cur = ""
            else:
                cur += ch
        vals.append(cur)
        vals = [v.strip() for v in vals if v.strip()]
        if not vals:
            raise ConfigError(f"--vary {item!r}: no values")
        out.append((key.strip(), vals))
    return out


def variants(vary: Sequence[tuple[str, list[str]]]) -> list[dict[str, str]]:
    """Cartesian product -> [{key: raw value}]; [{}] when nothing varies."""
    if not vary:
        return [{}]
    keys = [k for k, _ in vary]
    return [dict(zip(keys, combo)) for combo in itertools.product(*(v for _, v in vary))]


def variant_name(v: Mapping[str, str]) -> str:
    if not v:
        return "base"
    parts = [f"{k.split('.')[-1]}={val}" for k, val in v.items()]
    name = "_".join(parts)
    return "".join(c if c.isalnum() or c in "=_-." else "-" for c in name)[:120]


def bench_overrides(seconds: float) -> list[str]:
    """Stop on wall time only; nothing else about the round changes."""
    return [f"selfplay.wall_minutes={seconds / 60.0!r}",
            f"selfplay.target_rows={UNREACHABLE_ROWS}", "selfplay.max_games=null",
            "selfplay.progress_s=30.0"]


# ----------------------------------------------------------------------------
# scratch run
# ----------------------------------------------------------------------------
def prepare_scratch(src: RunDir, dest_root: Path, name: str, overrides: Sequence[str]
                    ) -> tuple[RunDir, RunConfig]:
    """Copy the source run's config (+ overrides, validated), state, segments
    and latest checkpoint into dest_root/name. Nothing is written to src."""
    if not src.state_json.exists():
        raise ConfigError(f"run {src.run_id!r} has no state.json", context={"path": str(src.path)})
    cfg = apply_overrides(load_run_config(src.config_json), list(overrides))
    rd = RunDir(name, dest_root)
    if rd.path.exists():
        raise ConfigError(f"scratch run {rd.path} already exists")
    rd.create()
    atomic_write_json(rd.config_json, to_dict(cfg))
    st = src.read_state()
    rd.write_state(RunState.from_dict({**st.to_dict(), "run_id": rd.run_id}))
    for f in (src.segments_json,):
        if f.exists():
            shutil.copy2(f, rd.path / f.name)
    step = src.latest_step()
    if step is not None:
        shutil.copytree(src.checkpoint_dir(step), rd.checkpoint_dir(step))
        shutil.copy2(src.latest_json, rd.latest_json)
    return rd, cfg


def _child(run_dir: str) -> int:
    """Subprocess body: one round on the scratch run (round = state.round)."""
    from bgrl.core import metrics
    from bgrl.runtime import selfplay
    metrics.setup_logging("throughput")
    p = Path(run_dir).resolve()
    rd = RunDir(p.name, p.parent)
    res = selfplay.run_round(rd, rd.next_round())
    return res.exit_code


def run_variant(src: RunDir, dest_root: Path, name: str, overrides: Sequence[str],
                seconds: float, *, gpumon: GpuMonitor | None = None,
                timeout_s: float | None = None) -> dict[str, Any]:
    """One measured round in a fresh subprocess -> metrics dict."""
    rd, cfg = prepare_scratch(src, dest_root, name, [*overrides, *bench_overrides(seconds)])
    env = dict(os.environ)
    if cfg.selfplay.server.device.split(":")[0] == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"   # not "": on Windows that unsets the variable
    mon = (gpumon or GpuMonitor(5.0, enabled=False)).start()
    mon.take()
    t0 = time.monotonic()
    log_path = rd.logs_dir / "throughput.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        proc = subprocess.run([sys.executable, "-u", "-m", "bgrl.runtime.throughput", "_child",
                               "--run-dir", str(rd.path)], env=env, stdout=lf,
                              stderr=subprocess.STDOUT,
                              timeout=timeout_s or (seconds + 600.0))
    wall = time.monotonic() - t0
    gpu = mon.take() or {}
    mon.stop()
    out: dict[str, Any] = {"variant": name, "exit_code": proc.returncode, "wall_s": wall,
                           "run_dir": str(rd.path), "log": str(log_path)}
    sums = sorted(rd.experience_dir.glob("shard_*.summary.json"))
    if proc.returncode != 0 or not sums:
        out["error"] = f"round exited {proc.returncode}; see {log_path}"
        return out
    out.update(metrics_from_summary(read_json(sums[-1]), cfg))
    out["gpu_dedicated_max_mb"] = gpu.get("dedicated_max_mb")
    out["gpu_shared_max_mb"] = gpu.get("shared_max_mb")
    return out


def metrics_from_summary(s: Mapping[str, Any], cfg: RunConfig) -> dict[str, Any]:
    perf = s.get("perf") or {}
    srv = perf.get("server") or {}
    timers = srv.get("timers") or {}
    steady = s.get("steady_s") or 60.0 * float(s.get("minutes") or 0.0)
    items = int(srv.get("items") or 0)
    forwards = int(srv.get("forwards") or 0)
    busy_ns = sum(int(t.get("total_ns", 0)) for k, t in timers.items()
                  if k == "collate" or k.startswith("forward"))
    rt = (perf.get("actor_timers") or {}).get("round_trip") or {}
    P = int(s.get("actors") or cfg.selfplay.actors or 1)
    wait_s = float(rt.get("calls", 0)) * float(rt.get("mean_ms", 0.0)) / 1000.0
    mean_batch = items / forwards if forwards else None
    return {
        "actors": P, "k": s.get("k"), "max_batch": cfg.selfplay.server.max_batch,
        "flush_ms": cfg.selfplay.server.flush_ms, "device": cfg.selfplay.server.device,
        "games": s.get("games"), "steady_s": steady,
        "decisions_per_s": items / steady if steady else None,
        "games_per_min": 60.0 * float(s.get("games") or 0) / steady if steady else None,
        "mean_batch": mean_batch,
        "server_fill": (mean_batch / cfg.selfplay.server.max_batch) if mean_batch else None,
        "server_busy_share": (busy_ns / 1e9) / steady if steady else None,
        "actor_wait_share": wait_s / (P * steady) if steady else None,
        "ipc_bytes_per_s": None,
        "abandoned": s.get("abandoned"),
    }


# ----------------------------------------------------------------------------
# sweep / compare
# ----------------------------------------------------------------------------
def _mean_ci(xs: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    xs = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not xs:
        return None, None, None
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, None, None
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    h = 1.96 * sd / math.sqrt(len(xs))
    return m, m - h, m + h


def aggregate(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Per variant: mean / CI of decisions/s, means of the other metrics;
    sorted by mean decisions/s, best first."""
    by: dict[str, list[Mapping[str, Any]]] = {}
    for r in rows:
        by.setdefault(r["variant"], []).append(r)
    out = []
    for name, rs in by.items():
        ok = [r for r in rs if r.get("exit_code") == 0 and r.get("decisions_per_s")]
        m, lo, hi = _mean_ci([r["decisions_per_s"] for r in ok])
        agg: dict[str, Any] = {"variant": name, "repeats": len(rs), "ok": len(ok),
                               "decisions_per_s": m, "dps_lo": lo, "dps_hi": hi}
        for k in ("games_per_min", "mean_batch", "server_fill", "server_busy_share",
                  "actor_wait_share", "gpu_dedicated_max_mb", "gpu_shared_max_mb"):
            vals = [r.get(k) for r in ok if r.get(k) is not None]
            agg[k] = max(vals) if k.startswith("gpu_") and vals else \
                (sum(vals) / len(vals) if vals else None)
        for k in ("actors", "k", "max_batch", "flush_ms", "device"):
            agg[k] = ok[0].get(k) if ok else None
        out.append(agg)
    return sorted(out, key=lambda a: -(a["decisions_per_s"] or -1.0))


def sweep(src_run: str, *, vary: Sequence[tuple[str, list[str]]] = (),
          sets: Sequence[str] = (), seconds: float = 120.0, repeats: int = 1,
          runs_root: str | os.PathLike | None = None, out: str | os.PathLike | None = None,
          gpumon: bool = True) -> dict[str, Any]:
    """Run every variant x repeat sequentially; write and return the result."""
    root = _runs_root(runs_root)
    src = RunDir(src_run, root)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest = root / BENCH_DIR / stamp
    dest.mkdir(parents=True, exist_ok=True)
    vs = variants(vary)
    base = apply_overrides(load_run_config(src.config_json), list(sets))
    devices = {apply_overrides(base, [f"{k}={json.dumps(_json(v))}" for k, v in x.items()])
               .selfplay.server.device for x in vs}
    if any(d.startswith("cuda") for d in devices):
        log.warning(GPU_RULE)
        print(GPU_RULE, flush=True)
    rows = []
    for rep in range(repeats):
        for v in vs:
            name = f"{variant_name(v)}_r{rep}"
            ov = [*sets, *[f"{k}={json.dumps(_json(val))}" for k, val in v.items()]]
            log.info("variant %s (%s)", name, ov)
            mon = GpuMonitor(5.0, enabled=gpumon)
            try:
                r = run_variant(src, dest, name, ov, seconds, gpumon=mon)
            except (BgrlError, subprocess.TimeoutExpired, OSError) as exc:
                r = {"variant": name, "exit_code": -1, "error": f"{type(exc).__name__}: {exc}"}
            r["variant"] = variant_name(v)
            r["repeat"] = rep
            r["overrides"] = ov
            rows.append(r)
            print(_row_line(r), flush=True)
    result = {"src_run": src_run, "stamp": stamp, "seconds": seconds, "repeats": repeats,
              "sets": list(sets), "vary": [[k, vals] for k, vals in vary],
              "rows": rows, "summary": aggregate(rows)}
    out_path = Path(out) if out else root / BENCH_DIR / f"{stamp}.json"
    atomic_write_json(out_path, result)
    result["path"] = str(out_path)
    return result


def _json(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def compare(result: Mapping[str, Any], baseline: Mapping[str, Any], *,
            variant: str | None = None) -> dict[str, Any]:
    """The gate: PASS iff mean decisions/s of the result's `variant` (default:
    its best) >= the baseline's mean (best variant of the baseline). Ratio
    and a 95% normal CI over the result's repeats."""
    def pick(res: Mapping[str, Any], name: str | None) -> Mapping[str, Any]:
        summ = list(res.get("summary") or aggregate(res.get("rows") or []))
        if not summ:
            raise ConfigError("throughput result has no variants")
        if name is None:
            return summ[0]
        for a in summ:
            if a["variant"] == name:
                return a
        raise ConfigError(f"no variant {name!r} in the result",
                          context={"have": [a["variant"] for a in summ]})
    a = pick(result, variant)
    b = pick(baseline, None)
    if not a.get("decisions_per_s") or not b.get("decisions_per_s"):
        raise ConfigError("compare needs decisions_per_s on both sides")
    ratio = a["decisions_per_s"] / b["decisions_per_s"]
    lo = a["dps_lo"] / b["decisions_per_s"] if a.get("dps_lo") is not None else None
    hi = a["dps_hi"] / b["decisions_per_s"] if a.get("dps_hi") is not None else None
    return {"verdict": "PASS" if a["decisions_per_s"] >= b["decisions_per_s"] else "FAIL",
            "variant": a["variant"], "baseline_variant": b["variant"],
            "decisions_per_s": a["decisions_per_s"], "baseline_decisions_per_s":
            b["decisions_per_s"], "ratio": ratio, "ratio_lo": lo, "ratio_hi": hi}


# ----------------------------------------------------------------------------
# text
# ----------------------------------------------------------------------------
def _f(x: Any, fmt: str) -> str:
    return "-" if x is None else format(x, fmt)


def _row_line(r: Mapping[str, Any]) -> str:
    if r.get("exit_code") != 0:
        return f"{r['variant']} r{r.get('repeat')}: FAILED {r.get('error')}"
    return (f"{r['variant']} r{r.get('repeat')}: {_f(r['decisions_per_s'], '.0f')} dec/s, "
            f"{_f(r['games_per_min'], '.0f')} games/min, batch {_f(r['mean_batch'], '.0f')}, "
            f"server busy {_f(r['server_busy_share'], '.0%')}, actor wait "
            f"{_f(r['actor_wait_share'], '.0%')}, shared GPU max "
            f"{_f(r.get('gpu_shared_max_mb'), '.0f')} MB")


def format_table(summary: Sequence[Mapping[str, Any]]) -> str:
    head = (f"{'variant':<40} {'dec/s':>8} {'95% CI':>17} {'games/m':>8} {'batch':>6} "
            f"{'fill':>5} {'srvBusy':>7} {'actWait':>7} {'dedMB':>6} {'shMB':>5}")
    lines = [head]
    for a in summary:
        ci = (f"[{a['dps_lo']:.0f}, {a['dps_hi']:.0f}]" if a.get("dps_lo") is not None
              else "-")
        lines.append(
            f"{a['variant'][:40]:<40} {_f(a['decisions_per_s'], '.0f'):>8} {ci:>17} "
            f"{_f(a['games_per_min'], '.0f'):>8} {_f(a['mean_batch'], '.0f'):>6} "
            f"{_f(a['server_fill'], '.0%'):>5} {_f(a['server_busy_share'], '.0%'):>7} "
            f"{_f(a['actor_wait_share'], '.0%'):>7} {_f(a['gpu_dedicated_max_mb'], '.0f'):>6} "
            f"{_f(a['gpu_shared_max_mb'], '.0f'):>5}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="bgrl-bench throughput",
                                 description="self-play throughput sweep and gate")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="measure variants of a run's self-play config")
    s.add_argument("--run", required=True, help="source run id (read only)")
    s.add_argument("--runs-root", default=None)
    s.add_argument("--seconds", type=float, default=120.0, help="wall per variant")
    s.add_argument("--repeats", type=int, default=1)
    s.add_argument("--vary", action="append", default=[], metavar="KEY=V1,V2",
                   help="config key and values to sweep (repeatable; cartesian product)")
    s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override applied to every variant")
    s.add_argument("--out", default=None)
    s.add_argument("--no-gpumon", action="store_true")
    c = sub.add_parser("compare", help="gate a result against a baseline")
    c.add_argument("result")
    c.add_argument("baseline")
    c.add_argument("--variant", default=None)
    ch = sub.add_parser("_child")                 # internal: one round in a subprocess
    ch.add_argument("--run-dir", required=True)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    if a.cmd == "_child":
        return _child(a.run_dir)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [throughput] %(message)s")
    try:
        if a.cmd == "sweep":
            res = sweep(a.run, vary=parse_vary(a.vary), sets=a.set, seconds=a.seconds,
                        repeats=a.repeats, runs_root=a.runs_root, out=a.out,
                        gpumon=not a.no_gpumon)
            print(format_table(res["summary"]))
            print(f"result: {res['path']}")
            return 0 if all(r.get("exit_code") == 0 for r in res["rows"]) else 3
        cmp_ = compare(read_json(a.result), read_json(a.baseline), variant=a.variant)
        print(json.dumps(cmp_, indent=1))
        return 0 if cmp_["verdict"] == "PASS" else 1
    except ConfigError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    except (InfraError, BgrlError) as exc:
        print(f"FAILED: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())

__all__ = ["sweep", "run_variant", "prepare_scratch", "metrics_from_summary", "aggregate",
           "compare", "parse_vary", "variants", "variant_name", "format_table", "main",
           "GPU_RULE"]
