"""Background study fits.

A study fit (read_pool + one ratings.fit per player count + the study
panels, dash.studies.analyse) can take a minute on a large tournament pool,
so it never runs inside an HTTP request. start() writes a job file and
spawns

    python -m bgrl.dash.fitworker <computed/studies/<key>/job.json>

as a detached process at BELOW_NORMAL priority (nice 10 elsewhere), with
CUDA hidden (CUDA_VISIBLE_DEVICES=-1, never "") and the OMP / MKL thread
pools capped: the worker is torch-free, and self-play keeps the CPU.

Per fit key (dash.studies.fit_key), under <store>/computed/studies/<key>/:
  job.json      what to fit (target, pool spec, options, n_sim, max_fits,
                the run's cycle for a run-local target)
  status.json   {"state": "queued" | "running" | "failed", pid, ctime,
                queued / started[, error]}
  fit.json      the answer (written last, atomically): its presence = done
  worker.log    the worker's stdout / stderr
and targets/<hash of the target id>.json = {target, key, finished, cycle}:
the LAST completed fit of a target, shown while a newer one runs
("fitting...") or after its ledgers changed ("stale").

FIT CAP. At most `max_fits` (default 1) workers run per
store: start() QUEUES a fit when that many are alive (status "queued", in
start order; a newer key of the same target replaces its queued one). The
next queued fit starts when a worker exits: the worker itself pumps the
queue as its last act, and pump() also runs on start() and whenever a
queued key's state is read (the page polls it), which covers a worker that
died. pump() is serialised across processes by an O_EXCL lock file.

job_state(store, key) -> done | queued (ahead) | running | failed | none.
state(store, target, key) -> fresh | fitting (queued: ahead) | stale |
failed | none. A "running" status whose process is gone reads as failed.
Torch-free.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

from bgrl.core.io import atomic_write_json, ensure_dir, read_json

log = logging.getLogger(__name__)

STUDIES_DIR = "studies"
THREADS = 4                       # background work leaves the CPU to self-play
MAX_FITS = 1                      # live fit workers per store
PUMP_LOCK = ".queue.lock"
PUMP_LOCK_STALE_S = 30.0


# ---- paths ------------------------------------------------------------------------------
def fits_root(store: Any) -> Path:
    return Path(store.computed) / STUDIES_DIR


def fit_dir(store: Any, key: str) -> Path:
    if not key or not all(c in "0123456789abcdef" for c in key):
        raise ValueError(f"bad fit key {key!r}")
    return fits_root(store) / key


def _target_file(store: Any, target_id: str) -> Path:
    h = hashlib.sha256(target_id.encode("utf-8")).hexdigest()[:16]
    return fits_root(store) / "targets" / f"{h}.json"


def _read(p: Path) -> Any:
    try:
        return read_json(p)
    except (OSError, ValueError):
        return None


# ---- process liveness ---------------------------------------------------------------------
def process_ctime(pid: Any) -> float | None:
    """The creation time (epoch seconds) of a live process, or None when it
    cannot be read. psutil when installed, else GetProcessTimes (Windows) or
    /proc (Linux). Together with the pid it names ONE process: Windows
    reuses pids quickly, so a lock file's pid alone may point at a
    stranger."""
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return None
    try:
        import psutil                                    # optional
    except ImportError:
        psutil = None
    if psutil is not None:
        try:
            return float(psutil.Process(pid).create_time())
        except Exception:                                # noqa: BLE001 - gone / denied
            return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return None
        try:
            ft = [wintypes.FILETIME() for _ in range(4)]
            if not k32.GetProcessTimes(h, *(ctypes.byref(f) for f in ft)):
                return None
            t = (ft[0].dwHighDateTime << 32) | ft[0].dwLowDateTime     # 100 ns since 1601
            return t / 1e7 - 11644473600.0
        finally:
            k32.CloseHandle(h)
    try:                                                  # Linux: ticks since boot
        with open(f"/proc/{pid}/stat", encoding="ascii") as f:
            ticks = int(f.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/stat", encoding="ascii") as f:
            btime = next(int(ln.split()[1]) for ln in f if ln.startswith("btime"))
        return btime + ticks / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, StopIteration, IndexError):
        return None


def proc_id(pid: int | None = None) -> dict[str, Any]:
    """{pid, ctime} of a process (default: this one), for lock / status files."""
    pid = os.getpid() if pid is None else int(pid)
    return {"pid": pid, "ctime": process_ctime(pid)}


CTIME_TOL_S = 1.0


def pid_alive(pid: Any, ctime: Any = None) -> bool:
    """Is the process alive -- and, when ctime is given and readable, the
    SAME process that wrote it (a reused pid with another creation time is
    a dead holder)?"""
    if not _alive(pid):
        return False
    if isinstance(ctime, (int, float)) and not isinstance(ctime, bool):
        now = process_ctime(pid)
        if now is not None and abs(now - float(ctime)) > CTIME_TOL_S:
            return False
    return True


def _alive(pid: Any) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
            return bool(ok) and code.value == 259      # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# ---- reading results ----------------------------------------------------------------------
def load_fit(store: Any, key: str) -> dict | None:
    return _read(fit_dir(store, key) / "fit.json")


def last_info(store: Any, target_id: str) -> dict | None:
    """The target pointer {target, key, finished, cycle?} of its last
    completed fit (cheap: never opens fit.json)."""
    t = _read(_target_file(store, target_id))
    return dict(t) if isinstance(t, Mapping) and t.get("key") else None


def last_fit(store: Any, target_id: str) -> tuple[str | None, dict | None]:
    """(key, fit) of the target's last completed fit, or (None, None)."""
    t = last_info(store, target_id)
    if t is None:
        return None, None
    try:
        return t["key"], load_fit(store, t["key"])
    except ValueError:
        return None, None


def job_state(store: Any, key: str, *, pump_queue: bool = True) -> dict:
    """{'state': 'done' | 'queued' | 'running' | 'failed' | 'none', ...} of
    one key. A queued key pumps the queue first (pump_queue), so a slot
    freed by a dead worker is used; 'ahead' = live workers + fits queued
    before it."""
    d = fit_dir(store, key)
    if (d / "fit.json").is_file():
        return {"state": "done"}
    st = _read(d / "status.json")
    if not isinstance(st, Mapping):
        return {"state": "none"}
    if st.get("state") == "queued":
        if pump_queue and key in pump(store):
            return job_state(store, key, pump_queue=False)
        ahead = queue_position(store, key)
        if ahead is None and pump_queue:                      # changed meanwhile
            return job_state(store, key, pump_queue=False)
        return {"state": "queued", "ahead": ahead or 0, "queued": st.get("queued")}
    if st.get("state") == "running":
        if pid_alive(st.get("pid"), st.get("ctime")):
            return {"state": "running", "started": st.get("started"), "pid": st.get("pid")}
        if (d / "fit.json").is_file():                  # finished between the two reads
            return {"state": "done"}
        return {"state": "failed", "error": "the fit process ended without a result "
                f"(see {d / 'worker.log'})"}
    return {"state": "failed", "error": st.get("error") or "the fit failed"}


def refit_text(cycle: Any, every: int) -> str:
    return f"fit from c{cycle}; refits every {every} cycles"


def state(store: Any, target_id: str, key: str, *, cycle: int | None = None,
          every: int | None = None, max_age_s: float | None = None) -> dict:
    """What the page shows for a target whose current fit key is `key`:
      fresh      the fit of `key` exists
      fitting    a fit of `key` runs, or is queued (queued: true, ahead,
                 text "queued (1 ahead)"); shown: the fit shown meanwhile
      failed     the fit of `key` failed (error)
      debounced  (cycle + every given: a run-local target) the shown fit is
                 from fewer than `every` cycles ago and finished less than
                 `max_age_s` ago (None: any age), so no new fit starts by
                 itself (text "fit from c<k>; refits every <every> cycles");
                 a POST (the Refit button) still starts one
      stale      an older fit exists, nothing runs for `key`
      none       nothing yet"""
    js = job_state(store, key)
    info = last_info(store, target_id)
    last_key = info["key"] if info else None
    if js["state"] == "done":
        return {"state": "fresh", "key": key, "shown": key}
    base = {"key": key, "shown": last_key}
    if js["state"] == "running":
        return {**base, "state": "fitting", "started": js.get("started")}
    if js["state"] == "queued":
        return {**base, "state": "fitting", "queued": True, "ahead": js["ahead"],
                "text": f"queued ({js['ahead']} ahead)"}
    if js["state"] == "failed":
        return {**base, "state": "failed", "error": js.get("error")}
    if last_key and every and isinstance(cycle, int):
        fc = info.get("cycle")
        done = info.get("finished")
        recent = max_age_s is None or (isinstance(done, (int, float))
                                       and time.time() - done < max_age_s)
        if recent and isinstance(fc, int) and not isinstance(fc, bool) \
                and 0 <= cycle - fc < every:
            return {**base, "state": "debounced", "fit_cycle": fc,
                    "next_cycle": fc + every, "text": refit_text(fc, every)}
    return {**base, "state": "stale" if last_key else "none"}


# ---- the queue ----------------------------------------------------------
def _entries(store: Any) -> list[tuple[str, dict]]:
    """(key, status) of every fit dir holding a status.json and no fit.json."""
    root = fits_root(store)
    out = []
    try:
        dirs = [d for d in root.iterdir() if d.is_dir() and d.name != "targets"]
    except OSError:
        return out
    for d in dirs:
        st = _read(d / "status.json")
        if isinstance(st, Mapping) and not (d / "fit.json").is_file():
            out.append((d.name, dict(st)))
    return out


def _live(entries: list[tuple[str, dict]]) -> list[str]:
    return [k for k, st in entries if st.get("state") == "running"
            and pid_alive(st.get("pid"), st.get("ctime"))]


def _queued(entries: list[tuple[str, dict]]) -> list[str]:
    q = [(float(st.get("queued") or 0.0), k) for k, st in entries if st.get("state") == "queued"]
    return [k for _t, k in sorted(q)]


def queue(store: Any) -> list[str]:
    """The queued keys, in start order."""
    return _queued(_entries(store))


def live_workers(store: Any) -> list[str]:
    return _live(_entries(store))


def queue_position(store: Any, key: str) -> int | None:
    """Workers alive + fits queued before `key`; None when not queued."""
    ent = _entries(store)
    q = _queued(ent)
    if key not in q:
        return None
    return len(_live(ent)) + q.index(key)


class _PumpLock:
    """O_EXCL lock file under computed/studies/ (one pump at a time, across
    the server and the workers). A holder that died, or one older than
    PUMP_LOCK_STALE_S, is broken."""

    def __init__(self, store: Any, wait_s: float = 2.0):
        self.path = fits_root(store) / PUMP_LOCK
        self.wait_s = wait_s
        self.held = False

    def __enter__(self) -> bool:
        ensure_dir(self.path.parent)
        deadline = time.monotonic() + self.wait_s
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                cur = _read(self.path)
                try:
                    age = time.time() - self.path.stat().st_mtime
                except OSError:
                    continue                            # released meanwhile
                dead = isinstance(cur, Mapping) and not pid_alive(cur.get("pid"),
                                                                  cur.get("ctime"))
                if dead or age > PUMP_LOCK_STALE_S:
                    try:
                        self.path.unlink()
                    except OSError:
                        pass
                    continue
                if time.monotonic() > deadline:
                    return False
                time.sleep(0.05)
                continue
            except OSError:
                return False
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({**proc_id(), "t": time.time()}, f)
            self.held = True
            return True

    def __exit__(self, *exc: Any) -> None:
        if self.held:
            try:
                self.path.unlink()
            except OSError:
                pass
            self.held = False


def _max_fits_of(store: Any, keys: list[str]) -> int:
    for k in keys[:1]:
        job = _read(fit_dir(store, k) / "job.json")
        if isinstance(job, Mapping) and isinstance(job.get("max_fits"), int) \
                and job["max_fits"] > 0:
            return job["max_fits"]
    return MAX_FITS


def pump(store: Any, max_fits: int | None = None) -> list[str]:
    """Start queued fits while fewer than max_fits workers are alive
    (default: the cap recorded in the first queued job, else MAX_FITS).
    Returns the keys started. Safe to call from any process at any time."""
    with _PumpLock(store) as ok:
        if not ok:
            return []                  # another pump runs and does the same
        ent = _entries(store)
        q = _queued(ent)
        if not q:
            return []
        cap = max(1, int(max_fits or _max_fits_of(store, q)))
        live = len(_live(ent))
        started = []
        for k in q:
            if live >= cap:
                break
            _launch(store, k)
            live += 1
            started.append(k)
        return started


def _launch(store: Any, key: str) -> dict:
    d = fit_dir(store, key)
    atomic_write_json(d / "status.json", {"state": "running", "pid": None,
                                          "started": time.time()})
    try:
        pid = _spawn(d / "job.json", d / "worker.log")
    except OSError as exc:
        atomic_write_json(d / "status.json", {"state": "failed",
                                              "error": f"could not start the fit: {exc}"})
        return job_state(store, key, pump_queue=False)
    st = _read(d / "status.json") or {}
    if st.get("state") == "running" and st.get("pid") in (None, pid):
        atomic_write_json(d / "status.json", {**st, **proc_id(pid)})
    return {"state": "running", "pid": pid}


def _supersede(store: Any, target_id: str, n_sim: int, key: str) -> list[str]:
    """Drop the queued fits of the same target (and audit flag) other than
    `key`: a newer key replaces them before they ever run."""
    gone = []
    for k, st in _entries(store):
        if k == key or st.get("state") != "queued":
            continue
        job = _read(fit_dir(store, k) / "job.json")
        if isinstance(job, Mapping) and (job.get("target") or {}).get("id") == target_id \
                and bool(job.get("n_sim")) == bool(n_sim):
            shutil.rmtree(fit_dir(store, k), ignore_errors=True)
            gone.append(k)
    return gone


# ---- starting a fit -----------------------------------------------------------------------
def _spawn(job_path: Path, log_path: Path) -> int:
    return spawn_detached([sys.executable, "-m", "bgrl.dash.fitworker", str(job_path)],
                          log_path)


def spawn_detached(cmd: list[str], log_path: Path, *, threads: int = THREADS,
                   hide_gpu: bool = True, env_extra: Mapping[str, str] | None = None) -> int:
    """Start cmd as a detached background process: BELOW_NORMAL priority
    (nice 10 elsewhere), stdout / stderr appended to log_path, CUDA hidden
    (CUDA_VISIBLE_DEVICES=-1, never "") unless hide_gpu=False, OMP / MKL /
    OpenBLAS threads capped; env_extra added to the environment. Returns the
    pid."""
    env = {**os.environ, **dict(env_extra or {})}
    if hide_gpu:
        env["CUDA_VISIBLE_DEVICES"] = "-1"             # "" would unset it on Windows
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(threads)
    out = open(log_path, "ab")
    try:
        if os.name == "nt":
            flags = (subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
                     | subprocess.CREATE_NEW_PROCESS_GROUP)
            p = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.STDOUT, creationflags=flags, close_fds=True)
        else:
            p = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.STDOUT, start_new_session=True,
                                 preexec_fn=lambda: os.nice(10), close_fds=True)
    finally:
        out.close()
    return p.pid


def start(store: Any, target: Any, key: str, *, n_sim: int = 0, spawn: bool = True,
          max_fits: int | None = None, cycle: int | None = None) -> dict:
    """Queue the fit of `key` unless it is done, queued or running, then
    pump the queue (it starts at once when fewer than max_fits workers
    live); returns job_state(). cycle: the run's newest cycle for a
    run-local target (kept with the fit, for the live debounce).
    spawn=False writes the job only, outside the queue (tests run
    run_job())."""
    js = job_state(store, key)
    if js["state"] in ("done", "running", "queued"):
        return js
    cap = max(1, int(max_fits or MAX_FITS))
    d = ensure_dir(fit_dir(store, key))
    job = {"key": key, "target": target.to_json(), "n_sim": int(n_sim),
           "store_root": str(store.root), "created": time.time(), "max_fits": cap}
    if isinstance(cycle, int) and not isinstance(cycle, bool):
        job["cycle"] = cycle
    atomic_write_json(d / "job.json", job)
    if not spawn:
        atomic_write_json(d / "status.json", {"state": "running", "pid": None,
                                              "started": time.time()})
        return {"state": "running"}
    _supersede(store, target.id, n_sim, key)
    # strictly after every queued fit (start order even within one clock tick)
    last = max((float(st.get("queued") or 0.0) for _k, st in _entries(store)
                if st.get("state") == "queued"), default=0.0)
    atomic_write_json(d / "status.json", {"state": "queued", "pid": None,
                                          "queued": max(time.time(), last + 1e-6)})
    pump(store, cap)
    return job_state(store, key, pump_queue=False)


# ---- the worker ---------------------------------------------------------------------------
def plain(x: Any) -> Any:
    """JSON-ready: numpy scalars -> python, tuples -> lists, NaN / inf -> None."""
    import math

    import numpy as np
    if isinstance(x, Mapping):
        return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    if isinstance(x, np.ndarray):
        return plain(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def run_job(job_path: str | os.PathLike) -> int:
    """Do one fit (in this process). 0 on success, 1 on failure (recorded
    in status.json)."""
    from bgrl.dash import studies
    from bgrl.eval.ledger import PoolSpec, read_pool
    job_path = Path(job_path)
    d = job_path.parent
    try:
        job = read_json(job_path)
        atomic_write_json(d / "status.json", {"state": "running", **proc_id(),
                                              "started": time.time()})
        t = job["target"]
        spec = PoolSpec(**{k: tuple(v) if isinstance(v, list) else v
                           for k, v in t["spec"].items()})
        t0 = time.time()
        rows, prov = read_pool(spec)
        t1 = time.time()
        res = studies.analyse(rows, prov, options=t.get("options"), n_sim=int(job["n_sim"]))
        res.update(target=t["id"], label=t["label"], key=job["key"], finished=time.time(),
                   seconds={"read": round(t1 - t0, 2), "fit": round(time.time() - t1, 2)})
        if isinstance(job.get("cycle"), int):
            res["cycle"] = job["cycle"]
        res = plain(res)
        atomic_write_json(d / "fit.json", res, indent=None)
        if int(job["n_sim"]) == 0:          # the audit never replaces the main fit
            tf = Path(job["store_root"]) / "computed" / STUDIES_DIR / "targets" / \
                f"{hashlib.sha256(t['id'].encode('utf-8')).hexdigest()[:16]}.json"
            ensure_dir(tf.parent)
            ptr = {"target": t["id"], "key": job["key"], "finished": res["finished"]}
            if "cycle" in res:
                ptr["cycle"] = res["cycle"]
            atomic_write_json(tf, ptr)
        try:
            (d / "status.json").unlink()
        except OSError:
            pass
        print(f"fit {job['key']} {t['id']}: {prov.get('unique')} games, "
              f"read {res['seconds']['read']} s, fit {res['seconds']['fit']} s", flush=True)
        return 0
    except Exception as exc:                            # recorded for the page
        traceback.print_exc()
        try:
            atomic_write_json(d / "status.json", {"state": "failed",
                                                  "error": f"{type(exc).__name__}: {exc}"})
        except OSError:
            pass
        return 1
    finally:
        _pump_after(d)


def _pump_after(d: Path) -> None:
    """A worker's last act: start the next queued fit (its own status is
    gone or failed by now, so it no longer counts as alive)."""
    try:
        shim = type("_S", (), {"computed": d.parent.parent})()
        started = pump(shim)
        if started:
            print(f"started the next queued fit(s): {', '.join(started)}", flush=True)
    except Exception:                                    # noqa: BLE001 - never fail the exit
        traceback.print_exc()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        sys.stderr.write("usage: python -m bgrl.dash.fitworker <job.json>\n")
        return 2
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    return run_job(args[0])


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())


__all__ = ["start", "state", "job_state", "run_job", "load_fit", "last_fit", "last_info",
           "fit_dir", "spawn_detached", "pump", "queue", "live_workers", "queue_position",
           "refit_text", "MAX_FITS",
           "fits_root", "pid_alive", "process_ctime", "proc_id", "plain", "main"]
