"""bgrl-dash: the training dashboard's command line.

  bgrl-dash serve   --game PKG [--runs-root R] [--port N] [--rebuild] [--no-browser]
                                                        live dashboard
  bgrl-dash export  --game PKG [--view V] [--runs a,b] [--out FILE|DIR]
                                                        static snapshot
  bgrl-dash status  --game PKG [RUN] [--json]           text summary
  bgrl-dash compute RUN --game PKG [--jobs a,b] [--steps s,t|--missing] [--stride K]
                    [--force] [--threads N] [--gpu]     checkpoint jobs
  bgrl-dash states  sample|freeze|verify|list RUN --game PKG [--n N|--per K]
                    [--strata a,b] [--seed S] [--set FILE] [--json]
                                                        gallery state sets
  bgrl-dash panels  --check --game PKG [--run R] [--json]
                                                        check GameHooks.dash
  bgrl-dash gc      --game PKG [--dry-run]              prune the computed store
  bgrl-dash replays RUN --game PKG [--round R] [--json] replay links; --round scans one
                                                        shard for truncated games

--game is required everywhere. It takes a package ('mygame', every module),
a module ('mygame.variant') or a game ref as the runtime writes it
('mygame.variant:GAME'); the last two narrow the runs shown, the store
belongs to the package either way (dash.scope).
Exit codes: 0 ok, 1 some checkpoint job failed, 2 usage / config error,
3 the job lock is held. Torch-free (compute imports torch only inside a
job).
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
from typing import Sequence

HELP = {
    "serve": "serve the live dashboard on localhost",
    "export": "write a static HTML snapshot",
    "status": "print a text summary of every run",
    "compute": "run checkpoint jobs (probe, value, gallery) on demand",
    "states": "sample, freeze or verify gallery state sets",
    "panels": "check the game's GameHooks.dash declarations",
    "gc": "prune the computed store",
    "replays": "list replayable games; --round finds a shard's truncated games",
}


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="bgrl-dash", description="bgrl training dashboard")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in HELP:
        sp = sub.add_parser(name, help=HELP[name])
        sp.add_argument("--game", required=True,
                        help="game package (mygame), module (mygame.variant) or game ref "
                             "(mygame.variant:GAME); the last two narrow the runs shown")
        sp.add_argument("--runs-root", help="runs root (default $BGRL_RUNS, else runs/ beside the bgrl checkout)")
        if name == "serve":
            sp.add_argument("--port", type=int, default=0, help="0 = a free port")
            sp.add_argument("--rebuild", action="store_true",
                            help="drop the derived store first (re-read every run)")
            sp.add_argument("--no-browser", action="store_true",
                            help="print the URL only")
            continue
        if name == "status":
            sp.add_argument("run", nargs="?", help="one run only (default: every run)")
            sp.add_argument("--json", action="store_true",
                            help="print the payload as JSON (for scripts and agents)")
            continue
        if name == "export":
            from bgrl.dash.export import DEFAULT_VIEW, VIEWS
            sp.add_argument("--view", default=DEFAULT_VIEW, choices=VIEWS,
                            help=f"the view to snapshot (default {DEFAULT_VIEW})")
            sp.add_argument("--runs", help="comma-separated run ids (default: the most recently active runs, "
                                           "else all; at most 4 for chart views)")
            sp.add_argument("--out", help="output file or directory (default "
                                          "./<pkg>_<date>_<view>.html)")
            continue
        if name == "compute":
            from bgrl.analysis.cpu import add_guard_args
            sp.add_argument("run", help="the run whose checkpoints to compute")
            sp.add_argument("--jobs", help="comma-separated job names (default: every job)")
            which = sp.add_mutually_exclusive_group()
            which.add_argument("--steps", help="comma-separated checkpoint steps")
            which.add_argument("--missing", action="store_true",
                               help="every archived checkpoint without a result; this is "
                                    "the default when --steps is not given")
            sp.add_argument("--stride", type=int, metavar="K",
                            help="only every K-th archived checkpoint, counted from the "
                                 "oldest (e.g. 4: a cheap first look at a long run); "
                                 "not with --steps")
            sp.add_argument("--force", action="store_true",
                            help="recompute results that exist")
            add_guard_args(sp)
            continue
        if name == "panels":
            sp.add_argument("--check", action="store_true",
                            help="check GameHooks.dash against the runs' logged keys")
            sp.add_argument("--run", help="one run only (default: every run of the package)")
            sp.add_argument("--json", action="store_true", help="print the report as JSON")
            continue
        if name == "states":
            sp.add_argument("action", choices=("sample", "freeze", "verify", "list"),
                            help="sample: draw + freeze a stratified set from the run's "
                                 "shards; freeze: freeze the game's declared states; verify: "
                                 "replay sets with the current engine; list: the run's sets")
            sp.add_argument("run", help="the run (its module and encoder schema key the sets)")
            size = sp.add_mutually_exclusive_group()
            size.add_argument("--n", type=int, default=None,
                              help="sample: states in total, split evenly over the strata "
                                   "cells (default 24)")
            size.add_argument("--per", type=int, default=None,
                              help="sample: states per strata cell")
            sp.add_argument("--strata", default="phase,progress,num_players,family",
                            help="sample: comma-separated of phase, progress, num_players, "
                                 "family")
            sp.add_argument("--seed", type=int, default=0, help="sample: draw seed")
            sp.add_argument("--set", dest="set_path",
                            help="verify: one set file (default: every set of the run)")
            sp.add_argument("--json", action="store_true", help="print JSON")
            continue
        if name == "replays":
            sp.add_argument("run", help="the run")
            sp.add_argument("--round", type=int, default=None,
                            help="read this round's shard (CPU; minutes for a large shard) and "
                                 "cache the indices of its truncated games")
            sp.add_argument("--json", action="store_true", help="print JSON")
            continue
        if name == "gc":
            sp.add_argument("--dry-run", action="store_true",
                            help="list what would be removed; remove nothing")
    return p


def _core(a: argparse.Namespace, cmd: str):
    """(DashCore, 0); the tuple shape is kept for the callers. A bad --game
    raises ConfigError (exit 2 in main)."""
    from bgrl.core.resolve import runs_root
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashCore
    return DashCore(runs_root(a.runs_root), resolve_scope(a.game)), 0


def cmd_status(a: argparse.Namespace) -> int:
    import json
    from bgrl.dash.status import render_text, status_payload
    from bgrl.play.httpcore import HttpError
    core, rc = _core(a, "status")
    if core is None:
        return rc
    try:
        p = status_payload(core, a.run)
    except HttpError as exc:
        sys.stderr.write(f"bgrl-dash status: {exc.message}\n")
        return 2
    if a.json:
        sys.stdout.write(json.dumps(p, indent=1, default=str) + "\n")
    else:
        if hasattr(sys.stdout, "reconfigure"):          # a cp1252 pipe: '?' not a crash
            sys.stdout.reconfigure(errors="replace")
        sys.stdout.write(render_text(p))
        # runs whose collect failed are listed, not fatal
        bad = [r for r in p["table"]["rows"] if r.get("error")]
        if bad:
            sys.stdout.write("\ncollect failed:\n" + "".join(
                f"  {r['run']}: {r['error']['message']} ({r['error']['last_good_text']})\n"
                for r in bad))
    sys.stdout.flush()
    return 0


def cmd_export(a: argparse.Namespace) -> int:
    from bgrl.dash import export
    from bgrl.play.httpcore import HttpError
    core, rc = _core(a, "export")
    if core is None:
        return rc
    runs = [r for r in (a.runs or "").split(",") if r] or None
    try:
        snap = export.snapshot(core, a.view, runs)
    except HttpError as exc:
        sys.stderr.write(f"bgrl-dash export: {exc.message}\n")
        return 2
    html = export.render_html(snap)
    path = export.out_path(snap, a.out)
    export.write(html, path)
    print(f"bgrl-dash export: {export.banner_text(snap)}; open {path.resolve().as_uri()}"
          f"{snap.hash}", flush=True)
    return 0


def cmd_compute(a: argparse.Namespace) -> int:
    """Checkpoint jobs for one run (dash.jobs.run_compute). The CPU guard
    comes first: CUDA hidden and asserted unless --gpu, threads capped."""
    from bgrl.analysis.cpu import guard_from_args
    guard = guard_from_args(a)
    from bgrl.core.resolve import runs_root
    from bgrl.dash import jobs
    from bgrl.dash.meta import list_runs
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.store import Store
    # scope + list_runs only: a compute needs the run's meta and the store,
    # not a DashCore (no collector, no settings, no notes)
    scope, root = resolve_scope(a.game), runs_root(a.runs_root)
    metas = {m.run_id: m for m in list_runs(root, scope)}
    if a.run not in metas:
        sys.stderr.write(f"bgrl-dash compute: no run {a.run!r} in package "
                         f"{scope.label} under {root}\n")
        return 2
    stride = getattr(a, "stride", None)
    if stride is not None and (a.steps or stride < 1):
        sys.stderr.write("bgrl-dash compute: --stride takes a positive integer and does not "
                         "combine with --steps\n")
        return 2
    store = Store(root, scope.pkg).ensure()
    steps = None
    if a.steps:
        try:
            steps = [int(s) for s in a.steps.split(",") if s.strip()]
        except ValueError:
            sys.stderr.write(f"bgrl-dash compute: --steps must be integers, got {a.steps!r}\n")
            return 2
    names = [j for j in (a.jobs or "").split(",") if j] or None
    print(f"bgrl-dash compute {a.run}: device {guard.device}, {guard.threads} threads, "
          f"store {store.root}", flush=True)
    try:
        st = jobs.run_compute(store, metas[a.run], jobs=names, steps=steps,
                              force=a.force, guard=guard, stride=stride,
                              out=lambda s: print(s, flush=True))
    except jobs.LockHeld as exc:
        sys.stderr.write(f"bgrl-dash compute: {exc.args[0]}\n")
        return 3
    print(f"bgrl-dash compute {a.run}: {st['done']} computed, {st['skipped']} already there, "
          f"{st['failed']} failed", flush=True)
    return 0 if not st["failed"] else 1


def cmd_gc(a: argparse.Namespace) -> int:
    """Remove computed results whose weights no scoped run's checkpoint
    index holds any more (pruned steps count as held: their results cannot
    be recomputed), and prune computed/studies/ (computed.gc_studies:
    superseded fits; failed / orphan dirs older than 1 day)."""
    from bgrl.dash import computed, jobs
    core, rc = _core(a, "gc")
    if core is None:
        return rc
    keep: set[str] = set()
    for run, m in core.metas().items():
        core.refresh(run)
        keep |= {c.get("weights_hash") for c in core.collector.state(run).ckpts.values()
                 if c.get("weights_hash")}
        keep |= {c["weights_hash"] for c in computed.ckpt_index(m.path).values()}
    lock = None if a.dry_run else jobs.JobLock(core.store, "gc")
    try:
        if lock is not None:
            lock.acquire()
        gone = computed.gc(core.store, keep, dry_run=a.dry_run)
        fits = computed.gc_studies(core.store, dry_run=a.dry_run)
    except jobs.LockHeld as exc:
        sys.stderr.write(f"bgrl-dash gc: {exc.args[0]}\n")
        return 3
    finally:
        if lock is not None:
            lock.release()
    verb = "would remove" if a.dry_run else "removed"
    for g in gone:
        print(f"  {g['hash']}  {len(g['files'])} files  {g['bytes']} bytes")
    print(f"bgrl-dash gc: {verb} {len(gone)} checkpoint result dirs "
          f"({sum(g['bytes'] for g in gone)} bytes); {len(keep)} weights hashes in use",
          flush=True)
    for g in fits:
        print(f"  studies/{g['key']}  {g['kind']}  {g['target'] or '?'}  {g['bytes']} bytes")
    print(f"bgrl-dash gc: {verb} {len(fits)} study fits "
          f"({sum(g['bytes'] for g in fits)} bytes); kept the fit each target shows, its "
          f"newest, and every queued / running fit", flush=True)
    return 0


def cmd_panels(a: argparse.Namespace) -> int:
    """`panels --check`: the game's declarations against its runs."""
    import json
    from bgrl.dash import panels_check
    if not a.check:
        sys.stderr.write("bgrl-dash panels: pass --check (the only action)\n")
        return 2
    core, rc = _core(a, "panels")
    if core is None:
        return rc
    if a.run and a.run not in core.metas():
        sys.stderr.write(f"bgrl-dash panels: no run {a.run!r} in package {core.scope.label}\n")
        return 2
    rep = panels_check.check(core, a.run)
    if not rep["modules"]:
        sys.stderr.write(f"bgrl-dash panels: no runs of {core.scope.label} under "
                         f"{core.runs_root}: nothing to check against\n")
        return 2
    if a.json:
        sys.stdout.write(json.dumps(rep, indent=1, default=str) + "\n")
    else:
        sys.stdout.write(panels_check.render(rep))
    return 0 if rep["problems"] == 0 else 1


def cmd_states(a: argparse.Namespace) -> int:
    """Gallery state sets. Writes only into the dashboard store."""
    import json
    from bgrl.core.game import load_game
    from bgrl.dash import states as S
    core, rc = _core(a, "states")
    if core is None:
        return rc
    metas = core.metas()
    if a.run not in metas:
        sys.stderr.write(f"bgrl-dash states: no run {a.run!r} in package {core.scope.label}\n")
        return 2
    meta, store = metas[a.run], core.store.ensure()
    out: dict = {"run": a.run, "module": meta.module, "schema_hash": meta.schema_hash}
    if a.action == "sample":
        strata = tuple(s for s in a.strata.split(",") if s)
        path, created, s = S.sample(store, meta, n=a.n, per=a.per, strata=strata, seed=a.seed)
        out.update(path=str(path), created=created, hash=s["hash"], n=len(s["entries"]))
        text = (f"{'froze' if created else 'kept the frozen'} stratified set "
                f"{s['label']} ({len(s['entries'])} states, hash {s['hash']}): {path}")
    elif a.action == "freeze":
        path, created = S.freeze_declared(store, meta)
        if path is None:
            text = f"{meta.module} declares no states (GameHooks.dash states)"
        else:
            s = S.read_set(path)
            out.update(path=str(path), created=created, hash=s["hash"], n=len(s["entries"]))
            text = (f"{'froze' if created else 'already frozen:'} the declared set "
                    f"({len(s['entries'])} states, hash {s['hash']}): {path}")
    elif a.action == "list":
        sets = S.list_sets(store, meta)
        out["sets"] = sets
        text = "\n".join(f"  {x.get('set_kind', '?'):10s} {x.get('label', ''):24s} "
                         f"{x.get('n', '-'):>4} states  {x.get('hash', x.get('error', ''))}"
                         for x in sets) or f"  no state sets for {meta.module} yet " \
            f"(bgrl-dash states sample {a.run} --game {a.game})"
    else:                                            # verify
        gm = load_game(meta.game)
        paths = [a.set_path] if a.set_path else [x["path"] for x in S.list_sets(store, meta)
                                                if "error" not in x]
        rows, lines, bad = [], [], 0
        for p in paths:
            s = S.read_set(p)
            res = S.verify(gm, s)
            div = [r for r in res if r["status"] != "ok"]
            warn = [r for r in res if r["warnings"]]
            bad += len(div)
            rows.append({"path": p, "hash": s["hash"], "entries": res})
            lines.append(f"  {s['set_kind']:10s} {s['label']:24s} {len(res) - len(div)}/"
                         f"{len(res)} ok" + (f", {len(div)} diverged" if div else "")
                         + (f", {len(warn)} with warnings" if warn else ""))
            for r in div[:10]:
                lines.append(f"    diverged {r['name']}: {r.get('reason')}")
            for r in warn[:10]:
                lines.append(f"    warning {r['name']}: {'; '.join(r['warnings'])}")
        out["sets"] = rows
        text = "\n".join(lines) or "  no state sets to verify"
        if a.json:
            sys.stdout.write(json.dumps(out, indent=1, default=str) + "\n")
        else:
            sys.stdout.write(f"bgrl-dash states verify ({a.run}):\n{text}\n")
        return 0                                     # diverged entries are marked, not fatal
    if a.json:
        sys.stdout.write(json.dumps(out, indent=1, default=str) + "\n")
    else:
        sys.stdout.write(f"bgrl-dash states {a.action} ({a.run}):\n" + text + "\n")
    return 0


def cmd_replays(a: argparse.Namespace) -> int:
    """Replay links of one run; --round R scans that shard (CPU) and
    caches its truncated games' indices in the derived store."""
    import json
    from bgrl.core.errors import BgrlError
    from bgrl.dash import replays as RP
    core, rc = _core(a, "replays")
    if core is None:
        return rc
    metas = core.metas()
    if a.run not in metas:
        sys.stderr.write(f"bgrl-dash replays: no run {a.run!r} in package {core.scope.label}\n")
        return 2
    meta = metas[a.run]
    cp = RP.cache_path(core.store.ensure(), a.run)
    if a.round is not None:
        print(f"bgrl-dash replays {a.run}: reading round {a.round}'s shard (CPU)...", flush=True)
        try:
            r = RP.scan_round(meta.path, a.round, cp,
                              progress=lambda i: print(f"  {i} games read", flush=True))
        except BgrlError as exc:
            sys.stderr.write(f"bgrl-dash replays: {exc}\n")
            return 2
        print(f"  {len(r['games'])} unfinished game(s) cached in {cp}", flush=True)
    out = RP.listing(meta.path, meta.game, run=a.run, pkg=core.scope.pkg,
                     cache=RP.read_cache(cp))
    if a.json:
        sys.stdout.write(json.dumps(out, indent=1, default=str) + "\n")
        return 0
    lines = [f"bgrl-dash replays ({a.run}):"]
    for c in out["crashes"]:
        lines.append(f"  crash  round {c['round']} game {c['game_idx']}: {c['error_type']} "
                     f"{c['error']}".rstrip())
        lines.append(f"    {c['command']}" if c["command"] else f"    ({c.get('why')})")
    for m in out["abandoned_missing"]:
        lines.append(f"  abandoned  round {m['round']}: {m['n']} game(s), {m['why']}")
    for t in out["truncated"]:
        lines.append(f"  truncated  round {t['round']}: {t['n']} of {t['games']} "
                     f"({', '.join(f'{v} {k}' for k, v in t['reasons'].items())})")
        if not t["present"]:
            lines.append(f"    ({t['why']})")
        elif not t.get("scanned"):
            lines.append(f"    find them: {t['scan_command']}")
        else:
            lines += [f"    {g['command']}" for g in t["items"]]
            if t.get("more"):
                lines.append(f"    ... and {t['more']} more")
    if len(lines) == 1:
        lines.append("  no crashed, abandoned or truncated game")
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    from bgrl.core.resolve import runs_root
    from bgrl.dash.scope import resolve_scope
    from bgrl.dash.server import DashApp
    scope = resolve_scope(a.game)
    root = runs_root(a.runs_root)
    # ready_s=0: the URL prints at once; the background refresher reads the
    # runs and the page fills in as each one is read
    app = DashApp(root, scope, port=a.port, rebuild=a.rebuild, ready_s=0).start()
    print(f"bgrl-dash {scope.label} ({len(app.metas())} runs under {root}; store "
          f"{app.store.root}): {app.url}", flush=True)
    if not a.no_browser:
        import webbrowser
        webbrowser.open(app.url)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *_: stop.set())
    try:
        while not stop.wait(0.25):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        app.shutdown()
        print("bgrl-dash: stopped", flush=True)
    return 0


COMMANDS = {"serve": cmd_serve, "status": cmd_status, "export": cmd_export,
            "compute": cmd_compute, "gc": cmd_gc, "panels": cmd_panels, "states": cmd_states,
            "replays": cmd_replays}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # status text uses ·, ↑, ↓: a piped stdout on Windows defaults to cp1252
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and (stream.encoding or "").lower() != "utf-8":
            stream.reconfigure(encoding="utf-8", errors="replace")
    from bgrl.core.errors import ConfigError
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [dash] %(message)s")
    try:
        return COMMANDS[args.cmd](args)
    except ConfigError as exc:
        sys.stderr.write(f"bgrl-dash: {exc}\n")
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
