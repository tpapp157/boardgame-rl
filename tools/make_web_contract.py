"""Write the web-client contract fixtures: real Snapshots, one per phase / situation per game, under
tests/fixtures/web_contract/<game>/<case>.json. test_web_contract validates
every file against bgrl/play/schemas/Snapshot.json, and contract_lint
checks that the JS only reads fields those schemas define.

    python -I tools/make_web_contract.py            (re)write the fixtures
    python -I tools/make_web_contract.py --check    exit 1 if any is stale

Games: Goofspiel and Kuhn (bundled). A game package can add its own
fixtures by calling cases() with its GameModule.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from bgrl.play.session import Session  # noqa: E402
from bgrl.play.types import Capabilities, Playback, SessionSettings  # noqa: E402

OUT = os.path.join(ROOT, "tests", "fixtures", "web_contract")


def _sess(gm, spec, root, slots, **kw):
    st = SessionSettings(spec=spec, seed=7, slots=tuple(slots),
                         playback=Playback("manual", 0), **kw)
    return Session(gm, st, runs_root=root, capabilities=Capabilities())


def _snap(s, p, **kw):
    return s.observe(p, **kw).snapshot.to_json()


def _play(s, n):
    for _ in range(n):
        snap = s.observe(s.host).snapshot
        if snap.over is not None:
            return
        if snap.awaiting.kind == "agent":
            s.step_agent(s.host, snap.version, n=1)
        else:
            s.submit(s.host, snap.legal[0].id, snap.version)


def cases(gm, spec, root):
    """{case: snapshot JSON} for one game: start / waiting / over (seat 0
    vs a bot), past (at_ply), diagnostic, spoiled (host reveal), curtain
    and confirmed (hot seat)."""
    n = gm.num_players(spec)
    out = {}
    s = _sess(gm, spec, root, ["external:human"] + ["bot:random"] * (n - 1))
    p0 = s.principal_for_slot(0)
    out["start_seat0"] = _snap(s, p0)
    out["spectator"] = _snap(s, s.spectator)
    _play(s, 1)
    out["after_move"] = _snap(s, p0)
    if s.history.head_ply:
        out["past"] = _snap(s, p0, at_ply=0)
    _play(s, 400)
    out["over"] = _snap(s, p0)
    s.close()
    s = _sess(gm, spec, root, ["external:human"] * n, play_mode="diagnostic")
    _play(s, 1)
    out["diagnostic"] = _snap(s, s.host)
    v = s.observe(s.host).snapshot.version
    s.set(s.host, v, reveal=True)
    out["spoiled"] = _snap(s, s.host)
    s.close()
    s = _sess(gm, spec, root, ["external:human"] * n, handoff="curtain")
    out["curtain"] = _snap(s, s.host)
    aw = s.observe(s.host).snapshot.awaiting
    if aw.seats:
        s.set(s.host, s.observe(s.host).snapshot.version, curtain_confirm=aw.seats[0])
        out["curtain_confirmed"] = _snap(s, s.host)
    s.close()
    return out


def games():
    from bgrl.games import goofspiel, kuhn
    return {"goofspiel": (goofspiel.GOOFSPIEL, {"num_players": 2, "n_cards": 4}),
            "kuhn": (kuhn.KUHN2, {"num_players": 2})}


def render_all(out_dir=OUT, extra=None):
    files = {}
    with tempfile.TemporaryDirectory() as root:
        for name, (gm, spec) in {**games(), **(extra or {})}.items():
            for case, snap in cases(gm, spec, root).items():
                files[os.path.join(out_dir, name, case + ".json")] = \
                    json.dumps(snap, indent=1, sort_keys=True) + "\n"
    return files


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    files = render_all()
    stale = [p for p, t in files.items()
             if not os.path.exists(p) or open(p, encoding="utf-8").read() != t]
    if "--check" in argv:
        for p in stale:
            print("stale:", os.path.relpath(p, ROOT))
        return 1 if stale else 0
    for p, t in files.items():
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(t)
    print(f"wrote {len(files)} fixtures ({len(stale)} changed) under "
          f"{os.path.relpath(OUT, ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
