"""Notes (append-only, latest wins), saved views and replay links.
Fixture runs_root (tests/fixtures/dash/runs) with the store in tmp; replay
links on a tmp run dir with a Goofspiel shard. CPU only; never the GPU."""

import http.client
import json
import os
from pathlib import Path

import pytest

from bgrl.core.errors import ConfigError
from bgrl.dash import notes as N
from bgrl.dash import replays as RP
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
RUN = "hx_ts_mixaug"


def _app(store_dir, clock=NOW):
    return DashApp(RUNS, resolve_scope("hexrailway"),
                   store=Store(RUNS, "hexrailway", override=store_dir), clock=lambda: clock)


def _call(app, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", app.port, timeout=30)
    h = {"Host": f"127.0.0.1:{app.port}", "X-BGRL-Secret": app.secret}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h["Content-Type"] = "application/json"
    c.request("POST" if body is not None else "GET", path, body=data, headers=h)
    r = c.getresponse()
    raw = r.read()
    etag = r.getheader("ETag")
    c.close()
    return r.status, (json.loads(raw) if raw else None), etag


# ---- notes: pure rules -----------------------------------------------------------------
def test_supersede_and_tombstone(tmp_path):
    p = tmp_path / "notes.jsonl"
    runs = {"a", "b"}
    a = N.make_record({"run": "a", "text": "first"}, ts=1.0, runs=runs)
    N.append(p, a)
    recs, _ = N.read_records(p)
    a2 = N.make_record({"run": "a", "text": "first, edited", "supersedes": a["id"]}, ts=2.0,
                       runs=runs, existing={r["id"]: r for r in recs})
    N.append(p, a2)
    b = N.make_record({"run": "b", "text": "other run", "step": 1000}, ts=3.0, runs=runs)
    N.append(p, b)
    recs, _ = N.read_records(p)
    live = N.live(recs)
    # latest wins, newest first; the chain keeps its root and version count
    assert [n["text"] for n in live] == ["other run", "first, edited"]
    edited = live[1]
    assert edited["root"] == a["id"] and edited["versions"] == 2
    # a tombstone of ANY chain member hides the chain; history stays in the file
    t = N.make_record({"run": "a", "tombstone": a["id"]}, ts=4.0, runs=runs,
                      existing={r["id"]: r for r in recs})
    N.append(p, t)
    recs, _ = N.read_records(p)
    assert [n["text"] for n in N.live(recs)] == ["other run"]
    assert len(recs) == 4 and recs[0]["text"] == "first"
    # a torn trailing line is skipped, not fatal
    with open(p, "ab") as f:
        f.write(b'{"id": "x", "run"')
    recs, bad = N.read_records(p)
    assert len(recs) == 4 and bad == 1


def test_note_validation():
    runs = {"a", "b"}
    ok = N.make_record({"run": "a", "text": "  x  ", "cycle": "7", "view_url": "#v=health"},
                       ts=1.0, runs=runs)
    assert ok["text"] == "x" and ok["cycle"] == 7 and ok["view_url"] == "#v=health"
    bad = [
        ({"run": "zz", "text": "x"}, "run"),
        ({"run": "a", "text": ""}, "text"),
        ({"run": "a", "text": "x" * (N.MAX_TEXT + 1)}, "text"),
        ({"run": "a", "text": "x", "step": "ten"}, "step"),
        ({"run": "a", "text": "x", "view_url": "http://elsewhere"}, "view_url"),
        # no decisions, tags or acks: notes are plain text
        ({"run": "a", "text": "x", "kind": "decision"}, "kind"),
        ({"run": "a", "text": "x", "decision": "best"}, "decision"),
        ({"run": "a", "text": "x", "alarm": "gpu"}, "alarm"),
        ({"run": "a", "tombstone": "nope"}, "tombstone"),
    ]
    for body, field in bad:
        with pytest.raises(ConfigError) as ei:
            N.make_record(body, ts=1.0, runs=runs)
        assert (ei.value.context or {}).get("field") == field, body
    other = N.make_record({"run": "b", "text": "y"}, ts=1.0, runs=runs)
    with pytest.raises(ConfigError):          # supersede across runs
        N.make_record({"run": "a", "text": "z", "supersedes": other["id"]}, ts=2.0, runs=runs,
                      existing={other["id"]: other})


def test_notes_http_roundtrip(tmp_path):
    store = tmp_path / "store"
    with _app(store) as a:
        st, d, tag0 = _call(a, f"/api/view/notes/list?runs={RUN}")
        assert st == 200 and d["runs"][RUN] == []
        st, out, _ = _call(a, "/api/notes", {"run": RUN, "text": "value loss up after lr change",
                                             "cycle": 90, "view_url": "#v=curves&r=" + RUN})
        assert st == 200 and out["note"]["cycle"] == 90
        nid = out["note"]["id"]
        st, d, tag1 = _call(a, f"/api/view/notes/list?runs={RUN}")
        assert tag1 != tag0                      # a note changes the answer's ETag
        (n,) = d["runs"][RUN]
        assert n["text"].startswith("value loss") and n["where"] == "cycle 90"
        assert n["view_url"] == "#v=curves&r=" + RUN and not n["edited"]
        # edit, then delete
        st, out, _ = _call(a, "/api/notes", {"run": RUN, "text": "lr change: fine",
                                             "supersedes": nid})
        assert st == 200
        (n,) = _call(a, f"/api/view/notes/list?runs={RUN}")[1]["runs"][RUN]
        assert n["text"] == "lr change: fine" and n["edited"]
        st, _, _ = _call(a, "/api/notes", {"run": RUN, "tombstone": n["id"]})
        assert st == 200 and _call(a, f"/api/view/notes/list?runs={RUN}")[1]["runs"][RUN] == []
        # errors name the field
        st, err, _ = _call(a, "/api/notes", {"run": RUN, "text": "x", "kind": "decision"})
        assert st == 400
        st, _, _ = _call(a, "/api/notes", {"run": "nope", "text": "x"})
        assert st == 404
    # the file is append-only and outlives the server
    recs, _ = N.read_records(Store(RUNS, "hexrailway", override=store).user / N.NOTES_FILE)
    assert len(recs) == 3


# ---- saved views -----------------------------------------------------------------------
def test_saved_view_roundtrip(tmp_path):
    store = tmp_path / "store"
    h = "#v=curves&r=hx_ts_mixaug,hx_v1_3p&key=loss/value"
    with _app(store) as a:
        st, out, _ = _call(a, "/api/action/views/save", {"name": "my value loss", "hash": h})
        assert st == 200 and out["link"] == "#view=my value loss"
        st, d, _ = _call(a, "/api/view/notes/views")
        assert d["views"]["my value loss"]["hash"] == h
        for body in ({"name": "a/b", "hash": h}, {"name": "x", "hash": "v=runs"},
                     {"name": "x", "hash": "#view=other"}, {"name": "", "hash": h}):
            assert _call(a, "/api/action/views/save", body)[0] == 400, body
    with _app(store) as b:                                  # a new session keeps it
        assert _call(b, "/api/view/notes/views")[1]["views"]["my value loss"]["hash"] == h
        assert _call(b, "/api/action/views/delete", {"name": "my value loss"})[0] == 200
        assert _call(b, "/api/action/views/delete", {"name": "my value loss"})[0] == 404
        assert _call(b, "/api/view/notes/views")[1]["views"] == {}
    assert Store(RUNS, "hexrailway", override=store).load_settings()["saved_views"] == {}


# ---- replay links ----------------------------------------------------------------------
def _summary(exp, rnd, *, games, trunc=0.0, abandoned=0):
    exp.mkdir(parents=True, exist_ok=True)
    (exp / f"shard_{rnd:06d}.summary.json").write_text(json.dumps({
        "round": rnd, "games": games, "abandoned": abandoned,
        "trunc_by_reason": {"turn_cap": trunc} if trunc else {},
        "shard": f"shard_{rnd:06d}.bgrl.gz"}), encoding="utf-8")


def test_replay_link_pruned_grey(tmp_path):
    from fixtures.analysis_toy import GOOF_REF, goof_records, write_shard
    run = tmp_path / "toy"
    exp, crash = run / "experience", run / "crash_logs"
    crash.mkdir(parents=True)
    (crash / "crash_3_7_20261128_101500_000001.json").write_text(json.dumps({
        "format": "bgrl.crash/1", "kind": "engine", "game_idx": 7, "phase": "main",
        "error": {"type": "EngineError", "message": "bad move"}, "gamelog": {}}),
        encoding="utf-8")
    (crash / "nan_00019004.npz").write_bytes(b"not a game")          # learner dump: skipped
    _summary(exp, 3, games=10, abandoned=2)        # 2 abandoned, only 1 dump
    _summary(exp, 4, games=4, trunc=0.5)           # 2 truncated, shard pruned
    recs = goof_records(4, generator="bot:random", round_=5)
    for i in (1, 3):
        recs[i]["meta"]["truncated"] = True
        recs[i]["meta"]["truncation_reason"] = "turn_cap"
    write_shard(exp / "shard_000005.bgrl.gz", recs, round_=5, generator="bot:random")
    _summary(exp, 5, games=4, trunc=0.5)           # 2 truncated, shard present

    out = RP.listing(run, GOOF_REF, run="toy", pkg="goofspiel", cache={})
    (c,) = out["crashes"]
    assert c["present"] and c["round"] == 3 and c["game_idx"] == 7
    assert c["command"].startswith(f"bgrl-replay --game {GOOF_REF} --crash ")
    (m,) = out["abandoned_missing"]
    assert m["round"] == 3 and m["n"] == 1 and not m["present"]
    t5, t4 = out["truncated"]                      # newest first
    assert t4["round"] == 4 and not t4["present"] and "pruned" in t4["why"]
    assert "scan_command" not in t4 and not t4["items"]
    assert t5["present"] and not t5["scanned"]
    assert t5["scan_command"] == "bgrl-dash replays toy --game goofspiel --round 5"

    # the scan (what `bgrl-dash replays --round 5` runs) caches the indices
    cp = tmp_path / "derived" / RP.CACHE_FILE
    got = RP.scan_round(run, 5, cp)
    assert [g["game_idx"] for g in got["games"]] == [1, 3]
    t5 = RP.listing(run, GOOF_REF, run="toy", pkg="goofspiel",
                    cache=RP.read_cache(cp))["truncated"][0]
    assert t5["scanned"] and [g["game_idx"] for g in t5["items"]] == [1, 3]
    assert "--game-idx 3" in t5["items"][1]["command"]
    # a rewritten shard invalidates the cached scan
    shard = exp / "shard_000005.bgrl.gz"
    st = shard.stat()
    os.utime(shard, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    t5 = RP.listing(run, GOOF_REF, run="toy", pkg="goofspiel",
                    cache=RP.read_cache(cp))["truncated"][0]
    assert not t5["scanned"]
    with pytest.raises(Exception, match="pruned"):
        RP.scan_round(run, 4, cp)


def test_replay_payload_on_fixture_run(tmp_path):
    with _app(tmp_path / "store") as a:
        st, d, _ = _call(a, f"/api/view/notes/replays?runs={RUN}")
        assert st == 200 and d["crashes"] == [] and "help" in d
        assert _call(a, "/api/view/notes/replays?runs=hx_ts_mixaug,hx_v1_3p")[0] == 400
