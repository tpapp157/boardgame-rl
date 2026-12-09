"""The Runs view payloads (cards, table) and actions (mark seen,
pin) on the fixture runs_root (tests/fixtures/dash/runs), store in tmp.
CPU only; never touches the GPU."""

import http.client
import json
from pathlib import Path

import pytest

from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import runs as R

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
LATER = 2000000000.0          # years later


def _app(store_dir, clock=NOW, runs=RUNS):
    return DashApp(runs, resolve_scope("hexrailway"),
                   store=Store(runs, "hexrailway", override=store_dir), clock=lambda: clock)


@pytest.fixture
def app(tmp_path, pinned_runs):
    """Reads the copy with pinned file times: card and row order follow
    the recorded events, not the checkout date."""
    with _app(tmp_path / "store", runs=pinned_runs) as a:
        yield a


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
    c.close()
    return r.status, json.loads(raw) if raw else None


def test_runs_payload(app, tmp_path):
    st, cards = _call(app, "/api/view/runs/cards")
    assert st == 200
    by = {c["run"]: c for c in cards["cards"]}
    assert set(by) == {"hx_ts_mixaug", "hx_v1_3p"}
    assert all(c["light"]["cls"] in ("ok", "warn", "bad") for c in cards["cards"])
    mix = by["hx_ts_mixaug"]
    # chronic SOFT alarms are shown, but never red
    assert mix["alarms"]["text"] == "0 new · 2 chronic"
    assert {i["alarm"] for i in mix["alarms"]["items"]} == {"probe_kl_max", "ratio_p95_max"}
    assert all(i["state"] == "CHRONIC" and i["cls"] != "bad" for i in mix["alarms"]["items"])
    assert mix["light"]["cls"] != "bad"
    assert any("kl_stop off" in b for b in mix["alarms"]["badges"])
    # strength cell: both designs, per N; the headline anchor is the strongest bot
    s = mix["strength"]
    assert s["kind"] == "anchor" and set(s["designs"]) == {"learner_vs_bots", "bot_vs_learners"}
    assert [r["label"] for r in s["rows"]] == ["3p", "4p", "5p",
                                               "pooled N (normalised by mirror E[1/N])"]
    assert s["anchor"] == "bot:investor" and s["pooled_over_n"]
    assert s["instability"]["ratio"] > 3 and s["instability"]["word"] == "oscillating"
    assert s["elo"] and "run-local" in s["elo"]["label"]
    assert mix["since"]["first"] and mix["gpu"]["baseline_mb"] is not None
    assert "typical" in mix["last_cycle"]["text"]
    # years later the same cards: nothing depends on a guessed state
    with _app(tmp_path / "store", clock=LATER, runs=app.runs_root) as later:
        st, c2 = _call(later, "/api/view/runs/cards")
        assert st == 200 and [x["run"] for x in c2["cards"]] == [x["run"] for x in cards["cards"]]
        assert all("status" not in x and x["light"]["cls"] in ("ok", "warn", "bad")
                   for x in c2["cards"])


def test_recent_cards():
    rows = [{"run": r, "last_update": u} for r, u in
            [("a", 5.0), ("b", None), ("c", 9.0), ("d", 5.0), ("e", 1.0)]]
    assert [r["run"] for r in R.recent(rows)] == ["c", "a", "d"]


def test_sort_and_pin(app):
    rows = [{"run": "a", "last_update": 50}, {"run": "b", "last_update": 10, "pinned": True},
            {"run": "c", "last_update": 99}, {"run": "d", "last_update": 1, "error": {"text": "x"}},
            {"run": "e", "last_update": None}]
    assert [r["run"] for r in sorted(rows, key=R.sort_key)] == ["d", "b", "c", "a", "e"]
    # over HTTP: rows sorted; Variations = differing config keys
    st, t = _call(app, "/api/view/runs/table")
    assert st == 200 and [r["run"] for r in t["rows"]] == ["hx_ts_mixaug", "hx_v1_3p"]
    assert "eval.families" in t["variations"]
    assert not any("seed" in k for k in t["variations"])
    assert t["rows"][1]["variations"]["eval.families"] == '["3p"]'
    assert t["max_compare"] == 4
    # pin: the run moves to the top; persisted in dash.json
    with _app(app.store.root.parent, clock=LATER, runs=app.runs_root) as later:
        st, out = _call(later, "/api/action/runs/pin", {"run": "hx_v1_3p", "pinned": True})
        assert st == 200 and out["pinned"] == ["hx_v1_3p"]
        st, t2 = _call(later, "/api/view/runs/table")
        assert [r["run"] for r in t2["rows"]] == ["hx_v1_3p", "hx_ts_mixaug"]
        assert later.store.load_settings()["pinned"] == ["hx_v1_3p"]
        st, _ = _call(later, "/api/action/runs/pin", {"run": "nope"})
        assert st == 404
        st, _ = _call(later, "/api/action/runs/nope", {})
        assert st == 404


def test_run_colours_stable_across_sessions(tmp_path):
    store = tmp_path / "store"
    Store(RUNS, "hexrailway", override=store).ensure().save_settings(
        {"run_colours": {"hx_v1_3p": 2}})
    with _app(store) as a:
        st, c = _call(a, "/api/view/runs/cards")
        # nothing selected: every run grey
        assert {x["colour"] for x in c["cards"]} == {"--context"}
        st, c = _call(a, "/api/view/runs/cards?sel=hx_ts_mixaug,hx_v1_3p")
        col1 = {x["run"]: x["colour"] for x in c["cards"]}
        # the remembered slot is kept; the newly selected run got the lowest free one
        assert col1 == {"hx_v1_3p": "--runs-3", "hx_ts_mixaug": "--runs-1"}
        # a GET never writes: the run bar POSTs the selection
        assert Store(RUNS, "hexrailway", override=store).load_settings()["run_colours"] == \
            {"hx_v1_3p": 2}
        st, out = _call(a, "/api/selection", {"runs": ["hx_ts_mixaug", "hx_v1_3p"]})
        assert st == 200 and out["slots"] == {"hx_ts_mixaug": 0, "hx_v1_3p": 2}
        # mark seen: remembered per run
        st, out = _call(a, "/api/action/runs/seen", {"runs": ["hx_ts_mixaug"]})
        assert st == 200 and out["last_seen"]["hx_ts_mixaug"]["cycle"] == 90
        st, c = _call(a, "/api/view/runs/cards")
        mix = next(x for x in c["cards"] if x["run"] == "hx_ts_mixaug")
        assert not mix["since"]["first"] and mix["since"]["text"] == "nothing new"
    with _app(store) as b:                                # a new session
        st, c = _call(b, "/api/view/runs/cards?sel=hx_ts_mixaug,hx_v1_3p")
        assert {x["run"]: x["colour"] for x in c["cards"]} == col1
        mix = next(x for x in c["cards"] if x["run"] == "hx_ts_mixaug")
        assert mix["since"]["text"] == "nothing new"
        st, _ = _call(b, "/api/action/runs/seen", {"runs": "hx_v1_3p"})
        assert st == 400
    saved = Store(RUNS, "hexrailway", override=store).load_settings()
    assert saved["run_colours"] == {"hx_v1_3p": 2, "hx_ts_mixaug": 0}


# ---- table caption and strength column ------------------------------------------------
LATE = NOW + 3 * 86400             # three days on


def test_constant_columns_collapsed(tmp_path):
    with _app(tmp_path / "store", clock=LATE) as a:
        st, t = _call(a, "/api/view/runs/table")
        # identical on every row -> caption, column hidden
        assert any(c.startswith("all: ") and c.endswith("alarms") for c in t["caption"])
        assert {"alarms", "warnings"} <= set(t["hidden"])
        # the warning every run has is said once, as a plain note next to the
        # caption (the technical text is behind its info icon)
        assert not any("one bucket" in c for c in t["caption"])
        shared = [n for n in t["notes"] if "one bucket" in n["text"]]
        assert len(shared) == 1 and all(not r["own_warnings"] for r in t["rows"])
        assert "gpu" not in t["hidden"] and any(r["gpu"] for r in t["rows"])
        assert "tags" not in t["hidden"]                         # one run has tags
    one = R.table_caption([{"alarms": {"text": "0 new"}, "warnings": [], "tags": [],
                            "gpu": None}])
    assert one["caption"] == [] and "alarms" not in one["hidden"]   # 1 row: nothing "identical"


def test_strength_cell_names_anchor_and_design(tmp_path):
    with _app(tmp_path / "store") as a:
        st, t = _call(a, "/api/view/runs/table")
        head = t["strength_head"]
        # both rows: 1 learner vs bots, at different N -> design in the header, N per cell
        assert head["text"] == "Fair share (1 learner vs bots)" and head["per_cell"] == ["n"]
        assert "fair share" in head["title"]                         # unit tooltip
        hd = {r["run"]: r["headline"] for r in t["rows"]}
        assert hd["hx_v1_3p"]["n_label"] == "3p" and hd["hx_ts_mixaug"]["n_label"] == "pooled N"
        assert all(len(h["spark"]) >= 2 for h in hd.values())
        # flat trends: no arrow (only a significant trend gets one)
        assert all(h["arrow"] == "" for h in hd.values() if h["trend"] not in ("up", "down"))
    one = R.strength_header([{"design": "bot_vs_learners", "anchor": "bot:clock", "n_label": "3p"}])
    assert one["text"] == "Fair share (bot:clock vs learners, 3p)" and one["per_cell"] == []
