"""`bgrl-dash status` (text and --json) on the fixture runs_root,
through DashCore (no HTTP); store in tmp. CPU only."""

import json
from pathlib import Path

import pytest

from bgrl.dash import cli
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.status import render_text, status_payload
from bgrl.dash.store import Store

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
LATER = 2000000000.0          # years after the fixture runs' last activity


def _core(tmp_path, clock, runs=RUNS):
    return DashCore(runs, resolve_scope("hexrailway"),
                    store=Store(runs, "hexrailway", override=tmp_path / "store"),
                    clock=lambda: clock)


def test_status_text_and_json(tmp_path, pinned_runs):
    # pinned file times: run order follows the recorded events, not the checkout date
    core = _core(tmp_path, NOW, pinned_runs)
    p = status_payload(core)
    assert set(p) == {"status", "run", "cards", "table", "evals", "health"}
    # the same answers the server gives (one router, two transports)
    assert p["status"]["runs"] == ["hx_ts_mixaug", "hx_v1_3p"]
    assert p["table"] == core.get("/api/view/runs/table")
    live = [c["run"] for c in p["cards"]["cards"]]
    assert sorted(live) == ["hx_ts_mixaug", "hx_v1_3p"]
    assert p["health"]["runs"] == live
    text = render_text(p)
    assert text.startswith("hexrailway · 2 runs under ")
    for run in live:
        assert f" {run}  cycle " in text
    # one block per recent run: strength, alarms (episodes), health cells, GPU
    assert "0 new · 2 chronic" in text and "probe_kl_max · chronic" in text
    assert "1 learner vs bots" in text and "instability " in text
    assert "Learner   probe KL" in text and \
        "[standing violation, not noise: probe_kl_max 10×]" in text
    assert "gpu       shared " in text
    assert "other runs:" not in text                   # both have a block
    # checkpoints + the newest mini-eval
    e = p["evals"]["hx_ts_mixaug"]
    assert e["ckpts"] >= 1 and e["n_evals"] >= 1 and e["latest_elo"]["elo"] is not None
    assert f"{e['n_evals']} mini-evals · newest {e['latest_elo']['entrant']} Elo " in text

    # years later: the same blocks (no state is guessed); a run without a
    # card gets one line
    p2 = status_payload(_core(tmp_path / "b", LATER, pinned_runs))
    assert [c["run"] for c in p2["cards"]["cards"]] == live
    p2["cards"]["cards"] = p2["cards"]["cards"][:1]
    t2 = render_text(p2)
    lines = [ln for ln in t2.split("other runs:")[1].splitlines() if ln.startswith("  hx_")]
    assert len(lines) == 1 and "updated " in lines[0] and "alarms " in lines[0]


def test_status_one_run_and_cli(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("BGRL_DASH_STORE", str(tmp_path / "store"))
    p = status_payload(_core(tmp_path, LATER), "hx_v1_3p")
    assert [r["run"] for r in p["table"]["rows"]] == ["hx_v1_3p"]
    # one run asked for: its full block
    t = render_text(p)
    assert " hx_v1_3p  cycle " in t and "    evals     " in t and "health    " in t
    assert cli.main(["status", "--game", "hexrailway", "--runs-root", str(RUNS),
                     "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [r["run"] for r in out["table"]["rows"]] and out["status"]["game"] == "hexrailway"
    assert cli.main(["status", "--game", "hexrailway", "--runs-root", str(RUNS),
                     "hx_v1_3p"]) == 0
    assert "hx_v1_3p" in capsys.readouterr().out
    # unknown run, missing --game: exit 2, nothing written into the runs_root
    assert cli.main(["status", "--game", "hexrailway", "--runs-root", str(RUNS),
                     "nope"]) == 2
    with pytest.raises(SystemExit) as ex:
        cli.main(["status"])
    assert ex.value.code == 2
    assert not (RUNS / "_dash").exists()
