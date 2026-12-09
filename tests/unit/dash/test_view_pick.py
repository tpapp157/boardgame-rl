"""Pick checkpoint: P(best) from the ratings bootstrap draws, the
tied set, pruned checkpoints, the generated confirmation commands, rollback
candidates and the view payload on a real (fixture) run-local refit."""

import math
import shlex
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bgrl.dash import fitworker, panels, studies, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import pick
from bgrl.dash.views import studies as SV
from bgrl.eval import ratings
from bgrl.eval.cli import _parser
from bgrl.eval.ledger import make_row

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
NOW = 1795400000.0


@pytest.fixture()
def app(tmp_path, monkeypatch):
    views.load_all()
    # the fixture's degenerate entrants (never won) run every bootstrap fit to
    # its iteration cap: 20 resamples keep the test fast, the rules are the same
    monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)
    return DashApp(RUNS, resolve_scope("hexrailway"),
                   store=Store(RUNS, "hexrailway", override=tmp_path / "store"),
                   clock=lambda: NOW)


def _fit(app, tid):
    t = SV.targets(app)[1][tid]
    k = studies.fit_key(t)
    fitworker.start(app.store, t, k, spawn=False)
    assert fitworker.run_job(fitworker.fit_dir(app.store, k) / "job.json") == 0
    return k


def _table(app, run, **params):
    vs = app.refresh_many([run])
    ctx = panels.PanelCtx(app, [run], vs, params, base.run_styles([run], [run]))
    return views.PAYLOADS[("pick", "table")](ctx)


def _row(i, seats, ranks):
    win = [1.0 if r == min(ranks) else 0.0 for r in ranks]
    return make_row(study="syn", game="toy.g:GAME", game_idx=i, cell=0,
                    slots=[{"seat": s, "entrant": e} for s, e in enumerate(seats)],
                    returns={"win": win}, finished=True,
                    rank_key=[[float(-r)] for r in ranks], seed_key=[i], moves_hash=f"m{i}",
                    turns=30, decisions=90)


# ---------------------------------------------------------------------------
def test_pbest_sums_to_one():
    """Per run, P(best) over its checkpoints sums to 1; a clearly stronger
    checkpoint gets most of it; bots get none; an argmax tie splits."""
    rng = np.random.default_rng(3)
    strength = {"r/1000": 0.0, "r/2000": 0.6, "r/3000": 1.6, "r/4000": 1.5,
                "q/1000": 0.3, "q/2000": 0.2, "bot:x": 0.8}
    ids = list(strength)
    rows = []
    for i in range(900):
        a, b = rng.choice(len(ids), 2, replace=False)
        pa = 1 / (1 + math.exp(strength[ids[b]] - strength[ids[a]]))
        ranks = [0, 1] if rng.random() < pa else [1, 0]
        rows.append(_row(i, [ids[a], ids[b]], ranks))
    res = studies.analyse(rows, {}, options={"n_boot": 60})
    ents = res["by_n"]["2"]["ratings"]["entrants"]
    for run in ("r", "q"):
        own = [e for e in ents if e["run"] == run]
        assert sum(e["p_best"] for e in own) == pytest.approx(1.0)
    pb = {e["id"]: e["p_best"] for e in ents if e["run"] == "r"}
    assert pb["r/3000"] + pb["r/4000"] > 0.95 and pb["r/1000"] < 0.01
    assert all("p_best" not in e for e in ents if e["run"] is None)
    # the bootstrap draws are opt-in in eval.ratings and match its CI
    fit = ratings.fit(rows, split_by=("num_players",), n_boot=30, n_sim=0, keep_draws=True)
    sp = fit["num_players=2"]
    (b,) = sp["boot"]
    assert b["elo"].shape == (30, len(b["ids"]))
    j = b["ids"].index("r/3000")
    assert np.percentile(b["elo"][:, j], 2.5) == pytest.approx(sp["entrants"]["r/3000"]["lo"])
    assert "boot" not in ratings.fit(rows, split_by=("num_players",), n_boot=5, n_sim=0)[
        "num_players=2"]
    # exact ties in a draw split it evenly
    boot = [{"component": 0, "ids": ["r/1", "r/2", "bot:x"],
             "elo": np.array([[5.0, 5.0, 9.0], [1.0, 3.0, 0.0]])}]
    ee = [{"id": "r/1", "run": "r", "elo": 2.0, "component": 0},
          {"id": "r/2", "run": "r", "elo": 4.0, "component": 0},
          {"id": "bot:x", "run": None, "elo": 3.0, "component": 0}]
    assert studies.p_best(boot, ee) == {"r/1": 0.25, "r/2": 0.75}


def test_tied_set(app):
    """The run-local refit of hx_v1_3p (its mini-evals, per N): the tied set
    is every checkpoint whose CI reaches #1's lower bound, the header names
    its size, and the candidates are the archived tied ones (at most 6)."""
    _fit(app, "r:hx_v1_3p")
    p = _table(app, "hx_v1_3p")
    assert p["scale"] == "r:hx_v1_3p" and p["state"]["state"] == "fresh"
    assert p["n"] == 3 and p["fit"]["ns"] == [3]
    rows = p["rows"]
    assert [r["rank"] for r in rows] == list(range(1, len(rows) + 1))
    assert [r["elo_v"] for r in rows] == sorted((r["elo_v"] for r in rows), reverse=True)
    top = rows[0]
    for r in rows:
        want = r is top or (r["hi_v"] is not None and r["hi_v"] >= top["lo_v"])
        assert r["tied"] == want, r["id"]
    tied = [r for r in rows if r["tied"]]
    assert len(tied) >= 2 and p["tied"] == len(tied)
    assert f"{len(tied)} checkpoints are statistically tied for best" in p["header"]
    assert "~50 Elo" in p["header"] and f"~{p['commands']['per_pair']} games/pair" in p["header"]
    assert sum(r["p_best_v"] for r in rows if r["p_best_v"] is not None) == pytest.approx(1.0)
    assert not rows[-1]["tied"] and rows[-1]["id"] == "hx_v1_3p/0"   # never won a game
    sel_tied = [r["id"] for r in tied if r["selectable"]]
    assert p["candidates"] == sel_tied[:pick.MAX_CANDIDATES]
    assert p["bots"] == ["bot:clock", "bot:investor", "bot:random"]
    assert rows[0]["vs_bots"]["bot:random"].endswith(")")          # score (games)
    assert p["anchor"] == "bot:investor"
    assert "mark_best" not in p                # no decision records


def test_pruned_not_selectable(app):
    """A checkpoint the archive no longer holds is listed but cannot be
    picked: never a confirmation candidate."""
    _fit(app, "r:hx_v1_3p")
    p = _table(app, "hx_v1_3p")
    gone = [r for r in p["rows"] if not r["present"]]
    assert [r["id"] for r in gone] == ["hx_v1_3p/20000"]            # in a ledger, not archived
    assert gone[0]["state"] == "not archived" and not gone[0]["selectable"]
    assert "hx_v1_3p/20000" not in p["candidates"]
    assert all("hx_v1_3p/20000" not in ln for ln in p["commands"]["lines"])
    # an indexed step whose dir went away reads as pruned
    ents = [{"id": "x/5", "run": "x", "step": 5, "elo": 10.0, "lo": 0.0, "hi": 20.0,
             "games": 40, "bound": None, "p_best": 0.7, "tied": True},
            {"id": "x/9", "run": "x", "step": 9, "elo": 5.0, "lo": -5.0, "hi": 15.0,
             "games": 40, "bound": None, "p_best": 0.3, "tied": True}]
    rows = pick.rank_rows(ents, "x", {5: {"present": False, "cycle": 1},
                                      9: {"present": True, "cycle": 2}}, [])
    assert rows[0]["state"] == "pruned" and not rows[0]["selectable"]
    assert [c["id"] for c in pick.candidates(rows)] == ["x/9"]
    assert "1 of them is pruned" in pick.header(rows, 2, pick.candidates(rows), 400, 50)


def _cands(n):
    return [{"id": f"run/{1000 * (i + 1)}"} for i in range(n)]


def test_command_generation(tmp_path):
    """Every generated line is a valid bgrl-eval command; each pair of
    candidates meets in ~per_pair games; the pooled refit reads them back."""
    parser = _parser()

    def check(lines):
        studies_ = []
        for ln in lines:
            argv = shlex.split(ln)
            assert argv[0] == "bgrl-eval"
            a = parser.parse_args(argv[1:])
            if a.cmd == "match":
                studies_.append(a.study)
        assert len(set(studies_)) == len(studies_)
        return [parser.parse_args(shlex.split(ln)[1:]) for ln in lines]

    root = tmp_path / "my runs"                                    # a space: quoted
    # 2 players, 3 candidates: one match per pair, 2 seatings per cell
    c = pick.commands(_cands(3), run="run", n=2, runs_root=root, tag="abc123",
                      filler="bot:x", per_pair=400)
    args = check(c["lines"])
    assert c["matches"] == 3 and c["games_per_cell"] == 200
    assert [a.entrants for a in args[:3]] == [["run/1000", "run/2000"], ["run/1000", "run/3000"],
                                              ["run/2000", "run/3000"]]
    assert all(a.runs_root == str(root) for a in args)
    last = args[-1]
    assert last.cmd == "ratings" and last.pool == "pick_abc123_2p_*" and last.run == "run"
    assert last.split_by == ["num_players"] and last.anchor == "bot:x"
    # 3 players, 6 candidates: C(6,3) = 20 compositions, a pair meets in
    # C(4,1) = 4 of them, 3! seatings per cell
    c = pick.commands(_cands(6), run="run", n=3, runs_root=root, tag="t", filler=None,
                      per_pair=382)
    check(c["lines"])
    assert c["matches"] == 20 and c["games_per_cell"] == math.ceil(math.ceil(382 / 4) / 6)
    # fewer candidates than seats: the rest filled with the anchor bot
    c = pick.commands(_cands(2), run="run", n=4, runs_root=root, tag="t", filler="bot:x",
                      per_pair=100)
    (m, _r) = check(c["lines"])
    assert m.entrants == ["run/1000", "run/2000", "bot:x", "bot:x"]
    assert any("filled with bot:x" in s for s in c["notes"])
    # one candidate: nothing to run
    assert pick.commands(_cands(1), run="run", n=2, runs_root=root, tag="t", filler="bot:x",
                         per_pair=100)["lines"] == []
    # the default runs root is not spelled out
    from bgrl.core.resolve import runs_root
    c = pick.commands(_cands(2), run="run", n=2, runs_root=runs_root(), tag="t",
                      filler=None, per_pair=10)
    assert all("--runs-root" not in ln for ln in c["lines"])


def test_held_out_line_for_a_planned_study(tmp_path):
    d = tmp_path / "eval" / "ladder_x"
    d.mkdir(parents=True)
    t = SimpleNamespace(study_dir=d)
    assert pick.held_out_line(t, "run/5", "pkg.g:GAME", tmp_path) is None   # no plan
    (d / "plan.json").write_text("{}", encoding="utf-8")
    ho = pick.held_out_line(t, "run/5", "pkg.g:GAME", tmp_path)
    argv = shlex.split(ho["line"])
    assert argv[:2] == ["python", "-c"]
    code = argv[2]
    compile(code, "<held_out>", "exec")                        # valid Python
    assert "held_out('ladder_x', 'run/5', game='pkg.g:GAME'" in code


def test_rollback_candidates():
    """Before an active episode's onset: the last present checkpoint of an
    earlier cycle; a significant downward trend: the rolling-median peak."""
    index = {s: {"present": True, "cycle": c} for s, c in
             ((1000, 1), (2000, 2), (3000, 3), (4000, 4), (5000, 5), (6000, 6))}
    index[4000]["present"] = False
    elo = {1000: 100.0, 2000: 300.0, 3000: 320.0, 4000: 250.0, 5000: 120.0, 6000: 40.0}
    ents = [{"id": f"x/{s}", "run": "x", "step": s, "elo": e, "lo": e - 30, "hi": e + 30,
             "games": 60, "bound": None} for s, e in elo.items()]
    rows = pick.rank_rows(ents, "x", index, [])
    eps = [SimpleNamespace(state="NEW", onset_cycle=5, alarm="value_bss_low"),
           SimpleNamespace(state="CLEARED", onset_cycle=2, alarm="old")]
    rb = pick.rollback(rows, index, eps)
    by = {r["step"]: r for r in rb}
    assert "value_bss_low" in " ".join(by[3000]["reasons"])     # 4000 is pruned
    assert all("old" not in " ".join(r["reasons"]) for r in rb)  # cleared: ignored
    flat = [dict(e, elo=100.0 + (e["step"] % 3)) for e in ents]
    assert pick.rollback(pick.rank_rows(flat, "x", index, []), index, []) == []


def test_pick_registered_and_scales(app):
    from bgrl.dash.views import BUILT, VIEWS
    assert "pick" in BUILT and next(v for v in VIEWS if v.id == "pick").nav
    p = _table(app, "hx_v1_3p")
    assert p["scales"][0]["id"] == "r:hx_v1_3p" and p["scales"][0]["state"] == "none"
    assert p["fit"] is None                                    # the page starts the fit
    with pytest.raises(Exception):
        _table(app, "hx_v1_3p", scale="s:nope")
    # the run-local target is a Studies target too (the page posts studies/fit)
    _found, ts, _err = SV.targets(app)
    assert ts["r:hx_v1_3p"].spec.include == ("mini_c*",)
