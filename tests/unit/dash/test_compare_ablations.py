"""Compare for ablations: unfitted studies that hold both runs are counted
(with a Fit action), the context-test q reaches the H2H cell, the match
command lists every table composition (Pick's generator), the matched-budget
table shows a 5-cycle median + IQR, the value at B and best so far at B, and
the verdict is one runs x runs matrix."""

import json
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from bgrl.dash import facets as F
from bgrl.dash import fitworker, panels, studies, views
from bgrl.dash.figures import base
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashApp
from bgrl.dash.store import Store
from bgrl.dash.views import compare as C
from bgrl.dash.views import pick
from bgrl.eval.cli import _parser
from bgrl.eval.ledger import LEDGER_NAME, make_row

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash"
RUNS = FIX / "runs"
NOW = 1795400000.0
A, B = "hx_v1_3p/102000", "hx_ts_mixaug/220000"


def _row(i, seats, ranks, study):
    win = [1.0 if r == min(ranks) else 0.0 for r in ranks]
    return make_row(study=study, game="toy.g:GAME", game_idx=i, cell=0,
                    slots=[{"seat": s, "entrant": e} for s, e in enumerate(seats)],
                    returns={"win": win}, finished=True,
                    rank_key=[[float(-r)] for r in ranks], seed_key=[i], moves_hash=f"m{i}",
                    turns=30, decisions=90, game_in_cell=i)


def _study(root: Path, name: str, *, plan: bool) -> Path:
    """A 3p study seating A and B with bot:x or bot:y as the third player.
    A beats B 80% of the time next to bot:x and 20% next to bot:y: a planted
    table-mix (context) effect."""
    d = root / name
    d.mkdir(parents=True)
    rows = []
    for i in range(80):
        third = "bot:x" if i < 40 else "bot:y"
        a_wins = (i % 5 != 0) if i < 40 else (i % 5 == 0)
        ranks = [0, 1, 2] if a_wins else [1, 0, 2]
        rows.append(_row(i, [A, B, third], ranks, name))
    with open(d / LEDGER_NAME, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    if plan:
        (d / "plan.json").write_text(json.dumps({"study": name, "entrants": [
            "bot:x", "bot:y", A, B]}), encoding="utf-8")
    return d


@pytest.fixture()
def app(tmp_path, monkeypatch):
    views.load_all()
    monkeypatch.setitem(studies.DEFAULT_OPTIONS, "n_boot", 20)
    a = DashApp(RUNS, resolve_scope("hexrailway"),
                store=Store(RUNS, "hexrailway", override=tmp_path / "store"), clock=lambda: NOW)
    root = tmp_path / "trees" / "tk"
    _study(root, "tk20_t1", plan=True)
    _study(root, "tk20_t4", plan=False)          # no plan.json: the ledger head is read
    (root / "solo").mkdir()
    (root / "solo" / "plan.json").write_text(json.dumps({"entrants": ["bot:x", A]}), "utf-8")
    (root / "solo" / LEDGER_NAME).write_text("", "utf-8")
    a.settings["eval_roots"] = [str(root)]
    return a


H2H = {"cls": F.H2H, "reason": "same module", "shared_ns": [3]}
RUN_A, RUN_B = "hx_v1_3p", "hx_ts_mixaug"


def test_unfitted_h2h_counted(app):
    """Studies in an eval root that seat checkpoints of both runs but
    have no fit are counted ('2 unfitted studies contain both') with the
    ids the Fit button starts; once fitted they become H2H evidence, and the
    context test q reaches the matrix cell."""
    runs = [RUN_A, RUN_B]
    ev, un = C.h2h_evidence(app, runs)
    assert ev == []
    assert sorted(u["label"].split("/")[-1] for u in un) == ["tk20_t1", "tk20_t4"]
    assert all(u["state"] == "none" and not u["pool"] for u in un)
    v = C.verdict((RUN_A, RUN_B), H2H, ev, {}, un)
    assert v["unfitted"]["text"] == "2 unfitted studies contain both"
    assert sorted(v["unfitted"]["fit_ids"]) == sorted(u["id"] for u in un)
    assert v["empty"]["why"] == "2 unfitted studies contain both"
    assert v["cell"]["unfitted"]["fit_ids"] == v["unfitted"]["fit_ids"]
    assert v["cell"]["glyph"] == C.GLYPH[F.H2H]
    # Fit = the Studies background fit; run one in-process
    tid = v["unfitted"]["fit_ids"][0]
    t = studies.targets(app)[1][tid]
    key = studies.fit_key(t)
    js = fitworker.start(app.store, t, key, spawn=False)
    assert js["state"] in ("queued", "running")
    assert fitworker.run_job(fitworker.fit_dir(app.store, key) / "job.json") == 0
    ev, un = C.h2h_evidence(app, runs)
    assert [e["id"] for e in ev] == [tid] and len(un) == 1
    v = C.verdict((RUN_A, RUN_B), H2H, ev, {}, un)
    assert v["unfitted"]["text"] == "1 unfitted study contains both"
    (s,) = v["studies"]
    assert s["context"] is not None and s["context"]["heterogeneous"]
    assert "depends on the third player" in s["context"]["text"]
    cell = v["cell"]
    assert cell["head"]["kind"] == "elo" and "latest median, 3p" in cell["head"]["basis"]
    assert not cell["head"]["sig"]                    # A beats B in half the games overall
    assert cell["context"]["q"] < studies.FDR_Q
    # the plan read is cached and never needs a fit
    assert C.study_runs(t.study_dir) == frozenset({RUN_A, RUN_B})
    assert C.entrant_run("bot:x") is None and C.entrant_run("r/latest") == "r"


def test_match_command_all_compositions():
    """3p, two runs -> A A B and A B B, each a valid bgrl-eval match, each
    2:1 context named; Pick's generator is the one Compare uses."""
    m = C.match_command("ra", "rb", 3)
    seats = []
    for line in m["lines"]:
        args = _parser().parse_args(shlex.split(line)[1:])
        assert args.cmd == "match" and args.study.startswith("cmp_")
        seats.append(args.entrants)
    assert seats == [["ra/latest", "ra/latest", "rb/latest"],
                     ["ra/latest", "rb/latest", "rb/latest"]]
    assert m["contexts"] == ["2 × ra/latest + 1 × rb/latest (2:1 context)",
                             "1 × ra/latest + 2 × rb/latest (1:2 context)"]
    # 2p: one composition, no 2:1 context; 4p: A A A B, A A B B, A B B B
    assert len(C.match_command("ra", "rb", 2)["lines"]) == 1
    assert C.match_command("ra", "rb", 2)["contexts"] == []
    assert len(C.match_command("ra", "rb", 4)["lines"]) == 3
    # Pick's distinct-checkpoint mode of the same generator
    assert pick.compositions(["a", "b", "c"], 2)[0] == [["a", "b"], ["a", "c"], ["b", "c"]]
    assert pick.compositions(["a", "b"], 3, filler="bot:x") == (
        [["a", "b", "bot:x"]], ["1 seat(s) filled with bot:x"])
    assert pick.arrangements(["a", "a", "b"]) == 3 and pick.arrangements(["a", "b", "c"]) == 6


def _view(steps, resolved, parent_run=None, fork_step=None):
    cyc = {"cycle": list(range(len(steps))), "step": list(steps),
           "resolved_frac": list(resolved)}
    meta = SimpleNamespace(config={}, parent=None, parent_run=parent_run, fork_step=fork_step,
                           module="m:G", doc="")
    return SimpleNamespace(tables={"cycles": cyc, "keys": {}}, meta=meta, episodes=[],
                           strength={})


def test_matched_budget_spread_and_best_so_far():
    """Each cell: the 5-cycle median at B with its IQR, the single value at
    B and best so far at B (max of the rolling median up to B)."""
    steps = [1000 * i for i in range(1, 11)]
    rise_fall = [0.1, 0.3, 0.5, 0.7, 0.9, 0.7, 0.5, 0.3, 0.1, 0.1]
    a, b = _view(steps, rise_fall), _view(steps, [0.5] * 10)
    ul = [{"id": "a", "label": "a", "runs": ["a"]}, {"id": "b", "label": "b", "runs": ["b"]}]
    m = C.matched_table({"a": a, "b": b}, ul, "step")
    assert m["window"] == 5 and m["at"] == 10000 and m["collapsed"] == {}
    row = next(r for r in m["rows"] if r["metric"] == "resolved %")
    ca, cb = row["cells"]
    assert ca["at_v"] == pytest.approx(0.3)            # median of 0.7 0.5 0.3 0.1 0.1
    assert ca["spread"] == "IQR 10.0%–50.0%"           # a spread, never written like a CI
    assert ca["value_v"] == pytest.approx(0.1)         # the single cycle at B
    assert ca["best_v"] == pytest.approx(0.7)          # peak of the rolling median
    assert cb["delta"] == "+20.0%"
    # direct: at_budget, and a budget inside the run
    r = C.at_budget([(c, 0, v) for c, v in enumerate(rise_fall)],
                    C.budget_map(a, "step"), 5000)
    assert r["med"] == pytest.approx(0.5) and r["best"] == pytest.approx(0.5)
    assert r["value"] == pytest.approx(0.9) and r["n"] == 5
    # series whose points carry extras (cycle, x, value, lo, hi) read the same
    r4 = C.at_budget([(c, 0, v, v - 0.1, v + 0.1) for c, v in enumerate(rise_fall)],
                     C.budget_map(a, "step"), 5000)
    assert r4 == r
    # a seed group shows the range across its seeds instead of one IQR
    g = [{"id": "g", "label": "g", "runs": ["a", "b"]}]
    m = C.matched_table({"a": a, "b": b}, g, "step")
    row = next(r for r in m["rows"] if r["metric"] == "resolved %")
    assert row["cells"][0]["spread"] == "seeds 30.0%–50.0%"
    # a fork whose B falls in its parent's prefix: one line, no dash columns
    kid = _view([12000, 13000], [0.2, 0.2], parent_run="a", fork_step=11000)
    m = C.matched_table({"a": a, "kid": kid},
                        [ul[0], {"id": "kid", "label": "kid", "runs": ["kid"]}], "step")
    assert m["collapsed"] == {"kid": "fork: steps before 11k are a's (the parent's); "
                                     "latest values only"}


def _page(app, runs, **params):
    vs = app.refresh_many(runs)
    ctx = panels.PanelCtx(app, runs, vs, params, base.run_styles(runs, runs))
    return views.PAYLOADS[("compare", "page")](ctx)


def test_matrix_payload_fixture(app):
    """The page carries the matrix: one cell per pair with the class glyph
    and the headline delta; the legend says what bold means; the unfitted
    studies are listed (the fixture pair is ANCHOR: no H2H count)."""
    p = _page(app, [RUN_A, RUN_B])
    (v,) = p["verdict"]
    cell = v["cell"]
    assert cell["cls"] == "ANCHOR" and cell["glyph"] == "◇"
    assert cell["head"]["kind"] == "score" and "learner among bots" in cell["head"]["basis"] \
        or "vs bot:" in cell["head"]["basis"]
    assert "unfitted" not in cell                     # ANCHOR pairs cannot play each other
    assert p["matrix"]["runs"] == [RUN_A, RUN_B] and "bold" in p["matrix"]["bold"]
    assert {c["cls"] for c in p["matrix"]["legend"]} == {"H2H", "ANCHOR", "NONE", "REPLICATE"}
    assert len(p["unfitted"]) == 2                   # listed for the page, not for this pair
