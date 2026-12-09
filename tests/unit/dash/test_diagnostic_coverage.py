"""Diagnostic coverage: vs-previous for N > 2 from the mini ledgers, value
health, throughput, the framework's default panels and the "compute every
4th checkpoint" stride. Synthetic events / ledgers; CPU only."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bgrl.dash import cli, jobs, keys as K, scales
from bgrl.dash import strength as S
from bgrl.dash.figures import base
from bgrl.dash.panels import PanelCtx
from bgrl.dash.scope import resolve_scope
from bgrl.dash.server import DashCore
from bgrl.dash.store import STORE_ENV, Store
from bgrl.dash.tables import TableBuilder
from bgrl.dash.views import health as H
from bgrl.eval.stats import wilson
from bgrl.play.httpcore import Ctx, HttpError
from bgrl.runtime.report import CycleFold
from support.fixture_copy import copy_fixture

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"
NOW = 1795400000.0
CFG = {"selfplay.specs.0.family": "3p", "selfplay.specs.0.params.num_players": 3,
       "selfplay.specs.1.family": "4p", "selfplay.specs.1.params.num_players": 4}


# ---- helpers ---------------------------------------------------------------------------------
def _view(events, config=CFG, strength=None):
    """A stand-in run view: the tables of the given events, the config."""
    f = CycleFold()
    f.feed(events)
    tb = TableBuilder()
    tb.update(f)
    return SimpleNamespace(tables=tb.tables(f), meta=SimpleNamespace(config=dict(config)),
                           episodes=[], strength=strength, series=None, version=1)


def _round(c, **kw):
    return {"kind": "round", "clocks": {"cycle": c, "step": 1000 * c}, "round": c,
            "ts": 1000.0 + 600.0 * c, **kw}


def _epoch(c, **kw):
    return {"kind": "epoch", "cycle": c, "round": c, "step": 1000 * c + 500,
            "ts": 1300.0 + 600.0 * c, **kw}


def _ctx(views):
    runs = list(views)
    return PanelCtx(None, runs, views, {}, base.run_styles(runs, runs))


def _game(n, newest, other, g, newest_wins):
    """One mini-ledger game: `newest` holds seats 0..n-2, `other` the last."""
    win = [0.0] * n
    win[0 if newest_wins else n - 1] = 1.0
    return {"num_players": n, "cell": 0, "game_in_cell": g, "finished": True,
            "composition": {newest: n - 1, other: 1},
            "slots": [{"seat": s, "entrant": newest} for s in range(n - 1)] +
                     [{"seat": n - 1, "entrant": other}],
            "returns": {"win": win}}


# ---- vs-prev ------------------------------------------------------------------------------------
def test_vs_prev_anchor_from_mini(tmp_path):
    """Mini ledgers with a {newest: N-1, previous: 1} cell give one vs-prev
    series per N > 2 (fair share, 1.0 = as strong), apart from the bot
    anchors; a 2-seat run's prev cells are ignored (its eval event logs
    vs_prev, which stays as logged)."""
    run = tmp_path / "r"
    for k, cyc in enumerate((10, 11, 12, 13)):
        newest, prev = f"r/{2000 * (k + 2)}", f"r/{2000 * (k + 1)}"
        rows = []
        for g in range(30):
            # 3p: the newest's 2 seats win 2/3 of the deals (fair); 4p: it loses
            # every deal to prev
            rows.append(_game(3, newest, prev, g, g % 3 != 0))
            rows.append(_game(4, newest, prev, g, False))
            rows.append(_game(3, newest, "bot:b", g, g % 2 == 0))
            rows.append(_game(2, newest, prev, g, True))           # 2 seats: not here
        # an older own checkpoint in the same study is not "the previous one"
        rows += [_game(3, newest, "r/0", g, True) for g in range(10)]
        d = run / "eval" / f"mini_c{cyc:04d}"
        d.mkdir(parents=True)
        (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    cache = S.StrengthCache(tmp_path / "strength.json")
    cache.update(run, "r", [f"mini_c{c:04d}" for c in (10, 11, 12, 13)])
    one = cache.studies["mini_c0010"]
    prevs = [a for a in one if a["design"] == scales.PREV_DESIGN]
    assert sorted(a["n"] for a in prevs) == [3, 4]                 # no 2-seat entry
    assert all(a["anchor"] == "prev" and a["prev"] == "r/2000" for a in prevs)
    # the fold's 2-seat vs_prev (eval.mini, as logged) is unchanged
    f = CycleFold()
    f.feed([{"kind": "event", "name": "eval", "study": "mini", "cycle": 13,
             "latest": "r/10000", "ratings": {}, "vs_prev": {"score": 0.6, "score_lo": 0.5,
                                                             "score_hi": 0.7, "n": 40}}])
    out = S.strength("r", f, config={}, studies=cache.studies)
    assert out["vs_prev"] == [{"cycle": 13, "step": 10000, "score": 0.6, "lo": 0.5, "hi": 0.7,
                               "n": 40}]
    vp = out["vs_prev_n"]
    assert set(vp) == {scales.vs_prev(3), scales.vs_prev(4)}
    assert not any(a.get("design") == scales.PREV_DESIGN for a in out["anchors"].values())
    s3, s4 = vp[scales.vs_prev(3)], vp[scales.vs_prev(4)]
    assert [p["cycle"] for p in s3["points"]] == [10, 11, 12, 13]
    assert all(abs(p["score"] - 1.0) < 1e-9 and p["n_games"] == 30 for p in s3["points"])
    assert s3["ceiling"] == pytest.approx(1.5) and not s3["streak"]["flagged"]
    # 4p: the newest lost every game to its predecessor 4 evals running -> flagged
    assert all(p["score"] == 0.0 and p["hi"] < 1 for p in s4["points"])
    assert s4["streak"] == {"streak": 4, "flagged": True, "since_step": 4000, "longest": 4,
                            "min_len": 3}
    # the Health Policy area: one sub-panel per N, its title carries the flag,
    # and the area turns amber
    v = SimpleNamespace(tables={}, meta=SimpleNamespace(config={}), episodes=[],
                        strength=out, series=None)
    subs = H._vs_prev_subs(_ctx({"r": v}))
    assert [s.scale for s in subs] == [scales.vs_prev(3), scales.vs_prev(4)]
    assert "below 1 for 4 evals" in subs[1].title and "below" not in subs[0].title
    pts = subs[1].series(v, "step")[""]
    assert pts[0][5] == 30                                         # games for the hover
    assert H._policy_status(v)["level"] == "warn"


def test_below_streak_rules():
    mk = lambda his: [{"step": i, "hi": h} for i, h in enumerate(his)]   # noqa: E731
    assert S.below_streak(mk([0.9, 0.9]))["flagged"] is False          # 2 < 3
    st = S.below_streak(mk([0.9, 0.9, 1.1, 0.9, 0.8, 0.95]))
    assert (st["streak"], st["flagged"], st["since_step"], st["longest"]) == (3, True, 3, 3)
    assert S.below_streak(mk([0.9, 0.9, 0.9, None]))["streak"] == 0    # no CI breaks the run
    assert S.below_streak([])["streak"] == 0


# ---- value health ---------------------------------------------------------------------------
def test_bss_decile_lines():
    """The bss_by_decile list becomes one key with a decile dimension, drawn
    as early (deciles 1-3) and late (8-10) lines."""
    dec = [-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, None]
    trip = K.normalise({"held_out": {"win": {"bss": 0.3, "bss_by_decile": dec,
                                             "by_decile": [0.1] * 10}}})
    keys = {k for k, _d, _v in trip}
    assert keys == {"held_out.win.bss", "held_out.win.bss_by_decile"}   # by_decile: no key
    rows = [(d, v) for k, d, v in trip if k == "held_out.win.bss_by_decile"]
    assert len(rows) == 9 and rows[0] == ((("decile", "0"),), -0.1)     # None skipped
    v = _view([_round(1, games=10), _epoch(1, held_out={"win": {"bss": 0.3,
                                                                "bss_by_decile": dec}}),
               _round(2, games=10), _epoch(2, held_out={"win": {"bss": 0.4,
                                                                "bss_by_decile": [0.2] * 10}})])
    lines = H._bss_phase(v, "step")
    assert set(lines) == {"early", "late"}
    assert lines["early"][0][2] == pytest.approx(0.0) and lines["late"][0][2] == pytest.approx(0.65)
    assert lines["late"][1][2] == pytest.approx(0.2)
    # the value bias is not logged here: a note, not a chart
    ctx = _ctx({"r": v})
    notes = H.cell_notes(ctx, "value")
    assert any(n.startswith("Value bias") for n in notes)
    fig = H.reliability_figure(ctx)
    assert fig["meta"]["empty"]["why"] == "no reliability bins logged"
    # when logged (calibration {v, y, n} per bin), the latest epoch is drawn
    cal = {"v": [0.05, 0.5, 0.95], "y": [0.1, 0.45, 0.9], "n": [100, 50, 80]}
    v2 = _view([_round(1, games=10), _epoch(1, held_out={"win": {"calibration": cal}})])
    c = H.calibration(v2)
    assert c["win"]["v"] == cal["v"] and c["win"]["n"] == cal["n"]
    fig2 = H.reliability_figure(_ctx({"r": v2}))
    assert fig2["data"][0]["y"] == cal["y"] and not fig2["meta"].get("empty")


def test_value_mix_note():
    a = _view([_round(1, games=10)], config=CFG)
    b = _view([_round(1, games=10)], config={"selfplay.specs.0.family": "3p",
                                             "selfplay.specs.0.params.num_players": 3})
    assert H.value_mix_note(_ctx({"a": a, "b": a})) is None
    note = H.value_mix_note(_ctx({"a": a, "b": b}))
    assert note.startswith("Not comparable across data distributions")
    assert "a: 3p, 4p" in note and "b: 3p" in note
    assert note in H.cell_notes(_ctx({"a": a, "b": b}), "value")
    # weights count: the same families at other weights are another mix
    c = _view([_round(1, games=10)], config={**CFG, "selfplay.specs.1.weight": 3})
    assert H.value_mix_note(_ctx({"a": a, "c": c})) is not None


# ---- throughput -----------------------------------------------------------------------------
def test_batch_fill_series():
    trip = K.normalise({"perf": {"server": {"fill": {"64": 10, "512": 30}, "items": 9000,
                                            "forwards": 40}}})
    assert ("perf.server.fill", (("bucket", "512"),), 30.0) in trip
    v = _view([_round(1, games=10, perf={"server": {"fill": {"64": 10, "512": 30},
                                                    "items": 9000, "forwards": 40}}),
               _round(2, games=10, perf={"server": {"fill": {"128": 4}}})])
    pts = H.batch_fill(v, "cycle")[""]
    assert pts == [(1, 1, 225.0)]                       # items / forwards, exact
    v2 = _view([_round(1, games=10, perf={"server": {"fill": {"64": 10, "512": 30}}})])
    assert H.batch_fill(v2, "cycle")[""] == [(1, 1, (64 * 10 + 512 * 30) / 40)]
    # games / min per cycle wall (between epoch ends) beside per round minute,
    # and the stage split self-play / train / other
    ev = []
    for c in (1, 2, 3):
        ev += [_round(c, games=60, minutes=3.0), _epoch(c, timing={"train_s": 240.0,
                                                                  "plan_s": 60.0})]
    v3 = _view(ev)
    g = H._games_per_min(v3, "cycle")
    assert g["per round minute"][0][2] == 20.0
    assert [p[0] for p in g["per cycle wall minute"]] == [2, 3]
    assert g["per cycle wall minute"][0][2] == pytest.approx(6.0)      # 60 games / 10 min
    st = H.stage_seconds(v3)
    assert st[2] == {"self-play": 180.0, "train": 300.0, "other": 120.0, "wall": 600.0}
    fig = H.stage_figure(_ctx({"r": v3}))
    assert [t["name"] for t in fig["data"]] == ["self-play", "train", "other"]
    assert fig["layout"]["barmode"] == "stack"
    # a resume inside a cycle: no wall time for it
    v4 = _view(ev + [{"kind": "event", "name": "resume", "cycle": 3, "ts": 2900.0}])
    assert set(H.cycle_wall_s(v4)) == {2}


def _cycle_time(c, eval_s, dash_s):
    return {"kind": "event", "name": "cycle_time", "cycle": c, "eval_s": eval_s,
            "dash_s": dash_s, "ts": 1400.0 + 600.0 * c}


def test_stage_seconds_with_cycle_time():
    """'other' splits into eval, dash and the rest. A bar spans
    epoch end to epoch end, so cycle c holds the stages after epoch c - 1."""
    ev = []
    for c in (1, 2, 3, 4):
        ev += [_round(c, games=60, minutes=3.0), _epoch(c, timing={"train_s": 300.0})]
        if c > 1:                                                  # cycle 1: not logged
            ev.append(_cycle_time(c, 50.0, 20.0 if c == 2 else None))
    v = _view(ev)
    st = H.stage_seconds(v)
    assert st[2] == {"self-play": 180.0, "train": 300.0, "other": 120.0, "wall": 600.0}
    assert st[3] == {"self-play": 180.0, "train": 300.0, "eval": 50.0, "dash": 20.0,
                     "other": 50.0, "wall": 600.0}
    assert (st[4]["eval"], st[4]["dash"], st[4]["other"]) == (50.0, 0.0, 70.0)
    ctx = _ctx({"r": v})
    fig = H.stage_figure(ctx)
    assert [t["name"] for t in fig["data"]] == ["self-play", "train", "eval", "dash", "other"]
    assert H.NOT_LOGGED["stages"] in H.cell_notes(ctx, "system")   # cycle 2 has no split
    # not a lifecycle event: the events table (lane, run page) never lists it
    assert "cycle_time" not in v.tables["events"]["name"]
    # every cycle logged, both stages off: no empty eval / dash bars, no note
    v2 = _view([e for e in ev if e.get("name") != "cycle_time"]
               + [_cycle_time(c, None, None) for c in (1, 2, 3, 4)])
    ctx2 = _ctx({"r": v2})
    assert [t["name"] for t in H.stage_figure(ctx2)["data"]] == ["self-play", "train", "other"]
    assert H.NOT_LOGGED["stages"] not in H.cell_notes(ctx2, "system")
    # a rollback drops the discarded cycles' times
    v3 = _view(ev + [{"kind": "event", "name": "rollback", "to_cycle": 3, "ts": 9000.0}])
    assert v3.tables["stages"]["cycle"] == [2]


# ---- default panels ---------------------------------------------------------------------------
def test_tie_and_length_defaults():
    fam = {"3p": {"games": 30, "median_len": 100.0, "resolved": 1.0},
           "4p": {"games": 10, "median_len": 140.0, "resolved": 1.0}}
    v = _view([_round(1, games=40, per_family=fam)])
    assert H.game_length(v, "cycle") == {"3p": [(1, 1, 100.0)], "4p": [(1, 1, 140.0)]}
    # not logged: no chart, one note each
    assert H.tie_share(v, "cycle") == {} and H.length_spread(v, "cycle") == {}
    notes = H.cell_notes(_ctx({"r": v}), "data")
    assert any(n.startswith("Tie share per N: not logged") for n in notes)
    assert any(n.startswith("Game length p90 / p10") for n in notes)
    # logged: drawn per N (families of one size merged, games-weighted)
    cfg = {**CFG, "selfplay.specs.2.family": "3p_aug", "selfplay.specs.2.params.num_players": 3}
    fam2 = {"3p": {"games": 30, "tie_frac": 0.1, "p10_len": 50.0, "p90_len": 150.0},
            "3p_aug": {"games": 10, "tie_frac": 0.3, "p10_len": 50.0, "p90_len": 100.0}}
    v2 = _view([_round(1, games=40, per_family=fam2)], config=cfg)
    assert H.tie_share(v2, "cycle")["3p"][0][2] == pytest.approx(0.15)
    assert H.length_spread(v2, "cycle")["3p"][0][2] == pytest.approx(2.75)
    assert not any(n.startswith("Tie share") for n in H.cell_notes(_ctx({"r": v2}), "data"))


def test_seat_share_wilson_band():
    """A declared per_seat_share key: share x N with the Wilson interval
    over the size's games, the games in the hover; dots + rolling median,
    one sub-panel per N."""
    fam = {"3p": {"games": 90}, "4p": {"games": 40}}
    diag = {"by_family": {"3p": {"first_seat_win": 0.4}, "4p": {"first_seat_win": 0.25}}}
    v = _view([_round(c, games=130, per_family=fam, game_diag=diag) for c in (1, 2, 3)])
    cat = v.tables["keys"]
    i = cat["key"].index("game_diag.first_seat_win")
    cat["scale"][i] = "per_seat_share"
    ss = H.seat_share(v, "cycle")
    c, x, val, lo, hi, n = ss["3p"][0]
    wl, wh = wilson(0.4, 90)
    assert (val, n) == (pytest.approx(1.2), 90)
    assert (lo, hi) == (pytest.approx(3 * wl), pytest.approx(3 * wh))
    assert ss["4p"][0][2] == pytest.approx(1.0) and ss["4p"][0][5] == 40
    ctx = _ctx({"r": v})
    fig = H.cell_figure(ctx, "data")
    titles = [a["text"] for a in fig["layout"]["annotations"] if a.get("name") == "panel-title"]
    assert sum("seat share × N" in t for t in titles) == 2           # one panel per N
    dots = [t for t in fig["data"] if t["meta"]["role"] == "dots"
            and t.get("customdata") and "games" in str(t["customdata"])]
    assert dots and any(" · 90 games" in row[2] for row in dots[0]["customdata"])
    assert "%{customdata[2]}" in dots[0]["hovertemplate"]
    assert {t["meta"]["role"] for t in fig["data"]} >= {"dots", "median"}


# ---- stride -----------------------------------------------------------------------------------
class _Echo:
    name = "echo"

    def __init__(self):
        self.calls = []

    def inputs(self, meta, store=None):
        return jobs.InputsSpec(set_hash="s1")

    def run(self, ckpt, inputs, guard):
        self.calls.append(ckpt.step)
        return {"ok": 1}, {"x": np.arange(2)}


class _Guard:
    device, threads = "cpu", 4


def test_compute_stride(tmp_path, monkeypatch, capsys):
    run = "hx_v1_3p"
    root = tmp_path / "runs"
    copy_fixture(FIX / run, root / run)
    core = DashCore(root, resolve_scope("hexrailway"),
                    store=Store(root, "hexrailway", override=tmp_path / "store"),
                    clock=lambda: NOW)
    echo = _Echo()
    monkeypatch.setattr(jobs, "JOBS", {"echo": echo})
    idx = {s: None for s in (0, 4000, 6000, 8000, 10000, 22000, 24000, 102000)}
    assert jobs.stride_steps(idx, 4) == [0, 10000]          # from the oldest
    assert jobs.stride_steps(idx, 1) == sorted(idx)
    assert jobs.stride_missing(idx, [0], 4) == 1
    for bad in (0, -1, 1.5, True):
        with pytest.raises(Exception):
            jobs.stride_steps(idx, bad)
    with pytest.raises(Exception):
        jobs.select_steps(idx, [0], 4)
    st = jobs.run_compute(core.store, core.metas()[run], stride=4, guard=_Guard(), out=None)
    assert echo.calls == [0, 10000] and st["done"] == 2
    # the CLI flag; a second run skips what exists
    monkeypatch.setenv(STORE_ENV, str(Path(core.store.root).parent))
    argv = ["compute", run, "--game", "hexrailway", "--runs-root", str(root), "--jobs", "echo",
            "--stride", "2", "--threads", "2"]
    assert cli.main(argv) == 0
    assert echo.calls[2:] == [6000, 24000] and "2 already there" in capsys.readouterr().out
    assert cli.main(argv[:-4] + ["--stride", "2", "--steps", "0"]) == 2
    # the spawned command and the API body
    cmd = jobs.compute_command("hexrailway", run, ["probe"], root, stride=4)
    assert cmd[cmd.index("--stride") + 1] == "4" and "--missing" in cmd
    assert "--stride" not in jobs.compute_command("hexrailway", run, ["probe"], root)
    assert jobs.shell_command("pkg", run, ["probe"], stride=4).endswith("--missing --stride 4")
    calls = []
    core.spawn_compute = lambda cmd, log, threads=4, env_extra=None: calls.append(cmd) or 7
    fn, groups = core.router.match("POST", "/api/compute")
    out = fn(Ctx(core, groups, {}, None, {}), {"run": run, "jobs": ["echo"], "stride": 4})
    assert out["stride"] == 4 and calls[0][calls[0].index("--stride") + 1] == "4"
    jobs.lock_path(core.store).unlink()
    for bad in (0, "4", 2.5):
        with pytest.raises(HttpError):
            fn(Ctx(core, groups, {}, None, {}), {"run": run, "jobs": ["echo"], "stride": bad})
