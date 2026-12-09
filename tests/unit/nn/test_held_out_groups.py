"""Held-out value bias, BSS against the (num_players, role) base
rate, and reliability bins. Real Goofspiel records at 2 / 3 / 4 players, CPU."""

import dataclasses
import math

import numpy as np
import pytest

from bgrl.core.agents import SeatAssignment, make_agent
from bgrl.core.config import PlayConfig, RunClocks
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.rng import GameSeeds
from bgrl.dash import helptext, keys as K
from bgrl.games.goofspiel import GOOFSPIEL as GM
from bgrl.nn import metrics as M
from bgrl.nn.epoch import run_epoch
from bgrl.nn.learner import Learner, LearnerOptions
from bgrl.nn.model import ModelConfig, build_for_game

KINDS = {"win": "prob", "margin": "real"}
OLD_PROB = ("brier", "bss", "n", "by_decile", "bss_by_decile")
OLD_REAL = ("explained_variance", "n", "by_decile")
ROLED = dataclasses.replace(GM, role_of=lambda spec, seat: "first" if seat == 0 else "rest")


def _records(per_n=12):
    a = make_agent(GM, "m/0")
    gens = []
    for i in range(3 * per_n):
        n = 2 + i % 3
        gens.append(play_game(GM, {"num_players": n, "n_cards": 4}, f"{n}p",
                              GameSeeds.for_game("ho", 0, i), SeatAssignment.mirror(a, n),
                              PlayConfig(), bootstrap_model="m/0", game_idx=i, generator="m/0"))
    return run_sync(gens, uniform_forward_for(GM))


def _rows(recs, forecast, stream="win", roles=False):
    """held_out() inputs: forecast(n, y) -> v per row."""
    acc, games = [], []
    for r in recs:
        n = r["meta"]["num_players"]
        seat = np.asarray(r["steps"]["player"], np.int64)
        y = np.asarray(r["returns"][stream], np.float64)[seat]
        acc.append((forecast(n, y), y, np.linspace(0, 0.99, y.size)))
        games.append((n, ROLED.roles(r["meta"]["spec"]) if roles else None, seat))
    return {stream: acc}, games


def test_base_rate_forecast_has_no_stratified_skill():
    """v = 1/N knows nothing but the table size: pooled BSS > 0, stratified 0."""
    recs = _records()
    acc, games = _rows(recs, lambda n, y: np.full(y.size, 1.0 / n))
    h = M.held_out(acc, KINDS, games)["win"]
    assert h["bss"] > 0.01
    assert h["bss_stratified"] == pytest.approx(0.0, abs=1e-6)
    assert h["bias_by_n"] == {k: pytest.approx(0.0, abs=1e-6) for k in ("2", "3", "4")}
    assert h["groups_skipped"] == 0 and "bias_by_role" not in h
    # real skill on top of the base rate counts in both
    acc, games = _rows(recs, lambda n, y: 0.5 / n + 0.5 * y)
    h = M.held_out(acc, KINDS, games)["win"]
    assert h["bss_stratified"] == pytest.approx(0.75) and h["bss"] > h["bss_stratified"]


def test_constant_offset_is_bias_not_variance():
    recs = _records(4)
    out = []
    for off in (0.0, 0.3):
        acc, games = _rows(recs, lambda n, y: 0.5 * y + off, stream="margin")
        out.append(M.held_out(acc, KINDS, games)["margin"])
    assert out[0]["explained_variance"] == pytest.approx(out[1]["explained_variance"])
    assert out[1]["bias"] - out[0]["bias"] == pytest.approx(0.3)
    assert out[1]["bias"] != pytest.approx(0.0)
    assert "calibration" not in out[0] and "bss_stratified" not in out[0]      # prob only


def test_old_keys_do_not_depend_on_the_groups():
    recs = _records(4)
    for stream, old in (("win", OLD_PROB), ("margin", OLD_REAL)):
        acc, games = _rows(recs, lambda n, y: 0.3 + 0.2 * y, stream=stream, roles=True)
        a, b = M.held_out(acc, KINDS)[stream], M.held_out(acc, KINDS, games)[stream]
        assert "bias" in a and not {"bias_by_n", "bss_stratified", "groups_skipped"} & set(a)
        assert list(b)[:len(old)] == list(old)
        for k in a:
            np.testing.assert_equal(a[k], b[k])
    assert M.held_out({"win": []}, KINDS, []) == {}


def test_groups_by_role_and_skipped_hand_values():
    # two 2-seat games (roles a, b) and one 3-seat game (all role a)
    games = [(2, ["a", "b"], [0, 1]), (2, ["a", "b"], [0, 1, 1]), (3, ["a"] * 3, [2, 0])]
    v = [np.array([0.6, 0.4]), np.array([0.6, 0.4, 0.2]), np.array([0.9, 0.1])]
    y = [np.array([1.0, 0.0]), np.array([0.0, 1.0, 1.0]), np.array([1.0, 0.0])]
    acc = {"win": [(a, b, np.zeros(a.size)) for a, b in zip(v, y)]}
    h = M.held_out(acc, {"win": "prob"}, games)["win"]
    assert h["groups_skipped"] == 1                          # (3, a): one game
    assert h["bias_by_n"] == {"2": pytest.approx((-.4 + .4 + .6 - .6 - .8) / 5)}
    # role a is seen in 3 games, so all its rows count (the 3-seat ones too)
    assert h["bias_by_role"] == {"a": pytest.approx((-.4 + .6 - .1 + .1) / 4),
                                 "b": pytest.approx((.4 - .6 - .8) / 3)}
    # (2, a): y 1, 0 -> mean 1/2; (2, b): y 0, 1, 1 -> mean 2/3
    sse = .16 + .16 + .36 + .36 + .64
    assert h["bss_stratified"] == pytest.approx(1 - sse / (0.5 + 2 / 3))
    # no group with two games: no score, not an error
    h1 = M.held_out({"win": acc["win"][2:]}, {"win": "prob"}, games[2:])["win"]
    assert math.isnan(h1["bss_stratified"]) and h1["bias_by_n"] == {}
    assert h1["groups_skipped"] == 1


def test_calibration_bins_and_dashboard_keys():
    v = np.array([0.0, 0.05, 0.1, 0.55, 1.0])
    y = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    ev = {"win": M.held_out({"win": [(v, y, v), ([], [], [])]}, {"win": "prob"},
                            [(2, None, [0] * 5), (2, None, [])])["win"]}
    cal = ev["win"]["calibration"]
    assert cal["n"] == [2, 1, 0, 0, 0, 1, 0, 0, 0, 1]
    assert cal["v"][0] == pytest.approx(0.025) and cal["y"][0] == 0.5 and cal["v"][9] == 1.0
    assert math.isnan(cal["v"][2]) and math.isnan(cal["y"][2])
    ev["win"]["bias_by_n"] = {"2": 0.1, "3": -0.1}
    ev["win"].update(bias_by_role={"first": 0.2}, bss_stratified=0.1)
    trip = K.normalise({"held_out": ev})
    got = {k: {d for kk, d, _ in trip if kk == k} for k, _d, _v in trip}
    assert got["held_out.win.calibration.v"] == {(("bin", b),) for b in "0159"}
    assert len(got["held_out.win.calibration.n"]) == 10
    assert got["held_out.win.bias"] == {()}
    assert got["held_out.win.bias_by_n"] == {(("num_players", "2"),), (("num_players", "3"),)}
    assert got["held_out.win.bias_by_role"] == {(("role", "first"),)}
    for m in ("bias", "bias_by_n", "bias_by_role", "bss_stratified", "groups_skipped",
              "calibration.v", "calibration.y", "calibration.n"):
        assert f"held_out.win.{m}" in got
        t = K.help_of(f"held_out.score.{m}")                 # any stream name has real help
        assert t and not helptext.is_generic(t), m


def test_run_epoch_groups_mixed_tables():
    recs = {(0, i): r for i, r in enumerate(_records(4))}
    L = Learner(lambda: build_for_game(GM, ModelConfig(dim=16, blocks=1, heads=2)),
                GM.encoder.schema, GM.encoder.actions, GM.streams, LearnerOptions(lr=1e-3))

    class Cfg:
        steps_per_epoch, batch_size, cap, value_rows_per_seat_game = 2, 8, 16, 2
        probe_rows, probe_every, lr = 8, 0, 1e-3
    L.cfg = Cfg()
    for game, roles in ((ROLED, {"first", "rest"}), (GM, None), (None, None)):
        res = run_epoch(L, recs, L.cfg, np.random.default_rng(0), RunClocks(), game=game)
        for s in KINDS:
            h = res.held_out[s]
            assert set(h["bias_by_n"]) <= {"2", "3", "4"} and len(h["bias_by_n"]) >= 2
            assert set(h["bias_by_role"]) == roles if roles else "bias_by_role" not in h
        h = res.held_out["win"]
        assert sum(h["calibration"]["n"]) == h["n"] and math.isfinite(h["bss_stratified"])
