"""Mini-eval ratings per player count, the N > 2 rank score
behind vs / vs_prev, and the cycle report's per-N lines."""

import json
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from bgrl.eval import mini, ratings, stats
from bgrl.runtime.report import mini_eval_line
from bgrl.runtime.rundir import RunDir

GOLDEN = Path(__file__).resolve().parents[2] / "fixtures" / "mini_eval_2p.json"
GM = NS(outcome="ffa", primary_stream="win")
NEW, OLD, BOT = "r/2", "r/1", "bot:random"


def game(seats, place, *, g=0, rot=0, cell=0, study="mini_c0001", idx=0, **kw):
    """A row whose seats finished in `place` (0 = first; equal = tied)."""
    first = [p == min(place) for p in place]
    return {"v": 1, "game": "synthetic:GAME", "study": study, "cell": cell, "game_in_cell": g,
            "rotation": rot, "game_idx": idx, "num_players": len(seats), "spec_family": "std",
            "duplicate_of": None, "finished": True,
            "composition": {e: list(seats).count(e) for e in seats},
            "slots": [{"seat": i, "entrant": e} for i, e in enumerate(seats)],
            "returns": {"win": [f / sum(first) for f in first]},
            "rank_key": [[-float(p)] for p in place], **kw}


def cell_rows(rng, n, a, b, edge, *, deals=16, cell=0, study="mini_c0001"):
    """The mini-eval's cell {a: n-1, b: 1}: every rotation of each deal;
    finishing order by a per-deal seat luck (shared by the rotations) + noise
    + `edge` for a's seats."""
    out = []
    for g in range(deals):
        luck = rng.normal(size=n)
        for rot in range(n):
            seats = [b if s == rot else a for s in range(n)]
            v = luck + rng.normal(size=n) + np.array([edge if e == a else 0.0 for e in seats])
            out.append(game(seats, list(np.argsort(np.argsort(-v))), g=g, rot=rot, cell=cell,
                            study=study))
    return out


def summarize(tmp_path, studies, cycle=1, latest=NEW, prev=OLD, others=(OLD, BOT), n_boot=20):
    for name, rows in studies.items():
        d = tmp_path / "r" / "eval" / name
        d.mkdir(parents=True)
        rows = [{**r, "game_idx": i} for i, r in enumerate(rows)]
        (d / "results.jsonl").write_text("\n".join(json.dumps(r, default=float) for r in rows)
                                         + "\n", encoding="utf-8")
    cfg = NS(eval=NS(anchors=(BOT,), n_boot=n_boot))
    return mini.summarize(RunDir("r", tmp_path), cfg, GM, cycle, latest, prev, list(others))


# ---- the score -----------------------------------------------------------------------
def test_seat_rank_scores_and_ties():
    q = lambda place: list(stats.seat_rank_scores(game(["x"] * len(place), place)))  # noqa: E731
    assert q([0, 1, 2]) == [1.0, 0.5, 0.0]
    assert q([1, 0, 1]) == [0.25, 1.0, 0.25]                      # second and third shared
    assert q([0, 0, 0, 0]) == [0.5] * 4
    # rank_key orders the seats the primary return leaves tied; without it they tie
    r = game(["x"] * 3, [0, 1, 2])
    assert list(stats.seat_rank_scores({**r, "rank_key": None})) == [1.0, 0.25, 0.25]


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_rank_score_scale_is_the_same_at_every_n(n):
    """0 / 0.5 / 1 = behind / level with / ahead of, at any N and seat split;
    the score is the share of (A seat, B seat) pairs A won."""
    for a_seats in range(1, n):
        seats = ["A"] * a_seats + ["B"] * (n - a_seats)
        one = lambda place: stats.rank_score([game(seats, place)], "A", "B")["score"]  # noqa: E731
        assert one(list(range(n))) == pytest.approx(1.0)
        assert one(list(range(n))[::-1]) == pytest.approx(0.0)
        assert one([0] * n) == 0.5
        every = []
        for place in permutations(range(n)):
            pairs = [place[i] < place[j] for i in range(a_seats) for j in range(a_seats, n)]
            assert one(list(place)) == pytest.approx(np.mean(pairs))
            every.append(one(list(place)))
        assert np.mean(every) == pytest.approx(0.5)               # equal strength


def test_rank_score_known_better_entrant_3p():
    rows = cell_rows(np.random.default_rng(1), 3, NEW, OLD, 1.0)
    r = stats.rank_score(rows, NEW, OLD)
    assert r["n_games"] == 48 and r["n_groups"] == 16 and r["note"] is None
    assert 0.5 < r["lo"] < r["score"] < r["hi"] <= 1.0
    s = stats.rank_score(rows, OLD, NEW)                          # mirrored
    assert s["score"] == pytest.approx(1 - r["score"]) and s["hi"] < 0.5
    assert s["lo"] == pytest.approx(1 - r["hi"])


def test_rank_score_rows_used():
    rows = [game([NEW, NEW, OLD], [0, 1, 2], g=g) for g in range(6)]
    base = stats.rank_score(rows, NEW, OLD)
    skip = [game([NEW, NEW, OLD], [2, 1, 0], g=9, duplicate_of=0),
            game([NEW, BOT, OLD], [2, 1, 0], g=9),                # a third entrant
            game([NEW, NEW, NEW], [2, 1, 0], g=9)]
    assert stats.rank_score(rows + skip, NEW, OLD) == base
    # a truncated game is a tie, as in the ratings and head_to_head
    cut = game([NEW, NEW, OLD], [0, 1, 2], g=7, finished=False)
    assert stats.rank_score([cut], NEW, OLD)["score"] == 0.5
    assert stats.rank_score(rows, NEW, BOT)["score"] is None


def test_rank_interval_is_clustered_by_deal():
    """Copies of a game inside its rotation group add no information; as
    separate deals they would."""
    rng = np.random.default_rng(3)
    once = [game([NEW, NEW, OLD], list(rng.permutation(3)), g=g) for g in range(12)]
    r1 = stats.rank_score(once, NEW, OLD)
    r4 = stats.rank_score([r for r in once for _ in range(4)], NEW, OLD)
    assert r4["n_games"] == 4 * r1["n_games"] and r4["n_groups"] == 12
    assert (r4["lo"], r4["hi"]) == (pytest.approx(r1["lo"]), pytest.approx(r1["hi"]))
    split = [{**r, "cell": k} for r in once for k in range(4)]
    s4 = stats.rank_score(split, NEW, OLD)
    assert s4["hi"] - s4["lo"] < 0.6 * (r1["hi"] - r1["lo"])


@pytest.mark.parametrize("deals", [8, 16])
def test_rank_interval_coverage(deals):
    """Equal entrants: the 95% interval covers 0.5 about 95% of the time,
    also at the default 8 deals per cell."""
    rng = np.random.default_rng(deals)
    hit = 0
    for _ in range(400):
        r = stats.rank_score(cell_rows(rng, 3, NEW, OLD, 0.0, deals=deals), NEW, OLD)
        hit += r["lo"] <= 0.5 <= r["hi"]
    assert 0.92 <= hit / 400 <= 0.98


def test_rank_interval_small_and_flat():
    win = lambda k: [game([NEW, NEW, OLD], [0, 1, 2], g=g) for g in range(k)]  # noqa: E731
    r = stats.rank_score(win(stats.RANK_MIN_GROUPS - 1), NEW, OLD)
    assert r["score"] == 1.0 and r["lo"] is None and r["hi"] is None
    assert r["note"] == "n too small"
    r = stats.rank_score(win(8), NEW, OLD)                        # no spread: Wilson, not [1, 1]
    assert (r["lo"], r["hi"]) == stats.wilson(1.0, 8) and r["note"] is None
    for df, t in ((4, 2.7764), (7, 2.3646), (15, 2.1314), (47, 2.0117)):
        assert stats._t975(df) == pytest.approx(t, rel=3e-3)


# ---- the event -----------------------------------------------------------------------
def _assert_close(new, old, **tol):
    """Same keys; non-numbers (None, strings) equal; numbers within tol.
    pytest.approx refuses None under a relative tolerance."""
    assert set(new) == set(old)
    nums = {k for k, v in old.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    assert {k: new[k] for k in old if k not in nums} == {k: old[k] for k in old if k not in nums}
    assert {k: new[k] for k in nums} == pytest.approx({k: old[k] for k in nums}, **tol)


def test_two_player_event_golden(tmp_path):
    """A 2-seat run: every value of the frozen golden event (made before
    per-player-count ratings) is unchanged, plus kind / by_n / ratings_by_n."""
    d = json.loads(GOLDEN.read_text(encoding="utf-8"))
    old = d["event"]
    ev = summarize(tmp_path, d["ledgers"], latest="r/3", prev="r/2",
                   others=["r/2", BOT, "bot:b"], n_boot=50)
    ev = json.loads(json.dumps(ev))
    assert set(ev) - set(old) == {"ratings_by_n"} and not set(old) - set(ev)
    assert ev["ratings_by_n"] == {"2": ev["ratings"]}
    for k in ("study", "cycle", "latest", "prev", "anchor", "games"):
        assert ev[k] == old[k]
    assert list(ev["ratings"]) == list(old["ratings"])
    for e, r in old["ratings"].items():
        _assert_close(ev["ratings"][e], r, rel=1e-9, abs=1e-9)
    assert list(ev["vs"]) == list(old["vs"]) and ev["vs_prev"] == ev["vs"]["r/2"]
    for e, v in old["vs"].items():
        new = ev["vs"][e]
        assert set(new) - set(v) == {"kind", "by_n"} and new["kind"] == "head_to_head"
        _assert_close({k: new[k] for k in v}, v, rel=1e-12)
        assert new["by_n"] == {"2": {k: x for k, x in new.items() if k != "by_n"}}
    assert mini_eval_line(ev) == mini_eval_line(old)              # the report line too


def test_single_n_above_two(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)
    calls, fit = [], ratings.fit
    monkeypatch.setattr(ratings, "fit", lambda *a, **k: calls.append(1) or fit(*a, **k))
    ev = summarize(tmp_path, {"mini_c0001": cell_rows(rng, 3, NEW, OLD, 1.0)
                              + cell_rows(rng, 3, NEW, BOT, 2.0, cell=1)})
    assert len(calls) == 1 and ev["ratings_by_n"] == {"3": ev["ratings"]}    # no second fit
    vp = ev["vs_prev"]
    assert vp["kind"] == "rank_score" and vp["score_lo"] > 0.5 and vp["n"] == 48
    assert vp["by_n"] == {"3": {k: v for k, v in vp.items() if k != "by_n"}}
    assert vp["elo"] is vp["lo"] is vp["hi"] is vp["bound"] is None          # never an Elo
    assert set(ev["vs"]) == {OLD, BOT}
    line = mini_eval_line(ev)
    assert "\n" not in line
    assert f"vs prev rank score {vp['score']:.2f} [" in line and "(48)" in line
    assert "vs bot:random rank score" in line


def mixed(rng, edges):
    rows, cell = [], 0
    for n, e in edges.items():
        for o, x in ((OLD, e), (BOT, 1.0)):
            rows += cell_rows(rng, n, NEW, o, x, cell=cell, deals=24)
            cell += 1
    return rows


def test_mixed_n_separates_opposite_effects(tmp_path):
    """Better at 3 seats, worse at 4: the pooled values say 'even', the per-N
    ones do not."""
    ev = summarize(tmp_path, {"mini_c0001": mixed(np.random.default_rng(4),
                                                  {3: 1.1, 4: -0.8})})
    vp = ev["vs_prev"]
    assert vp["score_lo"] < 0.5 < vp["score_hi"]
    assert vp["by_n"]["3"]["score_lo"] > 0.5 and vp["by_n"]["4"]["score_hi"] < 0.5
    assert vp["n"] == vp["by_n"]["3"]["n"] + vp["by_n"]["4"]["n"]
    gap = lambda t: t[NEW]["elo"] - t[OLD]["elo"]                             # noqa: E731
    assert set(ev["ratings_by_n"]) == {"3", "4"}
    assert gap(ev["ratings_by_n"]["3"]) > 60 and gap(ev["ratings_by_n"]["4"]) < -60
    assert abs(gap(ev["ratings"])) < 60
    lines = mini_eval_line(ev).split("\n")
    assert lines[0].startswith("mini-eval: r/2 Elo") and "pooled over 3p, 4p" in lines[0]
    assert [x[:10] for x in lines[1:]] == ["  3p: Elo ", "  4p: Elo "]
    assert all("vs prev rank score" in x and "vs bot:random rank score" in x for x in lines[1:])


def test_per_n_table_is_the_fit_of_that_n_alone(tmp_path):
    rows = mixed(np.random.default_rng(6), {3: 0.5, 4: 0.5})
    both = summarize(tmp_path / "a", {"mini_c0001": rows})
    only = summarize(tmp_path / "b", {"mini_c0001": [r for r in rows if r["num_players"] == 4]})
    assert both["ratings_by_n"]["4"] == only["ratings"]
    assert both["vs"][BOT]["by_n"]["4"] == only["vs"][BOT]["by_n"]["4"]


def test_two_and_three_seats_keep_the_two_seat_value(tmp_path):
    """With 2-seat tables the entry stays their win share (and its Elo); the
    3-seat rank score is only in by_n."""
    rows = mixed(np.random.default_rng(7), {2: 0.3, 3: 1.0})
    ev = summarize(tmp_path / "a", {"mini_c0001": rows})
    two = summarize(tmp_path / "b", {"mini_c0001": [r for r in rows if r["num_players"] == 2]})
    strip = lambda e: {k: v for k, v in e.items() if k != "by_n"}             # noqa: E731
    assert strip(ev["vs_prev"]) == strip(two["vs_prev"])
    assert ev["vs_prev"]["kind"] == "head_to_head" and ev["vs_prev"]["elo"] is not None
    assert ev["vs_prev"]["by_n"]["3"]["kind"] == "rank_score"
    lines = mini_eval_line(ev).split("\n")
    assert "rank score" not in lines[1] and "vs prev rank score" in lines[2]


def test_too_few_deals_says_so(tmp_path):
    ev = summarize(tmp_path, {"mini_c0001": cell_rows(np.random.default_rng(8), 3, NEW, OLD, 0.0,
                                                      deals=2)}, others=(OLD,))
    vp = ev["vs_prev"]
    assert vp["note"] == "n too small" and vp["score_lo"] is None and vp["n_groups"] == 2
    assert f"vs prev rank score {vp['score']:.2f} (6, n too small)" in mini_eval_line(ev)
