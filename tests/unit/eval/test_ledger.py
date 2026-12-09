"""Ledger append / read, torn lines, entrant identity."""

import logging

import numpy as np
import pytest

from bgrl.core.errors import SchemaError
from bgrl.eval import ratings
from bgrl.eval.ledger import Ledger, make_row, read


def row(i, a, b, ha=None, hb=None, win=(1.0, 0.0), study="s1"):
    return make_row(study=study, game="bgrl.games.goofspiel:GAME", game_idx=i,
                    slots=[{"seat": 0, "entrant": a, "weights_hash": ha},
                           {"seat": 1, "entrant": b, "weights_hash": hb}],
                    returns={"win": np.array(win)}, finished=True, seed_key=[1, 0, i])


def test_roundtrip(tmp_path):
    p = tmp_path / "eval" / "s1" / "results.jsonl"
    led = Ledger(p)
    rows = [row(i, "r/1", "bot:random", "h1") for i in range(5)]
    assert led.append(rows) == 5
    got = read(p)
    assert got == rows
    assert got[0]["composition"] == {"bot:random": 1, "r/1": 1}
    assert read(tmp_path, studies=["s1"]) == rows          # directory form
    assert read(tmp_path, studies=["other"]) == []
    with pytest.raises(SchemaError):
        led.append([{**rows[0], "v": 2}])
    with pytest.raises(SchemaError):
        row(9, "a", "b", win=(float("nan"), 0.0))


def test_partial_last_line_skipped(tmp_path, caplog):
    p = tmp_path / "results.jsonl"
    led = Ledger(p)
    led.append([row(0, "a", "b"), row(1, "a", "b")])
    with open(p, "ab") as f:
        f.write(b'{"v": 1, "study": "s1", "ga')              # torn by a crash
    with caplog.at_level(logging.WARNING, logger="bgrl.eval.ledger"):
        assert [r["game_idx"] for r in read(p)] == [0, 1]
    assert any("partial" in m for m in caplog.messages)
    led.append([row(2, "a", "b")])                            # never glued on
    assert [r["game_idx"] for r in read(p)] == [0, 1, 2]


def test_moved_run(tmp_path):
    p = tmp_path / "results.jsonl"
    led = Ledger(p)
    led.append([row(0, "old/10", "bot:random", "H"), row(1, "bot:random", "new/10", None, "H"),
                row(2, "new/20", "bot:random", "G")])
    got = read(p)
    ents = {s["entrant"] for r in got for s in r["slots"]}
    assert ents == {"old/10", "bot:random", "new/20"}
    assert got[1]["slots"][1]["logged_entrant"] == "new/10"
    # one id, different weights (a --fresh run reusing the name) -> distinct
    led.append([row(3, "old/10", "bot:random", "X")])
    assert read(p)[-1]["slots"][0]["entrant"] == "old/10@X"
    raw = read(p, merge_by_hash=False)
    assert raw[1]["slots"][1]["entrant"] == "new/10"
    fitted = ratings.fit(got, split_by=(), n_boot=5, n_sim=5)
    assert "new/10" not in fitted["all"]["entrants"]
