"""Per-game perf bench: timing rows, global counters, the CLI."""

import json

import pytest

pytest.importorskip("torch")

from bgrl.core.metrics import PERF  # noqa: E402
from bgrl.games.goofspiel import GOOFSPIEL  # noqa: E402
from bgrl.nn.model_config import ModelConfig  # noqa: E402
from bgrl.testing.bench import perf as P  # noqa: E402

SMALL = ModelConfig(dim=16, blocks=1, heads=2)


def test_goofspiel_200_decisions():
    PERF.count("unrelated_counter", 3)
    before = PERF.snapshot()
    rep = P.run_perf(GOOFSPIEL, 200, model_cfg=SMALL, seed=0)
    assert PERF.snapshot() == before                  # global counters restored
    assert rep.decisions >= 200 and rep.games >= 1
    for name in P.TOP + tuple(s for subs in P.SUB.values() for s in subs):
        assert name in rep.rows, name
        assert rep.rows[name]["calls"] > 0 and rep.rows[name]["total_ms"] > 0
    for name in ("perf:observe", "perf:infer", "perf:policy", "perf:record_append",
                 "perf:apply"):
        assert rep.rows[name]["calls"] == rep.decisions
    assert rep.rows["perf:new_state"]["calls"] == rep.rows["perf:record_pack"]["calls"] \
        == rep.games
    # sub-rows are inside their parent
    for parent, subs in P.SUB.items():
        assert sum(rep.rows[s]["total_ms"] for s in subs) <= rep.rows[parent]["total_ms"]
    # disjoint top-level counters account for the wall time within 10%
    assert abs(rep.accounted_s - rep.wall_s) <= 0.10 * rep.wall_s, rep.table()
    text = rep.table()
    assert all(n in text for n in P.TOP)


def test_cli_json(tmp_path, capsys):
    out = tmp_path / "perf.json"
    rc = P.main(["--game", "bgrl.games.kuhn:KUHN2", "--decisions", "20", "--dim", "16",
                 "--blocks", "1", "--json", str(out)])
    assert rc == 0
    assert "perf:infer" in capsys.readouterr().out
    d = json.loads(out.read_text())
    assert d["decisions"] >= 20 and d["game"] == "kuhn2" and "perf:apply" in d["rows"]
    assert P.main(["--game", "bgrl.games.kuhn:NOPE"]) == 2
