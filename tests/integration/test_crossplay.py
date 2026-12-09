"""Last-k cross-play on the CPU server (spawned processes; slow)."""

import json
import multiprocessing as mp

import pytest

from bgrl.analysis import crossplay as CP
from bgrl.core.errors import ConfigError
from bgrl.eval import tournament as T
from fixtures.analysis_toy import build_toy_run

pytestmark = pytest.mark.slow


def test_crossplay_toy(tmp_path, capsys):
    rd = build_toy_run(tmp_path)                       # checkpoints toy/0, toy/10, toy/20
    cfg = T.TournamentConfig(device="cpu", actors=1, k=4, poll_s=0.05)
    res = CP.crossplay("toy", 3, runs_root_=tmp_path, games_per_cell=1, cfg=cfg, n_boot=20)
    ids = ["toy/0", "toy/10", "toy/20"]
    assert res["ids"] == ids and res["study"] == "crossplay_k3_s20"
    assert res["played"] == res["games"] > 0 and res["abandoned"] == 0
    assert set(res["ratings"]) == set(ids) and res["triangles"] == 1
    assert isinstance(res["intransitive"], bool)
    assert res["intransitive"] == bool(res["cycles"])
    for i in range(3):
        for j in range(3):
            if i != j:
                assert res["matrix"][i][j] + res["matrix"][j][i] == pytest.approx(1.0)
    report = rd.eval_root / res["study"] / CP.REPORT_NAME
    assert json.loads(report.read_text())["intransitive"] == res["intransitive"]
    with pytest.raises(ConfigError):                  # CPU server only
        CP.crossplay("toy", 3, runs_root_=tmp_path, cfg=T.TournamentConfig(device="cuda"))
    assert not mp.active_children()
