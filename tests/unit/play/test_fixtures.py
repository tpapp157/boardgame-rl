"""bgrl-fixture record / verify / --update: a changed engine or hook is
reported with the first diverging ply and its fields."""

import dataclasses
import json
from pathlib import Path

import pytest

from bgrl.games import goofspiel as G
from bgrl.play import fixtures as F

GAME = "bgrl.games.goofspiel:GAME"
SPEC = {"num_players": 2, "n_cards": 6}
BOTS = ["bot:random", "bot:random"]
COMMITTED = Path(__file__).resolve().parents[2] / "fixtures" / "gamelogs"


def _record(root, name="g1", seed=3, gm=G.GOOFSPIEL):
    return F.record(gm, controllers=BOTS, seed=seed, name=name, root=root, spec=SPEC, game=GAME)


def _change_scoring(monkeypatch):
    """An engine change: seat 0 scores one extra point per resolved round."""
    orig = G.GoofspielState._resolve

    def resolve(self):
        orig(self)
        self.points[0] += 1
    monkeypatch.setattr(G.GoofspielState, "_resolve", resolve)


def test_record_then_verify_passes(tmp_path):
    lp, sp = _record(tmp_path)
    assert lp == tmp_path / "goofspiel" / "g1.json" and sp.name == "g1.snapshots.json"
    log = json.loads(lp.read_text())
    snaps = json.loads(sp.read_text())
    assert "created" not in log and "framework_version" not in log      # volatile stripped
    assert log["game"] == GAME and log["result"] is not None
    assert all("digest" in p for p in log["plies"])
    assert snaps["principals"] == ["host", "spectator", "slot0", "slot1"]
    full = F.expand_snapshots(snaps)
    assert len(full) == len(log["plies"]) + 1
    assert "version" not in full[0]["host"] and "view" in full[0]["host"]
    assert "render" in full[0]["slot0"]                       # goofspiel renders
    # one ply per line: a fixture diff reads per ply
    assert len(lp.read_text().splitlines()) > len(log["plies"])
    rep = F.verify(G.GOOFSPIEL, "g1", root=tmp_path)
    assert rep.ok and rep.stage is None, rep.to_json()


def test_changed_engine_fails_naming_ply_and_fields(tmp_path, monkeypatch):
    lp, _ = _record(tmp_path)              # recorded with the real engine
    log = json.loads(lp.read_text())
    first_resolve = next(i for i, p in enumerate(log["plies"]) if p["blocks_undo"])
    _change_scoring(monkeypatch)
    rep = F.verify(G.GOOFSPIEL, "g1", root=tmp_path)
    assert not rep.ok and rep.stage == "replay" and not rep.updated
    assert rep.ply == first_resolve, rep.to_json()
    assert set(rep.fields) == {"points"}
    exp, got = rep.fields["points"]
    assert got[0] == exp[0] + 1


def test_changed_hook_fails_in_gamelog_and_snapshot_stages(tmp_path):
    _record(tmp_path)
    h = G.GOOFSPIEL.hooks
    relabel = dataclasses.replace(h, describe_move=lambda s, m, v, style="long":
                                  "BID " + str(h.describe_move(s, m, v, style)))
    rep = F.verify(dataclasses.replace(G.GOOFSPIEL, hooks=relabel), "g1", root=tmp_path)
    assert rep.stage == "gamelog" and rep.ply == 0 and "label" in rep.fields, rep.to_json()

    orig_view = h.view_json
    reviewed = dataclasses.replace(
        h, view_json=lambda s, v: {**orig_view(s, v), "extra": s.round >= 2})
    rep = F.verify(dataclasses.replace(G.GOOFSPIEL, hooks=reviewed), "g1", root=tmp_path)
    assert rep.stage == "snapshots" and rep.principal == "host" and "view" in rep.fields
    assert rep.ply == 0                              # 'extra' appears from ply 0 on


def test_update_rewrites_only_the_named_fixture(tmp_path, monkeypatch):
    a_log, a_snap = _record(tmp_path, "a", seed=1)
    b_log, b_snap = _record(tmp_path, "b", seed=2)
    before = {p: p.read_bytes() for p in (a_log, a_snap, b_log, b_snap)}
    _change_scoring(monkeypatch)
    root = str(tmp_path)
    assert F.main(["verify", "--all", "--root", root]) == 2          # both fail
    assert F.main(["verify", "--name", "a", "--update", "--root", root]) == 0
    assert a_log.read_bytes() != before[a_log]
    assert b_log.read_bytes() == before[b_log] and b_snap.read_bytes() == before[b_snap]
    assert F.verify(G.GOOFSPIEL, "a", root=tmp_path).ok
    assert not F.verify(G.GOOFSPIEL, "b", root=tmp_path).ok
    # the stored moves are the fixture: --update keeps them
    moves = lambda p: [x["move"] for x in json.loads(p.read_text())["plies"]]  # noqa: E731
    assert moves(a_log) == [x["move"] for x in json.loads(before[a_log])["plies"]]


def test_cli_record_and_verify(tmp_path, capsys):
    root = str(tmp_path)
    assert F.main(["record", "--game", GAME, "--controllers", ",".join(BOTS), "--seed", "9",
                   "--name", "cli", "--spec", json.dumps(SPEC), "--root", root]) == 0
    assert F.main(["verify", "--name", "cli", "--root", root]) == 0
    assert F.main(["verify", "--name", "nope", "--root", root]) == 1
    assert "goofspiel/cli: ok" in capsys.readouterr().err
    with pytest.raises(Exception):
        F.fixture_paths(root, "goofspiel", "../evil")


def test_record_refuses_external_seats(tmp_path):
    from bgrl.core.errors import ConfigError
    with pytest.raises(ConfigError, match="external"):
        F.record(G.GOOFSPIEL, controllers=["external:x", "bot:random"], seed=1, name="x",
                 root=tmp_path, spec=SPEC)


def test_committed_goofspiel_fixtures_verify():
    found = F.list_fixtures(COMMITTED, "goofspiel")
    assert found, "commit a Goofspiel fixture under tests/fixtures/gamelogs/goofspiel"
    for _, name in found:
        rep = F.verify(G.GOOFSPIEL, name, root=COMMITTED)
        assert rep.ok, rep.to_json()
