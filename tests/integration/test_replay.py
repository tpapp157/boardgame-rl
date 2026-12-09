"""bgrl-replay. CPU only, in-process.

Acceptance: a Goofspiel GameLog (text frames), a shard record and a crash dump
each produce N + 1 frames; a divergence aborts with the
verify report before any frame is written.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from bgrl.core import gamelog as GL
from bgrl.core.agents import NNAgent, SeatAssignment
from bgrl.core.config import PlayConfig
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.play import play_game, run_sync, uniform_forward_for
from bgrl.core.policy import observe, sample
from bgrl.core.records import ShardWriter, make_header
from bgrl.core.rng import GameSeeds
from bgrl.play import replay_cli as RC

pytest.importorskip("fitz")
pytest.importorskip("PIL")

GOOF_REF = "bgrl.games.goofspiel:GOOFSPIEL"
CRASH_REF = "fixtures.crashgoof:CRASHGOOF"


def record(gm, spec, idx=0):
    seats = SeatAssignment.mirror(NNAgent(gm, "m"), int(spec.get("num_players", 2)))
    gen = play_game(gm, dict(spec), "default", GameSeeds.for_game("rp", 0, idx), seats,
                    PlayConfig(), context=0, game_idx=idx, bootstrap_model="m")
    rec, = run_sync([gen], uniform_forward_for(gm))
    return rec


def frames_in(d):
    return sorted(p.name for p in d.glob("frame_*.png"))


def png_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size


def write_shard(path, gm, ref, records):
    h = make_header(game=ref, encoder_version=gm.encoder.encoder_version,
                    schema_hash="s" * 16, data_hash="d" * 16, full_hash="f" * 16,
                    config_segment=0, generator="m", run_id="rp", round=0,
                    streams=gm.streams, phases=gm.phases)
    with ShardWriter(path, h) as w:
        for r in records:
            w.append(r)
    return path


# ---------------------------------------------------------------- Goofspiel
def test_goofspiel_gamelog_text_frames(tmp_path, capsys):
    gm = load_game(GOOF_REF)
    log = GL.record_to_gamelog(record(gm, {"num_players": 2, "n_cards": 5}), gm)
    n = len(log.plies)
    f = log.write(tmp_path / "g.json")
    out = tmp_path / "out"
    assert RC.main(["--gamelog", str(f), "--out", str(out), "--text", "--gif"]) == 0
    names = frames_in(out)
    assert names == [f"frame_{k:04d}.png" for k in range(n + 1)]
    assert len({png_size(out / x) for x in names}) == 1           # constant frame size
    assert (out / "replay.gif").stat().st_size > 0
    man = json.loads((out / "replay.json").read_text())
    assert man["n_plies"] == n and man["text"] is True and man["verify"]["ok"] is True
    assert f"{n + 1} frames" in capsys.readouterr().out


def test_game_without_render_replays_as_text(tmp_path):
    g = load_game(GOOF_REF)
    gm = dataclasses.replace(g, hooks=dataclasses.replace(g.hooks, render=None,
                                                          render_static=None,
                                                          render_size=None))
    log = GL.record_to_gamelog(record(gm, {"num_players": 3, "n_cards": 4}, 1), gm)
    res = RC.replay(gm, log, tmp_path, forward=uniform_forward_for(gm), models=["m"])
    assert len(res.frames) == len(log.plies) + 1 and res.n_plies == len(log.plies)
    assert json.loads(res.manifest.read_text())["text"] is True


def test_seat_viewer_analyses_only_its_seat(tmp_path):
    gm = load_game(GOOF_REF)                                  # hidden-info game
    log = GL.record_to_gamelog(record(gm, {"num_players": 2, "n_cards": 5}, 2), gm)
    calls = []
    base = uniform_forward_for(gm)

    def forward(mid, reqs):
        calls.extend(r.want for r in reqs)
        return base(mid, reqs)

    res = RC.replay(gm, log, None, viewer="seat:0", forward=forward, models=["m"], write=False)
    seat0 = sum(1 for p in log.plies if p["seat"] == 0)
    assert calls.count("policy+value") == seat0               # P1's decisions not analysed
    assert len(res.pngs) == len(log.plies) + 1
    calls.clear()
    RC.replay(gm, log, None, viewer="spectator", forward=forward, models=["m"], write=False)
    assert calls == []                                        # spectator: no hidden-info analysis
    with pytest.raises(ConfigError):
        RC.principal_for("seat:5", 2)


# ------------------------------------------------------------ from a shard
@pytest.fixture(scope="module")
def goof_shard(tmp_path_factory):
    gm = load_game(GOOF_REF)
    recs = [record(gm, {"num_players": 2, "n_cards": 8}, i) for i in range(2)]
    path = write_shard(tmp_path_factory.mktemp("gs") / "round_000000.pkl.gz", gm, GOOF_REF, recs)
    return gm, path, recs


def test_shard_range_and_gif(goof_shard, tmp_path):
    gm, path, recs = goof_shard
    log = RC.load_input(shard=path, game_idx=1, gm=gm)
    assert log.seed == recs[1]["meta"]["seed"] and all(p["digest"] for p in log.plies)
    res = RC.replay(gm, log, tmp_path, forward=uniform_forward_for(gm), models=["m"],
                    ply_from=4, ply_to=10, gif=True)
    assert [p.name for p in res.frames] == [f"frame_{k:04d}.png" for k in range(4, 11)]
    assert len({png_size(p) for p in res.frames}) == 1 and res.gif.exists()
    with pytest.raises(ConfigError):
        RC.replay(gm, log, tmp_path, ply_from=5, ply_to=10 ** 6)


def test_board_colors_by_use():
    svg = '<rect fill="#E0614E"/><rect fill="#e0614e" stroke="#123f7a"/><t fill="#123"/>'
    assert RC.board_colors(svg, None) == ["#e0614e", "#123f7a"]     # by use; #rgb ignored


@pytest.mark.slow
def test_shard_record_full(goof_shard, tmp_path):
    gm, path, recs = goof_shard
    out = tmp_path / "gs"
    assert RC.main(["--shard", str(path), "--game-idx", "0", "--out", str(out)]) == 0
    from bgrl.core.records import decode_moves
    n = len(decode_moves(recs[0]["moves"]))
    names = frames_in(out)
    assert len(names) == n + 1
    assert len({png_size(out / x) for x in (names[0], names[n // 2], names[-1])}) == 1


# ---------------------------------------------------------------- crash dump
def crash_dump(tmp_path, crash_at=5, seed=3):
    gm = load_game(CRASH_REF)
    spec = {"num_players": 2, "n_cards": 6, "crash_at": crash_at}
    rng = np.random.default_rng(0)
    s = gm.new_state(spec, seed, None)
    moves = []
    while True:
        obs = observe(gm, s, s.current_player)
        m = obs.moves[sample(np.full(len(obs.moves), 1 / len(obs.moves)), rng)]
        moves.append([s.current_player, m])
        try:
            s.apply(m)
        except Exception as e:  # noqa: BLE001
            err = e
            break
    path = GL.write_crash_dump(tmp_path / "crash_logs", game=CRASH_REF, spec=spec, seed=seed,
                               moves=moves, error=err, gm=gm, state=s)
    return gm, path, len(moves) - 1


def test_crash_dump_frames(tmp_path):
    gm, path, k = crash_dump(tmp_path)
    assert k == 5
    out = tmp_path / "out"
    assert RC.main(["--crash", str(path), "--out", str(out)]) == 0
    assert frames_in(out) == [f"frame_{i:04d}.png" for i in range(k + 1)]
    man = json.loads((out / "replay.json").read_text())
    assert man["n_plies"] == k and man["error"]["ply"] == k
    assert man["verify"]["error_reproduced"] is True


# ---------------------------------------------------------------- divergence
def test_divergence_aborts_with_report(tmp_path, capsys):
    gm = load_game(GOOF_REF)
    log = GL.record_to_gamelog(record(gm, {"num_players": 2, "n_cards": 5}, 3), gm)
    d = log.to_json()
    j = 3
    d["plies"][j]["digest"] = dict(d["plies"][j]["digest"], points=[99, 99])
    bad = GL.GameLog.from_json(d)
    with pytest.raises(RC.ReplayDiverged) as ei:
        RC.replay(gm, bad, tmp_path / "lib")
    assert ei.value.report.error == "diverged" and ei.value.report.ply == j
    assert ei.value.context["fields"]["points"][0] == [99, 99]
    assert not (tmp_path / "lib").exists()                     # nothing drawn
    f = bad.write(tmp_path / "bad.json")
    out = tmp_path / "out"
    assert RC.main(["--gamelog", str(f), "--out", str(out)]) == 2
    rep = json.loads(capsys.readouterr().out)
    assert rep["error"] == "diverged" and rep["ply"] == j and "points" in rep["fields"]
    assert not out.exists()
