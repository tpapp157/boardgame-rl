"""bgrl-play on a local session, the command shell and exit codes."""

import io
import json

import pytest

from bgrl.play import cli
from bgrl.play.jsonschema import validate
from bgrl.play.types import Snapshot

GAME = "fixtures.goofplay:GM"
SPEC = json.dumps({"num_players": 2, "n_cards": 4})


def run(tmp_path, *args, stdin=""):
    out = io.StringIO()
    code = cli.main(["--game", GAME, "--spec", SPEC, "--seed", "7", "--runs-root",
                     str(tmp_path), *args], stdin=io.StringIO(stdin), stdout=out)
    return code, out.getvalue()


def _session_dir(tmp_path):
    (d,) = list((tmp_path / "sessions").iterdir())
    return d


def test_cli_scripted_game(tmp_path):
    code, text = run(tmp_path, "--vs", "bot:random", stdin="legal\n" + "move m0\n" * 4)
    assert code == 0, text
    assert "session " in text and "autosave:" in text
    assert "[m0]" in text                                   # the legal listing
    assert "GAME OVER" in text and "GameLog saved:" in text
    log = json.loads((_session_dir(tmp_path) / "autosave.json").read_text())
    assert len(log["plies"]) >= 6 and log.get("result")   # the last round is forced (settled)


def test_cli_exit_codes(tmp_path):
    code, text = run(tmp_path, "--exit-on-error", stdin="move m99\nmove m0\n")
    assert code == 3 and "illegal_move" in text, text           # stops at the error
    code, text = run(tmp_path, "--exit-on-error", stdin="move m0 @999\n")
    assert code == 2 and "stale_version" in text, text
    code, text = run(tmp_path, "--exit-on-error", stdin="frobnicate\n")
    assert code == 3 and "unknown command" in text
    code, text = run(tmp_path, stdin="move m99\nquit\n")       # the loop goes on
    assert code == 0 and "illegal_move" in text
    code, text = run(tmp_path, "load", "nosuchsave")            # one-shot command
    assert code == 4 and "not_found" in text
    code, text = run(tmp_path, "--seat", "5")
    assert code == 3 and "out of" in text


def test_cli_usage_errors_exit_1(tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--spec", SPEC], stdin=io.StringIO(""), stdout=io.StringIO())
    assert e.value.code == 1                                      # not argparse's 2
    out = io.StringIO()
    assert cli.main(["--game", GAME, "--url", "http://127.0.0.1:1"], stdin=io.StringIO(""),
                    stdout=out) == 5                              # no secret: unauthorized
    assert "launch secret" in out.getvalue()


def test_cli_json_mode(tmp_path):
    code, text = run(tmp_path, "--json", stdin="state\nlegal\nmove m1\nmove m99\n")
    assert code == 0
    objs = [json.loads(line) for line in text.splitlines()]      # every line is JSON
    assert objs[0]["session"] and objs[0]["autosave"].endswith("autosave.json")
    snaps = [o["snapshot"] for o in objs if "snapshot" in o]
    schema = Snapshot.json_schema()
    assert snaps and all(validate(s, schema) == [] for s in snaps)
    assert any("legal" in o for o in objs)
    assert any(o.get("error", {}).get("code") == "illegal_move" for o in objs)


def test_cli_save_load_undo_history_and_resume(tmp_path):
    code, text = run(tmp_path, stdin="move m0\nsave first\nsaves\nhistory\nundo\n"
                                     "load first\nhistory variations\nquit\n")
    assert code == 0, text
    assert "saved first:" in text and "  first" in text
    sd = _session_dir(tmp_path)
    assert (sd / "saves" / "first.json").exists()
    code, text = run(tmp_path, "--exit-on-error", stdin="save ../evil\n")
    assert code == 3 and "save name" in text
    # resume the autosaved session in a new process-like invocation
    out = io.StringIO()
    code = cli.main(["--game", GAME, "--runs-root", str(tmp_path), "--session", sd.name,
                     "history"], stdin=io.StringIO(""), stdout=out)
    assert code == 0 and "Bid" in out.getvalue(), out.getvalue()


def test_cli_manual_agents_and_later_commands(tmp_path):
    code, text = run(tmp_path, "--seat", "1", "--no-autostep", "--exit-on-error",
                     stdin="ai turn\nlegal\n")
    assert code == 0 and "agents made 1 decision" in text, text
    code, text = run(tmp_path, "--exit-on-error", stdin="macro x\n")   # fixture: no anchors
    assert code == 0 and "(no macros)" in text, text
    code, text = run(tmp_path, "--exit-on-error", stdin="pick keep 1\n")
    assert code == 3 and "no selection 'keep'" in text, text
    code, text = run(tmp_path, "--exit-on-error", stdin="query x\n")
    assert code == 3 and "usage: query" in text, text
