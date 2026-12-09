import json

import pytest

from bgrl.core import errors as E


@pytest.mark.parametrize("cls", [E.EngineError, E.AgentError, E.InfraError,
                                 E.SchemaError, E.ConfigError, E.Killed])
def test_taxonomy_and_context(cls):
    err = cls("bad", context={"game_idx": 3, "phase": "draw"})
    assert isinstance(err, E.BgrlError)
    assert json.loads(json.dumps(err.context)) == {"game_idx": 3, "phase": "draw"}
    assert "game_idx=3" in str(err)


def test_killed_is_not_infra():
    assert not issubclass(E.Killed, E.InfraError)
    assert str(E.EngineError("x")) == "x"
