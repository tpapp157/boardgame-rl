"""Console-script entry points."""

from __future__ import annotations


def run() -> int:
    from bgrl.runtime.run import main
    return main()


def test() -> int:
    from bgrl.testing.cli import main
    return main()


def bench() -> int:
    from bgrl.testing.bench.cli import main
    return main()


def config() -> int:
    from bgrl.runtime.config_cli import main
    return main()


def eval_() -> int:
    from bgrl.eval.cli import main
    return main()


def play() -> int:
    from bgrl.play.cli import main
    return main()


def serve() -> int:
    from bgrl.play.http import main
    return main()


def replay() -> int:
    from bgrl.play.replay_cli import main
    return main()


def agent_check() -> int:
    from bgrl.play.agent_check import main
    return main()


def dash() -> int:
    from bgrl.dash.cli import main
    return main()


def fixture() -> int:
    from bgrl.play.fixtures import main
    return main()
