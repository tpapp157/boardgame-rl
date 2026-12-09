"""A stand-in 'server' for the Job Object test: starts the misbehave agent
(which spawns a grandchild) through bgrl.play.external, prints
{"agent_pid", "child_pid"} and then waits to be killed."""
import json
import os
import sys
import time

from bgrl.games.goofspiel import GOOFSPIEL
from bgrl.play.external import ExternalDispatcher

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    d = ExternalDispatcher(GOOFSPIEL, {"m": {"cmd": [sys.executable, "-I",
                                                     os.path.join(HERE, "misbehave.py"),
                                                     "--spawn-child"]}},
                           log_dir=sys.argv[1])
    proc = d.pool("m").acquire()
    sys.stdout.write(json.dumps({"agent_pid": proc.pid,
                                 "child_pid": proc.hello_reply.get("child_pid")}) + "\n")
    sys.stdout.flush()
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
