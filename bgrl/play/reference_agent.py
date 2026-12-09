"""Reference agent for subprocess protocol v1: a uniform random mover.

Standard library only (no bgrl import), so it doubles as the protocol
example: read one JSON object per stdin line, answer 'hello' and every
'decide' on stdout, one JSON object per line, flushed. Run it as
  bgrl-agent-check python -I bgrl/play/reference_agent.py
"""
import json
import secrets
import sys


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            send({"type": "hello", "protocol": 1, "name": "rand", "version": "1",
                  "forms": ["json"], "multi_game": True, "wants_observe": False})
        elif kind == "decide":
            move = secrets.choice(msg["legal"])          # ids are 'm0', 'm1', ...
            send({"type": "move", "game_id": msg["game_id"], "req_id": msg["req_id"],
                  "id": move["id"]})
        elif kind == "quit":
            return 0
        # new_game, observe, rewind, sync, end: a random mover keeps no state
    return 0


if __name__ == "__main__":
    sys.exit(main())
