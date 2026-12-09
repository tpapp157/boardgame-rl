"""A protocol-v1 test agent with switchable misbehaviour (test_external.py).

  --sleep S          sleep S seconds before EVERY move reply
  --sleep-first S    sleep S seconds before the first move reply only
  --never            never answer a decide
  --never-hello      never answer hello
  --crash-after N    exit(3) when the (N+1)-th decide arrives
  --noise N          write N non-JSON lines before each reply
  --stale            send a reply with an unknown req_id before each real one
  --resign           resign every decide
  --illegal          answer with an unknown move id
  --spawn-child      start a grandchild that sleeps 120 s; its pid goes in hello
  --observe          wants_observe=true; observe / sync / rewind are echoed to stderr
Standard library only.
"""
import argparse
import json
import subprocess
import sys
import time


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sleep", type=float, default=0.0)
    ap.add_argument("--sleep-first", type=float, default=0.0)
    ap.add_argument("--never", action="store_true")
    ap.add_argument("--never-hello", action="store_true")
    ap.add_argument("--crash-after", type=int, default=-1)
    ap.add_argument("--noise", type=int, default=0)
    ap.add_argument("--stale", action="store_true")
    ap.add_argument("--resign", action="store_true")
    ap.add_argument("--illegal", action="store_true")
    ap.add_argument("--spawn-child", action="store_true")
    ap.add_argument("--observe", action="store_true")
    a = ap.parse_args()
    sys.stdin.reconfigure(encoding="utf-8")
    child = None
    if a.spawn_child:
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    decides = 0
    for line in sys.stdin:
        if not line.strip():
            continue
        msg = json.loads(line)
        t = msg.get("type")
        if t == "hello":
            if a.never_hello:
                continue
            send({"type": "hello", "protocol": 1, "name": "misbehave", "version": "1",
                  "forms": ["json", "text", "text_delta"], "multi_game": True,
                  "wants_observe": bool(a.observe),
                  "child_pid": None if child is None else child.pid})
        elif t == "decide":
            if a.observe:
                sys.stderr.write(json.dumps({"type": "decide", "obs": msg["obs"]}) + "\n")
                sys.stderr.flush()
            if decides == a.crash_after:
                sys.stderr.write("crashing on purpose\n")
                sys.stderr.flush()
                sys.exit(3)
            decides += 1
            if a.never:
                continue
            for i in range(a.noise):
                sys.stdout.write(f"noise line {i}\n")
            sys.stdout.flush()
            if a.sleep_first and decides == 1:
                time.sleep(a.sleep_first)
            if a.sleep:
                time.sleep(a.sleep)
            gid, rid = msg["game_id"], msg["req_id"]
            if a.stale:
                send({"type": "move", "game_id": gid, "req_id": 10**6 + rid, "id": "m0"})
            if a.resign:
                send({"type": "resign", "game_id": gid, "req_id": rid})
            elif a.illegal:
                send({"type": "move", "game_id": gid, "req_id": rid, "id": "m999"})
            else:
                send({"type": "move", "game_id": gid, "req_id": rid,
                      "id": msg["legal"][0]["id"]})
        elif t in ("observe", "sync", "rewind", "new_game", "end"):
            if a.observe:
                sys.stderr.write(json.dumps(msg) + "\n")
                sys.stderr.flush()
        elif t == "quit":
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
