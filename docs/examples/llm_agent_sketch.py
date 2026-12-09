"""SKETCH (not part of bgrl): an LLM-backed agent for subprocess protocol v1.

Prompt construction stays with the LLM client: this file shows the shape
only. Register it server side, e.g. runs_root/agents.json:
  {"llm": {"cmd": ["python", "-I", "docs/examples/llm_agent_sketch.py"],
           "multi_game": true}}
and play it with slot 'external:llm' (bgrl-serve) or check it with
  bgrl-agent-check python -I docs/examples/llm_agent_sketch.py

It asks for the token-cheap 'text_delta' form: per decision the events
since its last decision, a JSON-pointer diff of its private view, and the
legal moves as compact 'group: n1, n2' lines. It answers with a notation;
an unparsable answer falls back to the first legal id (a real adapter
would re-ask, using the framework's structured errors).
"""
import json
import sys


def send(msg):
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def complete(prompt: str) -> str:
    """Call your LLM here (HTTP client, SDK, ...). Placeholder: echoes
    nothing, so the fallback below picks the first legal move."""
    return ""


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    rules = ""
    transcript = {}                       # game_id -> list of prompt chunks
    for line in sys.stdin:
        msg = json.loads(line)
        t = msg.get("type")
        if t == "hello":
            rules = msg.get("rules_text", "")
            send({"type": "hello", "protocol": 1, "name": "llm-sketch", "version": "0",
                  "forms": ["text_delta"], "multi_game": True, "wants_observe": False})
        elif t == "new_game":
            transcript[msg["game_id"]] = [rules, f"You are seat {msg['seat']}."]
        elif t == "decide":
            td = msg["obs"].get("text_delta", {})
            chunk = "\n".join([*(f"ply {e['ply']}: {e.get('text', e)}" for e in td.get("events", [])),
                               f"private changes: {json.dumps(td.get('private_diff', []))}",
                               td.get("prompt", ""), "legal:", td.get("legal", ""),
                               "Answer with one notation."])
            hist = transcript.setdefault(msg["game_id"], [rules])
            hist.append(chunk)
            answer = complete("\n\n".join(hist)).strip()
            by_notation = {m["notation"]: m["id"] for m in msg["legal"]}
            mid = by_notation.get(answer, msg["legal"][0]["id"])
            send({"type": "move", "game_id": msg["game_id"], "req_id": msg["req_id"], "id": mid})
        elif t == "end":
            transcript.pop(msg["game_id"], None)
        elif t == "quit":
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
