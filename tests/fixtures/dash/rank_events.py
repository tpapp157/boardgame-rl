"""A copy of the fixture runs_root whose mixed-N run logged its mini-evals
with vs / vs_prev entries (the recorded events predate them). The entries
come from eval.mini on the run's own fixture ledgers."""

import json
from pathlib import Path

from bgrl.eval import ledger as L
from bgrl.eval import mini
from support.fixture_copy import copy_fixture

RUN = "hx_ts_mixaug"                   # 3, 4 and 5 seats


def upgraded_runs(runs: Path, dest: Path) -> Path:
    copy_fixture(runs, dest)
    p = dest / RUN / "logs" / "metrics.jsonl"
    out = []
    for line in p.read_text(encoding="utf-8").splitlines():
        ev = json.loads(line)
        led = dest / RUN / "eval" / mini.study_name(ev.get("cycle") or 0) / L.LEDGER_NAME
        if ev.get("name") == "eval" and led.is_file():
            rows = L.read([led])
            others = {s["entrant"] for r in rows for s in r["slots"]} - {ev["latest"]}
            ev["vs"] = {o: mini._vs(rows, ev["latest"], o, "win") for o in sorted(others)}
            ev["vs_prev"] = ev["vs"].get(ev["prev"])
        out.append(json.dumps(ev))
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest
