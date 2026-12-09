"""Micro-benchmark for core.batching.collate (CPU only, no GPU).

  python -I tools/bench_collate.py [n_items] [repeats]

Collates n_items (default 256) mixed-size items of the example schema in
tests/fixtures/schemas.py with legal masks and prints the median / best
time. Target: < 5 ms; not a gate.
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import numpy as np  # noqa: E402

from bgrl.core.batching import collate  # noqa: E402
from fixtures.schemas import ACTIONS, SCHEMA, make_item  # noqa: E402


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    reps = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    rng = np.random.default_rng(0)
    items, legal = [], []
    for k in range(n):
        nn_, ne, nh = int(rng.integers(30, 45)), int(rng.integers(70, 96)), int(rng.integers(0, 8))
        items.append(make_item(nn_, ne, nh, seed=k))
        legal.append({"claim": rng.random(ne) < 0.3, "discard": rng.random(nh) < 0.5,
                      "draw": rng.random(6) < 0.5})
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        collate(SCHEMA, items, legal=legal, actions=ACTIONS)
        times.append(time.perf_counter() - t0)
    times.sort()
    print(f"collate {n} items: median {times[len(times) // 2] * 1e3:.2f} ms, "
          f"best {times[0] * 1e3:.2f} ms over {reps} repeats")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
