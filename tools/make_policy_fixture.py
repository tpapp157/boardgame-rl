"""Write tests/fixtures/policy_parity.npz (tests/unit/core/test_policy.py
test_infoset_parity).

Evaluates a reference copy of the infoset_policy math in pure numpy -- no
framework or game imports -- on random two-head priors gathered at random legal cells,
for T in {0.5, 1, 2}, including all-zero and NaN priors (uniform fallback).
Run once: python -I tools/make_policy_fixture.py  (kept for regeneration).
"""

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "policy_parity.npz"


def legacy_infoset(p, T):
    # clip, temperature, normalise; uniform when the sum is not usable
    p = np.clip(p, 1e-12, None)
    if T != 1.0:
        p = p ** (1.0 / T)
    s = p.sum()
    if not np.isfinite(s) or s <= 0:
        p = np.ones_like(p) / max(len(p), 1)
    else:
        p = p / s
    return p.astype('float64')


def main():
    rng = np.random.default_rng(20261111)
    out = {}
    case = 0
    for T in (0.5, 1.0, 2.0):
        for kind in ("dirichlet", "spiky", "tiny", "zeros", "nan"):
            n0, n1 = int(rng.integers(1, 12)), int(rng.integers(1, 12))
            h0 = rng.dirichlet(np.ones(n0) * 0.7) * 0.6
            h1 = rng.dirichlet(np.ones(n1) * 0.7) * 0.4
            if kind == "spiky":
                h0 = h0 ** 6
            elif kind == "tiny":
                h0 = h0 * 1e-14
                h1 = h1 * 1e-14
            elif kind == "zeros":
                h0 = np.zeros(n0)
                h1 = np.zeros(n1)
            elif kind == "nan":
                h0[0] = np.nan
            cells = [(0, i) for i in range(n0)] + [(1, i) for i in range(n1)]
            L = int(rng.integers(1, len(cells) + 1))
            pick = rng.permutation(len(cells))[:L]
            ch = np.array([cells[k][0] for k in pick], dtype=np.int8)
            cf = np.array([cells[k][1] for k in pick], dtype=np.int32)
            gathered = np.where(ch == 0, h0[np.minimum(cf, n0 - 1)],
                                h1[np.minimum(cf, n1 - 1)])
            pre = f"c{case:02d}_"
            out[pre + "h0"] = h0
            out[pre + "h1"] = h1
            out[pre + "cell_head"] = ch
            out[pre + "cell_flat"] = cf
            out[pre + "T"] = np.float64(T)
            out[pre + "expected"] = legacy_infoset(gathered.astype(np.float64), T)
            case += 1
    out["n_cases"] = np.int64(case)
    np.savez(OUT, **out)
    print(f"wrote {case} cases to {OUT}")


if __name__ == "__main__":
    main()
