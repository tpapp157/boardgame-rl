import re
import textwrap
from pathlib import Path

import numpy as np
import pytest

import bgrl
from bgrl.core import rng as R


def _first(ss):
    return np.random.Generator(np.random.PCG64(ss)).integers(1 << 62)


def test_rng_derive_deterministic_and_sensitive():
    base = ("run_a", 7, 42, "action")
    assert _first(R.derive(*base)) == _first(R.derive(*base))
    for changed in [("run_b", 7, 42, "action"), ("run_a", 8, 42, "action"),
                    ("run_a", 7, 43, "action"), ("run_a", 7, 42, "spec")]:
        assert _first(R.derive(*changed)) != _first(R.derive(*base))


def test_game_seeds_purposes_independent():
    s = R.GameSeeds.for_game("run", 1, 5)
    assert 0 <= s.engine < 1 << 63
    a1 = s.gen("action").random(4)
    s.gen("opening").random(100)            # drawing elsewhere ...
    assert np.array_equal(s.gen("action").random(4), a1)   # ... changes nothing
    again = R.GameSeeds.for_game("run", 1, 5)
    assert again.engine == s.engine and again.action.entropy == s.action.entropy
    assert R.GameSeeds.for_game("run", 1, 6).engine != s.engine


def test_rngstreams_independent_and_clone():
    a = R.RngStreams(123)
    dice1 = a.rng_for("dice").integers(6, size=5)
    b = R.RngStreams(123)
    b.rng_for("deck").permutation(50)       # touching another stream ...
    assert np.array_equal(b.rng_for("dice").integers(6, size=5), dice1)
    c = a.clone_streams()
    assert np.array_equal(a.rng_for("dice").random(8), c.rng_for("dice").random(8))
    assert np.array_equal(a.rng_for("deck").random(3), c.rng_for("deck").random(3))
    a.rng_for("dice").random()              # clones are independent
    assert a.rng_for("dice").random() != c.rng_for("dice").random()


def _draws(s, purposes=("dice", "deck", "unused")):
    c = s.clone_streams()                   # look without advancing s
    return {p: c.rng_for(p).integers(1 << 40, size=4).tolist() for p in purposes}


def _used_streams():
    a = R.RngStreams(123)
    a.rng_for("dice").random(3)
    a.rng_for("deck").random(3)
    return a


def test_reseed_replaces_every_stream():
    a = _used_streams()
    before = _draws(a)
    rng = np.random.default_rng(0)
    b, c = a.clone_streams(), a.clone_streams()
    assert _draws(b) == before
    assert b.reseed(rng) is None
    c.reseed(rng)
    again = a.clone_streams()
    again.reseed(np.random.default_rng(0))
    for p in before:                        # 'unused' was never drawn from
        assert len({tuple(_draws(s)[p]) for s in (a, b, c)}) == 3, p
    assert _draws(again) == _draws(b)       # same rng, same result
    assert _draws(a) == before              # the original is untouched


def test_reseed_named_purposes():
    a = _used_streams()
    before = _draws(a)
    outs = []
    for names in (("dice", "unused"), ("unused", "dice"), {"dice", "unused"}):
        b, rng = a.clone_streams(), np.random.default_rng(1)
        b.reseed(rng, names)
        outs.append((_draws(b), rng.random()))
    assert outs[0] == outs[1] == outs[2]    # the order of the names is irrelevant
    d = outs[0][0]
    assert d["deck"] == before["deck"]
    assert d["dice"] != before["dice"] and d["unused"] != before["unused"]
    b = a.clone_streams()
    b.reseed(np.random.default_rng(1), "dice")      # one name, not its letters
    assert set(b._streams) == {"dice", "deck"} and _draws(b)["dice"] == d["dice"]


def _scan(tmp_path, body):
    f = tmp_path / "m.py"
    f.write_text(textwrap.dedent(body))
    return R.check_no_global_random(f)


@pytest.mark.parametrize("body", ["import numpy as np\nnp.random.choice([1, 2])\n",
                                  "import numpy\nnumpy.random.shuffle([1])\n",
                                  "import random\n",
                                  "from random import shuffle\n"])
def test_scanner_flags(tmp_path, body):
    assert len(_scan(tmp_path, body)) == 1


def test_scanner_passes_generators(tmp_path):
    body = """
        import numpy as np
        g = np.random.default_rng(1)
        ss = np.random.SeedSequence(3)
        g.choice([1, 2])           # Generator method: fine
        "np.random.choice( in a string is not a call"
    """
    assert _scan(tmp_path, body) == []


# Deliberate, reviewed uses of numpy's GLOBAL state inside bgrl, as
# (file relative to the bgrl package, np.random function). Each must only
# SET / SAVE / RESTORE the global state, never draw from it.
GLOBAL_RANDOM_WHITELIST = {
    # conformance T2 (_with_global_seed) seeds the global state differently
    # for two runs to prove a game never reads it, then restores it.
    ("testing/conformance.py", "np.random.get_state"),
    ("testing/conformance.py", "np.random.seed"),
    ("testing/conformance.py", "np.random.set_state"),
    # interactive T20 READS the global state before / after observing to
    # prove that views and labels never consume it
    ("testing/interactive.py", "np.random.get_state"),
}


def _whitelisted(hit, root):
    m = re.match(r"^(.*):\d+: ", hit)
    rel = Path(m.group(1)).resolve().relative_to(root.resolve()).as_posix()
    return any(rel == f and f" {fn}(" in hit for f, fn in GLOBAL_RANDOM_WHITELIST)


def test_bgrl_itself_has_no_global_random():
    root = Path(bgrl.__file__).parent
    hits = R.check_no_global_random(root)
    assert [h for h in hits if not _whitelisted(h, root)] == []
    # the whitelist is not stale: every entry still matches a real call
    used = {(f, fn) for f, fn in GLOBAL_RANDOM_WHITELIST
            for h in hits if _whitelisted(h, root) and f" {fn}(" in h}
    assert used == GLOBAL_RANDOM_WHITELIST
