"""analysis.probe: heads with no legal cell are not reported."""

import numpy as np

from bgrl.analysis.probe import entropies, kl_parts


def test_never_legal_head_is_omitted():
    item = {"legal": {"a": np.array([True, True]), "b": np.array([False, False])}}
    r1 = {"priors": {"a": np.array([0.5, 0.5]), "b": np.array([0.0, 0.0])}}
    r2 = {"priors": {"a": np.array([0.9, 0.1]), "b": np.array([0.0, 0.0])}}
    kl = kl_parts(item, r1, r2, ["a", "b"])
    assert set(kl) == {"a", "joint"} and kl["joint"] == kl["a"] > 0
    assert entropies(item, r1, ["a", "b"])["b"] is None
