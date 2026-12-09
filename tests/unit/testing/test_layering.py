import textwrap

import pytest

from bgrl.testing import layering


def test_framework_layering_clean():
    violations = layering.check_framework()
    assert violations == [], "\n".join(map(str, violations))


def test_every_package_has_a_rule():
    import pkgutil
    import bgrl
    pkgs = {f"bgrl.{m.name}" for m in pkgutil.iter_modules(bgrl.__path__)
            if m.ispkg}
    assert pkgs == set(layering.LAYER_RULES)


def _make_pkg(root, name, body):
    pkg = root / name
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "mod.py").write_text(textwrap.dedent(body))


def test_violation_in_submodule_is_reported(tmp_path):
    (tmp_path / "fakeheavy.py").write_text("X = 1\n")
    _make_pkg(tmp_path, "badcore", "import fakeheavy\n")
    v = layering.check_module("badcore", ("fakeheavy",), [str(tmp_path)])
    assert [x.imported for x in v] == ["fakeheavy"]


def test_lazy_import_is_allowed(tmp_path):
    (tmp_path / "fakeheavy2.py").write_text("X = 1\n")
    _make_pkg(tmp_path, "lazycore",
              "def f():\n    import fakeheavy2\n    return fakeheavy2.X\n")
    assert layering.check_module("lazycore", ("fakeheavy2",),
                                 [str(tmp_path)]) == []


def test_real_torch_import_from_core_like_package_is_reported(tmp_path):
    pytest.importorskip("torch")
    _make_pkg(tmp_path, "torchycore", "import torch\n")
    v = layering.check_module("torchycore", layering.HEAVY, [str(tmp_path)])
    assert [x.rule for x in v] == ["torch"]


def test_layering_dash(tmp_path):
    """bgrl.dash sits on top: nothing imports it (framework packages or
    games, T8), and it is torch-free at module scope."""
    for pkg, rule in layering.LAYER_RULES.items():
        if pkg != "bgrl.dash":
            assert "bgrl.dash" in rule, pkg
    assert "bgrl.dash" in layering.GAME_FORBIDDEN
    assert "torch" in layering.LAYER_RULES["bgrl.dash"]
    # an analysis-like package importing bgrl.dash is reported
    _make_pkg(tmp_path, "fakeanalysis", "import bgrl.dash.cli\n")
    v = layering.check_module("fakeanalysis", layering.LAYER_RULES["bgrl.analysis"],
                              [str(tmp_path)])
    assert [x.rule for x in v] == ["bgrl.dash"]
    # a game module importing bgrl.dash fails T8's rule set
    _make_pkg(tmp_path, "fakegame", "import bgrl.core\nimport bgrl.dash\n")
    v = layering.check_module("fakegame", layering.GAME_FORBIDDEN, [str(tmp_path)])
    assert "bgrl.dash" in [x.rule for x in v]
    # bgrl.dash itself (every submodule) pulls in no torch at module scope
    assert layering.check_module("bgrl.dash", layering.LAYER_RULES["bgrl.dash"]) == []


def test_import_failure_raises(tmp_path):
    _make_pkg(tmp_path, "brokencore", "raise RuntimeError('boom')\n")
    with pytest.raises(ImportError, match="boom"):
        layering.imported_modules("brokencore", [str(tmp_path)])
