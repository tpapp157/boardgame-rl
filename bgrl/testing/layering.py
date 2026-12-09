"""Import-layering check (conformance T8).

Each package is imported -- with every submodule -- in a FRESH interpreter,
and the modules it pulled into sys.modules are compared against what its
layer may not import at module scope. A fresh process matters: inside the
test process torch is usually already imported, which would hide a
violation.

Layers: core <- learn <- nn <- runtime <- eval <- analysis <- dash; render
depends on core only; play on core + render (nn.local lazily); games on core
only. bgrl.dash (the training dashboard) may import every layer but NOTHING
imports it, and it stays torch-free at module scope (its checkpoint jobs
import bgrl.nn lazily).
Lazy imports inside functions are allowed and not seen here; that is how
eval reaches play.external and play reaches nn.local.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass

HEAVY = ("torch", "scipy", "sklearn", "keras", "tensorflow")

_ABOVE = {
    # package: framework layers it must not import at module scope
    "bgrl.core": ("bgrl.learn", "bgrl.nn", "bgrl.runtime", "bgrl.eval",
                  "bgrl.analysis", "bgrl.render", "bgrl.play", "bgrl.dash"),
    "bgrl.learn": ("bgrl.nn", "bgrl.runtime", "bgrl.eval", "bgrl.analysis",
                   "bgrl.render", "bgrl.play", "bgrl.dash"),
    "bgrl.nn": ("bgrl.runtime", "bgrl.eval", "bgrl.analysis", "bgrl.render",
                "bgrl.play", "bgrl.dash"),
    "bgrl.runtime": ("bgrl.eval", "bgrl.analysis", "bgrl.render",
                     "bgrl.play", "bgrl.dash"),
    "bgrl.eval": ("bgrl.analysis", "bgrl.render", "bgrl.play", "bgrl.dash"),
    "bgrl.render": ("bgrl.learn", "bgrl.nn", "bgrl.runtime", "bgrl.eval",
                    "bgrl.analysis", "bgrl.play", "bgrl.dash"),
    "bgrl.play": ("bgrl.learn", "bgrl.nn", "bgrl.runtime", "bgrl.eval",
                  "bgrl.analysis", "bgrl.dash"),
    "bgrl.games": ("bgrl.learn", "bgrl.nn", "bgrl.runtime", "bgrl.eval",
                   "bgrl.analysis", "bgrl.render", "bgrl.play", "bgrl.dash"),
    "bgrl.testing": ("bgrl.runtime", "bgrl.eval", "bgrl.analysis",
                     "bgrl.render", "bgrl.play", "bgrl.dash"),
    "bgrl.analysis": ("bgrl.dash",),
    "bgrl.dash": (),
}

# Which packages must stay free of heavy (torch & co.) imports at module
# scope. nn is torch by definition; analysis may import anything. runtime,
# eval and play keep torch inside server / learner / LocalInference entry
# points, imported lazily; dash inside its checkpoint jobs.
_TORCH_FREE = ("bgrl.core", "bgrl.learn", "bgrl.runtime", "bgrl.eval",
               "bgrl.render", "bgrl.play", "bgrl.games", "bgrl.testing",
               "bgrl.dash")

LAYER_RULES: dict[str, tuple[str, ...]] = {
    pkg: tuple(above) + (HEAVY if pkg in _TORCH_FREE else ())
    for pkg, above in _ABOVE.items()
}

_PROBE = r"""
import importlib, json, pkgutil, sys
sys.path[:0] = json.loads(sys.argv[2])
name = sys.argv[1]
mod = importlib.import_module(name)
if hasattr(mod, '__path__'):
    for info in pkgutil.walk_packages(mod.__path__, name + '.'):
        importlib.import_module(info.name)
print(json.dumps(sorted(sys.modules)))
"""


@dataclass(frozen=True)
class Violation:
    package: str
    imported: str
    rule: str

    def __str__(self) -> str:
        return f"{self.package} imports {self.imported} (forbidden: {self.rule})"


def imported_modules(module: str, extra_path: list[str] | None = None,
                     timeout: float = 120.0) -> list[str]:
    """Import `module` and all its submodules in a fresh `python -I` and
    return the sorted names in sys.modules afterwards."""
    paths = [os.path.abspath(p) for p in (extra_path or [])]
    paths.append(_project_root())
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", _PROBE, module, json.dumps(paths)],
        capture_output=True, text=True, timeout=timeout, env=env)
    if proc.returncode != 0:
        raise ImportError(f"importing {module} failed in a fresh "
                          f"interpreter:\n{proc.stderr.strip()}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def check_module(module: str, forbidden: tuple[str, ...],
                 extra_path: list[str] | None = None) -> list[Violation]:
    """Violations of `forbidden` (module names or dotted prefixes) when
    `module` is imported. Used for bgrl packages and for game modules
    (conformance T8)."""
    loaded = imported_modules(module, extra_path)
    out = []
    for rule in forbidden:
        for name in loaded:
            if name == rule or name.startswith(rule + "."):
                out.append(Violation(module, name, rule))
                break                       # one report per rule
    return out


def check_framework(packages: tuple[str, ...] | None = None) -> list[Violation]:
    """Run LAYER_RULES over the framework's own packages."""
    out: list[Violation] = []
    for pkg in packages or tuple(LAYER_RULES):
        out.extend(check_module(pkg, LAYER_RULES[pkg]))
    return out


GAME_FORBIDDEN = HEAVY + tuple(p for p in _ABOVE if p not in
                               ("bgrl.core", "bgrl.games", "bgrl.testing"))
"""A game module + bgrl.core may pull in none of these (T8). Render and
play hooks are imported lazily by the interactive layer."""


def _project_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))))


def main() -> int:
    violations = check_framework()
    for v in violations:
        print(f"LAYERING: {v}")
    if not violations:
        print(f"layering OK ({len(LAYER_RULES)} packages)")
    return 1 if violations else 0


if __name__ == "__main__":
    sys.exit(main())
