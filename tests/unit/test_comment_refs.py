"""Shipped files stand on their own: no comment, docstring, message or doc
page points to planning documents, internal task ids or specific
commercial games. bgrl is game-agnostic; examples use the bundled toy
games or neutral names. CPU only, reads files only."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# What ships: the package, its tests and tools, the packaging files and the
# user documentation.
SCOPE = ["bgrl", "tests", "tools", "docs", ".github", "pyproject.toml", "README.md", "constraints.txt"]
SUFFIXES = {".py", ".js", ".css", ".html", ".toml", ".md", ".txt", ".json", ".jsonl", ".svg", ".cfg", ".yml"}
SKIP_DIRS = {"__pycache__", "impl", "examples_out"}
SKIP_FILES = {"FEEDBACK_BACKLOG.txt", "CHANGELOG.md"}
SKIP_PREFIXES = ("PATCH_NOTES_",)

TASK_IDS = (r"\b(?:DASH|PLAY|RT|NN|FB|EVAL|CORE|REND|BENCH|AN|LEARN|CONF|TOY|SETUP|PORT"
            r"|IG|BL|LC|AR|CL|EU|OWN|DR)-[A-Z]?\d+[a-z]?\b")
PLAN_FILES = r"IMPL_\d|FRAMEWORK_\d|FEEDBACK_BACKLOG|PATCH_NOTES_|ABLATION_M2|games_rl_review|_handoff"
GAMES = (r"(?i:irish[ _]?gauge|battle[ _]?line|lost[ _]?cities|memoir[ _]?44|ticket[ _]to[ _]ride"
         r"|cuba[ _]libre)|\bM44\b|\bTTR\b")
DECISIONS = r"\b[Oo]wner(?:'s)? (?:rule|decision|request|verdict|direction)"
# a developer's home folder in a recorded path; fixtures use 'player'
HOME_PATHS = r"\b[A-Za-z]:(?:\\{1,2}|/)Users(?:\\{1,2}|/)(?!player\b)\w+|/home/(?!player\b)\w+/"
PATTERN = re.compile("|".join((TASK_IDS, PLAN_FILES, GAMES, DECISIONS, HOME_PATHS)))

# (file, text on the line) pairs that may match: code that looks for these
# patterns on purpose.
ALLOWED = {
    ("tests/unit/dash/test_copy.py", "INTERNAL = re.compile"),
    # the user's own decisions about their game project
    ("docs/workflows/agent_workflow/templates/06_PROGRESS.txt", "owner decisions"),
}


def _files():
    me = Path(__file__).resolve()
    for name in SCOPE:
        p = ROOT / name
        paths = [p] if p.is_file() else sorted(p.rglob("*")) if p.is_dir() else []
        for f in paths:
            rel = f.relative_to(ROOT)
            if (not f.is_file() or f.resolve() == me or f.suffix not in SUFFIXES
                    or SKIP_DIRS & set(rel.parts) or f.name in SKIP_FILES
                    or f.name.startswith(SKIP_PREFIXES) or any(x.endswith(".egg-info") for x in rel.parts)):
                continue
            yield rel.as_posix(), f


def _allowed(rel, line):
    return any(rel == f and text in line for f, text in ALLOWED)


def test_no_internal_references():
    hits = []
    for rel, f in _files():
        for i, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            m = PATTERN.search(line)
            if m and not _allowed(rel, line):
                hits.append(f"{rel}:{i}: {m.group(0)!r} in {line.strip()[:120]}")
    assert not hits, f"{len(hits)} internal references:\n" + "\n".join(hits[:60])


def test_allowed_entries_still_needed():
    used = set()
    for rel, f in _files():
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            if PATTERN.search(line):
                used |= {(a, t) for a, t in ALLOWED if a == rel and t in line}
    assert ALLOWED == used, f"unused: {sorted(ALLOWED - used)}"


def test_pattern_catches_examples():
    for s in ("see IMPL_07 sec 4", "fixed in FB-15", "as in Irish Gauge", "battle_line",
              "owner decision", "FRAMEWORK_01_INTERFACES.txt", "DASH-13",
              r'"C:\\Users\\alice\\runs"', "/home/alice/runs"):
        assert PATTERN.search(s), s
    for s in ("a battle of lines", "the owner of the run", "TTRS", "FB 12", "lost_count",
              r'"C:\\Users\\player\\runs"'):
        assert not PATTERN.search(s), s
