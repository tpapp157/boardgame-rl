"""Dead-link check for bgrl's markdown: relative file
links and #anchors (GitHub heading slugs). Prints one line per broken link;
exit 1 if any. Usage: python -I tools/check_doc_links.py [ROOT] (default:
the bgrl project root). tests/unit/test_doc_links.py runs it."""
import re
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
FENCE = re.compile(r"^```")


def slug(h: str) -> str:
    h = re.sub(r"`", "", h.strip().lower())
    h = re.sub(r"[^\w\- ]", "", h)          # keeps letters, digits, _, -, space
    return h.replace(" ", "-")


def anchors(p: Path) -> set[str]:
    out, seen, fence = set(), {}, False
    for line in p.read_text(encoding="utf-8").splitlines():
        if FENCE.match(line):
            fence = not fence
            continue
        if fence:
            continue
        m = re.match(r"^#{1,6}\s+(.*)$", line)
        if m:
            s = slug(m.group(1))
            n = seen.get(s, 0)
            out.add(s if n == 0 else f"{s}-{n}")
            seen[s] = n + 1
    return out


SKIP = {"node_modules", ".pytest_cache", "build", "dist", ".git"}


def check(root: Path) -> list[str]:
    files = [p for p in root.rglob("*.md") if not SKIP & set(p.parts)]
    cache: dict[Path, set[str]] = {}
    out = []
    for f in sorted(files):
        out += _check_file(root, f, cache)
    return out


def _check_file(root: Path, f: Path, cache: dict) -> list[str]:
    out = []
    fence = False
    for i, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE.match(line):
            fence = not fence
            continue
        if fence:
            continue
        for m in LINK.finditer(line):
            url = m.group(1)
            if re.match(r"^[a-z]+:", url):
                continue
            path, _, frag = url.partition("#")
            target = (f.parent / path).resolve() if path else f.resolve()
            if not target.exists():
                out.append(f"{f.relative_to(root)}:{i}: missing file {url}")
                continue
            if frag and target.suffix == ".md":
                a = cache.setdefault(target, anchors(target))
                if frag not in a:
                    out.append(f"{f.relative_to(root)}:{i}: missing anchor {url}")
    return out


if __name__ == "__main__":
    broken = check(ROOT)
    for b in broken:
        print(b)
    print(f"{len(broken)} broken link(s)")
    sys.exit(1 if broken else 0)
