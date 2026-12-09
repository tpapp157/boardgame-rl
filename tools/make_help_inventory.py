"""List every dashboard help text for review: the one registry
bgrl/dash/helptext.py, plus which row headers and group names get an info
icon (curves.GROUP_HELP, compare.GROUP_HELP, the Studies health rows).

  python -I tools/make_help_inventory.py              # to stdout
  python -I tools/make_help_inventory.py --out FILE   # to a file
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bgrl.dash import helptext as H  # noqa: E402
from bgrl.dash.views import compare as CMP  # noqa: E402
from bgrl.dash.views import curves as CUR  # noqa: E402

# row headers and group names WITHOUT an icon, and why (the ones with an
# icon come from the views' own tables)
CURVES_GROUPS_PLAIN = {
    "Self-play": "plain word; the keys inside carry their own icons",
    "Learner": "plain word",
    "Strength": "plain word; the Strength view explains the ratings",
    "Throughput": "plain word",
    "GPU": "plain word",
    "Other": "plain word: keys no rule groups",
}
STUDIES_ROWS = (("Games", None), ("Truncated", "studies.row.truncated"),
                ("Median length", "studies.row.median_length"), ("Ties", None))
STUDIES_PLAIN = {"Games": "plain word", "Ties": "plain word; the value says 'of finished games'"}
COMPARE_GROUPS_PLAIN = {
    "model": "plain word: network settings",
    "rules": "plain words",
    "learner": "plain word",
    "eval": "plain word",
    "other": "plain word",
}
BORDERLINE = {
    "curves.group.value": "'Value' alone is ambiguous: the value head, not a metric's value",
    "studies.row.median_length": "says which two lengths the row gives: turns and decisions",
    "compare.group.module": "a framework term: the game package module",
}
OTHER_ROWS_PLAIN = [
    ("Compare 'What differs' facet rows", "the run file's own config keys, named as in the run "
     "file (data, not page names)"),
    ("Compare 'Lineage and code' rows (lineage, bgrl / game code, description)",
     "explained once by the group's icon"),
    ("Compare head-to-head rows", "run names (data)"),
    ("Health matrix rows", "run names (data)"),
    ("Cycling anchor-table rows", "anchor names (fair share vs a named bot; data, with the key "
     "on hover)"),
    ("Gallery value rows", "value stream names the game declares (data)"),
]

W = 96


def row(kind, id_, text):
    why = H.LONG_OK.get(id_)
    head = f"{id_}  [{kind}; {H.sentences(text)} sent., {len(text)} ch]"
    body = textwrap.fill(text, W, initial_indent="    ", subsequent_indent="    ")
    return head + "\n" + body + (f"\n    ALLOWED LONGER: {why}" if why else "")


def decision(name, id_, why=""):
    mark = f"icon     {id_}" if id_ else "no icon"
    why = why or BORDERLINE.get(id_ or "", "")
    return f"  {name:<22} {mark}" + (f"  ({why})" if why else "")


def icon_lines() -> list[str]:
    out = ["", "---- row headers and group names " + "-" * 44, "",
           "An icon only where the name does not explain itself (technical term,",
           "abbreviation, framework concept). Borderline choices say why.", "",
           "Curves picker groups:"]
    for g in [*CUR.GROUP_HELP, *CURVES_GROUPS_PLAIN]:
        hid = CUR.GROUP_HELP.get(g)
        out.append(decision(g, hid[1:] if hid else None, CURVES_GROUPS_PLAIN.get(g, "")))
    out += ["", "Studies: a study's Health card rows:"]
    out += [decision(n, i, STUDIES_PLAIN.get(n, "")) for n, i in STUDIES_ROWS]
    out += ["", "Compare: 'What differs' group rows:"]
    from bgrl.dash import facets
    for g, label in facets.GROUP_LABELS.items():
        out.append(decision(label, CMP.GROUP_HELP.get(g), COMPARE_GROUPS_PLAIN.get(g, "")))
    out.append(decision("Lineage and code", "compare.group.lineage"))
    out += ["", "Compare: matched-budget table:",
            "  area rows              icon     health.area.<area> (the same text as on Health)",
            "  metric rows            icon     health.sub.<id> (each row is a Health chart: the",
            "                                  same text as its icon there; a metric reads the",
            "                                  same wherever it appears)",
            "", "Other row headers, no icon:"]
    out += [f"  {n}: {w}" for n, w in OTHER_ROWS_PLAIN]
    return out


def inventory() -> str:
    views: dict[str, list] = {}
    for k, t in H.UI.items():
        views.setdefault(k.split(".")[0], []).append((k, t))
    n_ui, n_m, n_p = len(H.UI), len(H.METRICS), len(H.PREFIXES)
    lines = [
        "DASHBOARD HELP TEXT INVENTORY (generated from bgrl/dash/helptext.py)",
        "=" * 78,
        "",
        "Every info icon on the dashboard shows one of these texts. Edit",
        "bgrl/dash/helptext.py (the one source), then run this tool again.",
        "",
        f"Items: {n_ui + n_m + n_p} ({n_ui} page items, {n_m} metric keys, {n_p} key families).",
        f"Rule: at most {H.MAX_SENTENCES} sentences and {H.MAX_CHARS} characters.",
        f"Allowed to be longer: {len(H.LONG_OK)}"
        + "".join(f"\n  - {k}: {v}" for k, v in H.LONG_OK.items()),
        "",
        "Ids: common.* are shared columns; health.area.* / health.sub.* / health.extra.*",
        "are the Health areas, their charts (each with its own icon) and extras.",
        "A game's own declared metrics and figures carry their own help texts",
        "(GameHooks.dash); they are not listed here.",
    ]
    lines += icon_lines()
    lines.append("")
    for v in sorted(views):
        lines += ["", f"---- page items: {v} " + "-" * (60 - len(v)), ""]
        lines += [row("page", k, t) for k, t in sorted(views[v])]
    lines += ["", "---- metric keys " + "-" * 60, ""]
    lines += [row("metric", k, t) for k, t in sorted(H.METRICS.items())]
    lines += ["", "---- key families (prefix rules; first match wins) " + "-" * 26, ""]
    lines += [row("family", p + "*", t) for p, t in H.PREFIXES]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, help="write to this file instead of stdout")
    a = ap.parse_args(argv)
    text = inventory()
    if a.out is None:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stdout.write(text)
    else:
        a.out.write_text(text, encoding="utf-8", newline="\n")
        print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
