"""A GameHooks.dash declaration for the Game tab tests, written against the
fixture runs' logged keys (tests/fixtures/dash/runs), plus the declared
functions it names (one of them fails on purpose). The functions use
DeclCtx v2 (ctx.series, no ctx.tables).

DASH_SLOW: a panels-free declaration with a slow metric, a figure that
outlives a short time-out and a v1 function reading ctx.tables."""

import threading
import time

DASH = {
    "panels": [
        {"id": "premiums", "title": "Auction premiums", "kind": "line",
         "series": ["game_diag.premium_*"], "split_by": "num_players",
         "thresholds": [0, {"value": 2.5, "label": "high"}],
         "help": "Premium over list price per table size."},
        {"id": "seat_fair", "title": "First seat", "tab": "health", "kind": "line",
         "series": ["game_diag.first_seat_win"], "split_by": "num_players"},
        {"id": "typo", "title": "Typo", "kind": "line",
         "series": ["game_diag.premium_initail"]},
        {"id": "diag_bar", "kind": "bar", "series": ["game_diag.turns", "game_diag.builds"]},
        {"id": "diag_heat", "kind": "heatmap", "series": ["game_diag.premium_*"]},
        {"id": "diag_table", "kind": "table", "series": ["game_diag.turns"]},
        {"id": "diag_stat", "kind": "stat", "series": ["game_diag.winner_money"]},
        {"id": "by_phase", "kind": "stacked", "series": ["per_phase.decisions_frac"],
         "split_by": "phase", "x": "cycle"},
    ],
    "labels": {"game_diag.first_seat_win": {"label": "first seat wins", "kind":
                                            "per_seat_share"},
               "game_diag.winner_money": {"label": "winner money", "unit": "£",
                                          "kind": "game_units"},
               "game_diag.nothing_*": "never logged"},
    "passive": ["pass", "build/stop"],
    "rules": {"rule_keys": ["params.div_rounding", "params.layout*", "game.*"],
              "shares_rules_with": ["hexrailway.game", "hexrailway.game3"]},
    "metrics": {"turns_table": "fixtures.dash.decl_game:turns_table",
                "broken": "fixtures.dash.decl_game:broken"},
    "figures": {"svg_box": "fixtures.dash.decl_game:svg_box",
                "plotly_line": "fixtures.dash.decl_game:plotly_line"},
}


# the same declaration with metrics / figures in the dict form
# (title, help, column help) next to the plain 'module:fn' form
TURNS_HELP = "Turns each round took, per cycle; shorter means faster play."
TURNS_COL_HELP = "Average turns per round in that cycle."
SVG_HELP = "A one-line box naming the run."
DASH_HELP = {
    **DASH,
    "metrics": {"turns_table": {"fn": "fixtures.dash.decl_game:turns_table",
                                "title": "Turns per cycle", "help": TURNS_HELP,
                                "columns": {"turns": TURNS_COL_HELP}},
                "broken": "fixtures.dash.decl_game:broken"},
    "figures": {"svg_box": {"fn": "fixtures.dash.decl_game:svg_box", "help": SVG_HELP},
                "plotly_line": "fixtures.dash.decl_game:plotly_line"},
}


def turns_table(ctx):
    return [{"cycle": r["cycle"], "turns": r["value"]} for r in ctx.series("game_diag.turns")]


def broken(ctx):
    raise ValueError("this metric always fails")


def svg_box(ctx):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><text>{ctx.run}</text></svg>'


def plotly_line(ctx):
    rows = ctx.series("game_diag.turns")
    return {"data": [{"type": "scatter", "x": [r["step"] for r in rows],
                      "y": [r["value"] for r in rows]}], "layout": {}}


# ---- slow, hanging and v1 functions ---------------------------------------------------------
SLOW_S = 0.8                      # slow_table's run time (under the time-out)
HANG_S = 4.0                      # hangs' run time (past the time-out)
TIMEOUT_S = 1.5
CALLS = {"slow_table": 0, "hangs": 0, "turns_table": 0}
RELEASE = threading.Event()       # set: hangs returns at once (tests clean up)

DASH_SLOW = {
    "timeout_s": TIMEOUT_S,
    "metrics": {"slow_table": "fixtures.dash.decl_game:slow_table",
                "turns_table": "fixtures.dash.decl_game:counted_turns",
                "uses_tables": "fixtures.dash.decl_game:uses_tables"},
    "figures": {"hangs": "fixtures.dash.decl_game:hangs"},
}


def slow_table(ctx):
    CALLS["slow_table"] += 1
    time.sleep(SLOW_S)
    return [{"run": ctx.run, "keys": len(ctx.keys("game_diag.*"))}]


def counted_turns(ctx):
    CALLS["turns_table"] += 1
    return turns_table(ctx)


def hangs(ctx):
    CALLS["hangs"] += 1
    RELEASE.wait(HANG_S)
    return {"data": [], "layout": {}}


def uses_tables(ctx):
    cyc = ctx.tables["cycles"]                       # DeclCtx v1: removed
    return [{"n": len(cyc["cycle"])}]
