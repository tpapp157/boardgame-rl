"""Facets (what differs, grouped), seed groups and the comparability
class of a pair of runs, declared and undeclared."""

from pathlib import Path
from types import SimpleNamespace

from bgrl.core.dashdecl import RulesDecl
from bgrl.dash import facets as F
from bgrl.dash.meta import list_runs
from bgrl.dash.scope import resolve_scope

RUNS = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "runs"


def _meta(module="toy.game:GAME", schema="s1", changed=(), **cfg):
    base = {"learner.lr": 1e-3, "learner.seed": 1, "model.width": 64, "eval.families": ["3p"],
            "selfplay.specs.0.family": "3p", "selfplay.specs.0.gen": "classic",
            "selfplay.specs.0.weight": 1.0, "selfplay.specs.0.params.num_players": 3,
            "actors": 8, "train.device": "cuda", "retention.keep": 5}
    base.update(cfg)
    base = {k: v for k, v in base.items() if v is not None}
    return SimpleNamespace(module=module, schema_hash=schema, config=base,
                           changed_keys=list(changed))


def test_facets_fixture_runs():
    metas = {m.run_id: m for m in list_runs(RUNS, resolve_scope("hexrailway"))}
    assert set(metas) == {"hx_ts_mixaug", "hx_v1_3p"}
    fs = {f.key: f for f in F.facets(metas, "hexrailway")}
    assert fs["module"].values == {"hx_ts_mixaug": "game3:GAME_V3", "hx_v1_3p": "game:GAME"}
    assert fs["module"].group == "module" and list(fs)[0] == "module"     # module first
    mix = fs["specs.mix"].values
    assert mix["hx_v1_3p"] == "3p 1" and "4p_aug (aug)" in mix["hx_ts_mixaug"]
    assert fs["specs.table_sizes"].values == {"hx_ts_mixaug": "3, 4, 5", "hx_v1_3p": "3"}
    assert fs["specs.mix"].group == "specs" and F.label_of("specs.mix") == "self-play mix"
    # the spec list is never shown index by index; seeds and noise are not facets
    assert not any(k.startswith("selfplay.specs.") for k in fs)
    assert not any("seed" in k for k in fs)
    groups = [f.group for f in fs.values()]
    assert groups == sorted(groups, key=F.GROUPS.index)


def test_facets_noise_and_changed_mid_run():
    metas = {"a": _meta(actors=8, **{"train.device": "cuda"}),
             "b": _meta(actors=16, changed=["learner.lr"], **{"train.device": "cpu",
                                                              "learner.lr": 3e-4})}
    fs = {f.key: f for f in F.facets(metas)}
    assert set(fs) == {"learner.lr"}                       # actors / device are noise
    assert fs["learner.lr"].changed == {"a": False, "b": True}
    assert F.facets({"a": metas["a"]}) == []               # one run: nothing differs


def test_seed_groups():
    metas = {"r1": _meta(**{"learner.seed": 1}), "r2": _meta(**{"learner.seed": 2}),
             "r3": _meta(**{"learner.seed": 3, "learner.lr": 5e-4}),
             "r4": _meta(module="toy.other:GAME", **{"learner.seed": 4})}
    gs = F.seed_groups(metas)
    assert len(gs) == 1 and gs[0].runs == ["r1", "r2"] and gs[0].label == "r1 ×2"
    assert gs[0].seeds == {"r1": {"learner.seed": 1}, "r2": {"learner.seed": 2}}
    assert F.single_seed_note(metas) is None
    assert "one seed per configuration" in F.single_seed_note({k: metas[k] for k in ("r1", "r3")})
    assert F.single_seed_note({"r1": metas["r1"]}) is None    # nothing to compare


def test_comparability_matrix():
    a = _meta()
    # learner / model / seating / curriculum differences: same module -> H2H
    assert F.comparability(a, _meta(**{"learner.lr": 1.0, "model.width": 9})).cls == F.H2H
    # another module (undeclared) -> ANCHOR; another encoder schema -> ANCHOR
    c = F.comparability(a, _meta(module="toy.game:GAME_V2"))
    assert c.cls == F.ANCHOR and "another module" in c.reason
    assert F.comparability(a, _meta(schema="s2")).cls == F.ANCHOR
    # the table-size MIX is not a rule: 3p vs 3p+4p compares at 3p
    mix = _meta(**{"selfplay.specs.1.family": "4p", "selfplay.specs.1.weight": 0.5,
                   "selfplay.specs.1.params.num_players": 4})
    c = F.comparability(a, mix)
    assert c.cls == F.H2H and c.shared_ns == (3,)
    # no shared table size -> NONE
    four = _meta(**{"selfplay.specs.0.params.num_players": 4, "selfplay.specs.0.family": "4p"})
    assert F.comparability(a, four).cls == F.NONE
    # a spec param difference: undeclared -> every param is a rule -> NONE
    lay = _meta(**{"selfplay.specs.0.params.layout": "big"})
    c = F.comparability(a, lay)
    assert c.cls == F.NONE and "layout" in c.rule_diffs
    # declared: layout is not among the rule keys -> H2H again
    decl = RulesDecl(rule_keys=("div_*",))
    assert F.comparability(a, lay, rules_a=decl, rules_b=decl).cls == F.H2H
    assert F.comparability(a, _meta(**{"selfplay.specs.0.params.div_rounding": "up"}),
                           rules_a=decl).cls == F.NONE
    # game.* keys: undeclared -> rules
    assert F.comparability(a, _meta(**{"game.board": "x"})).cls == F.NONE
    # modules: a declaration listing the other module -> ANCHOR; not listing -> NONE
    v2 = _meta(module="toy.game:GAME_V2")
    share = RulesDecl(shares_rules_with=("game:GAME_V2",))
    assert F.comparability(a, v2, rules_a=share, pkg="toy").cls == F.ANCHOR
    assert F.comparability(a, v2, rules_a=RulesDecl(shares_rules_with=("game3",)),
                           pkg="toy").cls == F.NONE
    # the matrix is symmetric and covers every pair
    m = F.matrix({"a": a, "mix": mix, "v2": v2})
    assert m["a"]["mix"] == m["mix"]["a"] and m["a"]["v2"]["cls"] == F.ANCHOR
    assert set(m["v2"]) == {"a", "mix"}
