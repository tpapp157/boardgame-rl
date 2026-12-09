"""Gallery state sets: stratified sampling from real (toy
Goofspiel) shards, freezing with a stable content hash, verification with
diverged entries marked, (module, schema) keying, declared sets normalised."""

import json
import shutil
from collections import Counter

import pytest

from bgrl.core.dashdecl import DashDecl
from bgrl.core.errors import ConfigError
from bgrl.core.game import load_game
from bgrl.core.records import _new_state, move_to_json
from bgrl.dash import decl as D
from bgrl.dash import states as S
from bgrl.dash.meta import run_meta
from bgrl.dash.store import Store

from fixtures.analysis_toy import GOOF_REF, build_toy_run
from support.fixture_copy import copy_fixture

GOOF = load_game(GOOF_REF)


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return build_toy_run(tmp_path_factory.mktemp("states_runs"))


@pytest.fixture()
def store(tmp_path):
    return Store(tmp_path / "runs", "bgrl", override=tmp_path / "store").ensure()


def _plain_moves(n=None, seed=3, spec=None):
    """The first n plain moves of a Goofspiel game (the first legal move each
    time); n=None: the whole game (10 plies with 6 cards)."""
    st = _new_state(GOOF, spec or {"num_players": 2, "n_cards": 6}, seed, None)
    out = []
    while not st.is_terminal() and (n is None or len(out) < n):
        m = st.legal_moves()[0]
        out.append(m)
        st.apply(m)
    return out


def test_sample_stratified_counts(toy, store):
    meta = run_meta(toy.path)
    path, created, s = S.sample(store, meta)
    assert created and path.parent == S.sets_dir(store, meta.module, meta.schema_hash)
    assert not str(path).startswith(str(toy.path))             # never in the run dir
    es = s["entries"]
    assert len(es) == S.DEFAULT_N
    cells = Counter((e["meta"]["phase"], e["meta"]["progress"], e["meta"]["num_players"],
                     e["meta"]["family"]) for e in es)
    # Goofspiel: one phase, 2 players, one family -> early / late split evenly
    assert set(cells) == {("bid", "early", 2, "small"), ("bid", "late", 2, "small")}
    assert sorted(cells.values()) == [12, 12]
    assert len({e["name"] for e in es}) == len(es)
    assert s["source"]["shards"] and s["source"]["decisions"] > len(es)
    # every entry is a decision of the logged game, and replays
    assert all(r["status"] == "ok" for r in S.verify(GOOF, s))
    for e in es:
        assert len(e["moves"]) == e["meta"]["ply"]
        assert (e["meta"]["progress"] == "early") == (e["meta"]["ply"] / e["meta"]["plies"] < 0.5)
    # --per: k per cell
    _p, _c, s2 = S.sample(store, meta, per=3, seed=1)
    assert len(s2["entries"]) == 6 and s2["label"] == "per3_s1"
    # strata subset: progress only -> 2 cells
    s3 = S.stratified_set(meta, GOOF, n=5, strata=("progress",), seed=2)
    assert sorted(Counter(e["meta"]["progress"] for e in s3["entries"]).values()) == [2, 3]
    with pytest.raises(ConfigError, match="unknown strata"):
        S.stratified_set(meta, GOOF, strata=("colour",))


def test_freeze_hash_stable(toy, store):
    meta = run_meta(toy.path)
    p1, c1, s1 = S.sample(store, meta, n=8, seed=4)
    p2, c2, s2 = S.sample(store, meta, n=8, seed=4)
    assert c1 and not c2 and p1 == p2 and s1["hash"] == s2["hash"]    # frozen, kept
    again = S.stratified_set(meta, GOOF, n=8, seed=4)                  # drawn anew
    assert again["hash"] == s1["hash"]           # same draw: same hash, whenever it was made
    assert S.stratified_set(meta, GOOF, n=8, seed=5)["hash"] != s1["hash"]
    assert S.read_set(p1)["hash"] == S.set_hash(S.read_set(p1))
    # a hand-edited file is read but flagged
    d = json.loads(p1.read_text(encoding="utf-8"))
    d["entries"][0]["seed"] += 1
    p1.write_text(json.dumps(d), encoding="utf-8")
    assert S.read_set(p1)["hash_mismatch"]


def test_diverged_entry_marked(toy, store):
    meta = run_meta(toy.path)
    _p, _c, s = S.sample(store, meta, n=4, seed=6)
    s = json.loads(json.dumps(s))
    good, bad, term, lab = (dict(e) for e in s["entries"][:4])
    # an illegal move at ply 1
    full = _plain_moves()
    bad_moves = S._engine_moves(GOOF, good["spec"], 3, full[:2])[1]
    bad_moves[1][1] = move_to_json(("nonsense", 99))
    bad.update(seed=3, moves=bad_moves)
    # a terminal position: no decision left
    term.update(seed=3, spec={"num_players": 2, "n_cards": 6},
                moves=S._engine_moves(GOOF, {"num_players": 2, "n_cards": 6}, 3, full)[1])
    # a label naming a move that is not legal there
    lab["labels"] = {"suspect": [move_to_json(("nonsense", 1))], "note": "x"}
    s["entries"] = [good, bad, term, lab]
    rows = {r["name"]: r for r in S.verify(GOOF, s)}
    assert rows[good["name"]]["status"] == "ok" and not rows[good["name"]]["warnings"]
    assert rows[bad["name"]]["status"] == "diverged" and rows[bad["name"]]["ply"] == 1
    assert rows[term["name"]]["status"] == "diverged" and "terminal" in rows[term["name"]][
        "reason"]
    assert rows[lab["name"]]["status"] == "ok" and rows[lab["name"]]["warnings"]


def test_module_schema_keying(toy, store, tmp_path):
    meta = run_meta(toy.path)
    p, _c, _s = S.sample(store, meta, n=4, seed=7)
    assert S.sets_dir(store, meta.module, meta.schema_hash) != \
        S.sets_dir(store, meta.module, "f" * 16)
    assert S.sets_dir(store, meta.module, meta.schema_hash) != \
        S.sets_dir(store, "other.mod:GAME", meta.schema_hash)
    listed = S.list_sets(store, meta)
    assert [x["path"] for x in listed] == [str(p)]
    # a set of another module or schema dropped in the same place is not offered
    other = json.loads(p.read_text(encoding="utf-8"))
    other["schema_hash"] = "e" * 16
    (p.parent / "stratified_other.json").write_text(json.dumps(other), encoding="utf-8")
    other["schema_hash"], other["module"] = meta.schema_hash, "other.mod:GAME"
    (S.user_dir(store)).mkdir(parents=True, exist_ok=True)
    (S.user_dir(store) / "mine.json").write_text(json.dumps(other), encoding="utf-8")
    assert [x["path"] for x in S.list_sets(store, meta)] == [str(p)]
    # a user set of this module and schema is
    other["module"] = meta.module
    (S.user_dir(store) / "mine.json").write_text(json.dumps(other), encoding="utf-8")
    assert len(S.list_sets(store, meta)) == 2


def test_declared_sets_normalised(toy, store, monkeypatch):
    meta = run_meta(toy.path)
    spec = {"num_players": 2, "n_cards": 6}
    plain = _plain_moves(3)
    paired = S._engine_moves(GOOF, spec, 3, plain)[1]
    declared = [
        {"name": "opening", "spec": spec, "seed": 3, "moves": [move_to_json(m) for m in plain],
         "labels": {"suspect": [move_to_json(plain[0])], "note": "kept as given"}},
        (spec, 3, paired),                                  # tuple form, seats given
    ]
    es = S.normalise_declared(GOOF, declared)
    assert [e["name"] for e in es] == ["opening", "state_001"]
    assert es[0]["moves"] == paired == es[1]["moves"]       # seats filled in by replay
    assert es[0]["labels"] == {"suspect": [move_to_json(plain[0])], "note": "kept as given"}
    with pytest.raises(ConfigError, match="does not replay"):
        S.normalise_declared(GOOF, [{"spec": spec, "seed": 3, "moves": [["nonsense"]]}])
    with pytest.raises(ConfigError, match="duplicate"):
        S.normalise_declared(GOOF, [declared[0], declared[0]])
    with pytest.raises(ConfigError, match="missing"):
        S.normalise_declared(GOOF, [{"spec": spec}])
    # freeze through the game's declaration (a callable here)
    fake = D.Decl(meta.game, dash=DashDecl.from_value({"states": lambda: declared}),
                  declared=True)
    monkeypatch.setattr(D, "decl_for", lambda game: fake)
    p, created = S.freeze_declared(store, meta, GOOF)
    p2, created2 = S.freeze_declared(store, meta, GOOF)
    assert created and not created2 and p == p2 and p.name.startswith("labelled_declared_")
    s = S.read_set(p)
    assert s["set_kind"] == "labelled" and len(s["entries"]) == 2
    assert all(r["status"] == "ok" for r in S.verify(GOOF, s))
    # no declaration: nothing to freeze
    monkeypatch.setattr(D, "decl_for", lambda game: D.Decl(meta.game))
    assert S.freeze_declared(store, meta, GOOF) == (None, False)


def test_pruned_shards_say_why(toy, tmp_path, store):
    root = tmp_path / "copy"
    copy_fixture(toy.path, root / "toy")
    shutil.rmtree(root / "toy" / "experience")
    (root / "toy" / "experience").mkdir()
    with pytest.raises(ConfigError, match="no experience shard"):
        S.sample(store, run_meta(root / "toy"))


def test_states_cli(toy, tmp_path, monkeypatch, capsys):
    """sample / list / verify / freeze through bgrl-dash, store in tmp."""
    from bgrl.dash import cli
    monkeypatch.setenv("BGRL_DASH_STORE", str(tmp_path / "store"))
    base = ["--game", "bgrl", "--runs-root", str(toy.runs_root)]
    assert cli.main(["states", "sample", "toy", "--n", "6", "--json", *base]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["created"] and out["n"] == 6 and str(tmp_path / "store") in out["path"]
    assert cli.main(["states", "list", "toy", *base]) == 0
    assert "stratified" in capsys.readouterr().out
    assert cli.main(["states", "verify", "toy", *base]) == 0
    assert "6/6 ok" in capsys.readouterr().out
    assert cli.main(["states", "freeze", "toy", *base]) == 0          # Goofspiel declares none
    assert "declares no states" in capsys.readouterr().out
    assert cli.main(["states", "sample", "nope", *base]) == 2


def test_pick_covers_every_phase_before_finer_strata():
    """48 cells (4 phases x 2 progress x 3 sizes x 2 families) and n = 24:
    each phase gets 6, each (phase, progress) 3, each size within it 1 --
    not the first 24 cells in sort order."""
    cands = [{"phase": ph, "progress": pr, "num_players": n, "family": f"{n}p{a}"}
             for ph in ("auction", "build", "initial_auction", "main")
             for pr in ("early", "late") for n in (3, 4, 5) for a in ("", "_aug")
             for _ in range(5)]
    for seed in range(5):
        idx = S.pick(cands, S.STRATA, n=24, per=None, seed=seed)
        assert len(idx) == len(set(idx)) == 24
        by = Counter(cands[i]["phase"] for i in idx)
        assert set(by.values()) == {6} and len(by) == 4
        assert set(Counter((cands[i]["phase"], cands[i]["progress"]) for i in idx).values()) \
            == {3}
        assert set(Counter((cands[i]["phase"], cands[i]["progress"], cands[i]["num_players"])
                           for i in idx).values()) == {1}
    # a phase with only 2 candidates gives the rest of its share to the others
    short = [c for c in cands if c["phase"] != "main"] + \
        [{"phase": "main", "progress": "early", "num_players": 3, "family": "3p"}] * 2
    idx = S.pick(short, S.STRATA, n=24, per=None, seed=0)
    by = Counter(short[i]["phase"] for i in idx)
    assert len(idx) == 24 and by["main"] == 2 and sorted(by.values()) == [2, 7, 7, 8]
