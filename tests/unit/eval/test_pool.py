"""Pooling study ledgers with each game counted once
(ledger.read_pool / game_identity / PoolSpec; bgrl-eval ratings --pool).
Fixture: tests/fixtures/dash/ledgers/hx_tk_mini (recorded fixture): six real per-match studies, a *_tall concatenation of them and a
typed crossplay_ study."""

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from bgrl.core.errors import ConfigError
from bgrl.eval import cli
from bgrl.eval import ledger as L
from bgrl.eval import tournament as T
from support.fixture_copy import copy_fixture

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "dash" / "ledgers" / "hx_tk_mini"
MATCH = [f"hx_ts16_t{i}" for i in range(1, 7)]
GAME = "bgrl.games.goofspiel:GAME"          # any game with primary stream 'win'


def _rows(study: str) -> list[dict]:
    return L.read(FIX / study / L.LEDGER_NAME, merge_by_hash=False)


def test_identity_stable(tmp_path):
    a = _rows("hx_ts16_t1")
    tall = _rows("hx_ts16_tall")
    ids_a = [L.game_identity(r) for r in a]
    assert len(set(ids_a)) == len(a)                       # distinct games differ
    assert set(ids_a) <= {L.game_identity(r) for r in tall}
    # a copied row (other study name, other key order) keeps its identity
    r = dict(reversed(list(a[0].items())))
    r["study"] = "elsewhere"
    assert L.game_identity(r) == ids_a[0]
    # a different seat order is a different game
    r2 = json.loads(json.dumps(a[0]))
    r2["slots"][0]["seat"], r2["slots"][1]["seat"] = 1, 0
    assert L.game_identity(r2) != ids_a[0]
    # no moves_hash -> (study, game_idx), which a copy keeps
    r3 = {**a[0], "moves_hash": ""}
    assert L.game_identity(r3) == L.game_identity({**r3, "created": "x"})
    assert L.game_identity(r3) != L.game_identity({**r3, "game_idx": -1})


def test_tall_dir_detected_derived():
    rows, prov = L.read_pool(L.PoolSpec(roots=(str(FIX),)))
    st = {e["study"]: e for e in prov["dirs"]}
    assert st["hx_ts16_tall"]["status"] == "derived"
    assert st["hx_ts16_tall"]["dropped"] == st["hx_ts16_tall"]["rows"] == 25 * len(MATCH)
    union = {L.game_identity(r) for s in MATCH for r in _rows(s)}
    assert len(rows) == prov["unique"] == len(union)
    assert all(st[s]["status"] == "used" and st[s]["dropped"] == 0 for s in MATCH)
    head = L.format_provenance(prov)
    assert "derived: 1 dirs dropped" in head and "hx_ts16_tall" in head


def test_pool_dedupe_counts(tmp_path):
    # without derived detection the tall dir is read and every row deduplicated
    rows, prov = L.read_pool(L.PoolSpec(roots=(str(FIX),), exclude_derived=False))
    st = {e["study"]: e for e in prov["dirs"]}
    assert prov["rows"] == 25 * 12 and prov["unique"] == 25 * 6 == len(rows)
    assert prov["dropped"] == 25 * 6
    # path order: hx_ts16_t1..t6 come before hx_ts16_tall, which loses all
    assert st["hx_ts16_tall"]["status"] == "used" and st["hx_ts16_tall"]["unique"] == 0
    # two identical copies: one is derived, the other stays
    root = tmp_path / "eval"
    for name in ("copy_a", "copy_b"):
        copy_fixture(FIX / "hx_ts16_t1", root / name)
    rows, prov = L.read_pool(L.PoolSpec(roots=(str(root),)))
    assert sorted(e["status"] for e in prov["dirs"]) == ["derived", "used"]
    assert len(rows) == 25
    # rows marked duplicate_of pass through untouched (ratings.fit drops them)
    r0 = _rows("hx_ts16_t1")[0]
    d = root / "dup"
    d.mkdir()
    (d / L.LEDGER_NAME).write_text(json.dumps({**r0, "duplicate_of": 0}) + "\n")
    rows, prov = L.read_pool(L.PoolSpec(roots=(str(root),), include=("dup", "copy_a")))
    assert len(rows) == 26


def test_typed_studies_excluded(tmp_path):
    rows, prov = L.read_pool(L.PoolSpec(roots=(str(FIX),)))
    st = {e["study"]: e for e in prov["dirs"]}
    assert st["crossplay_ts15"]["status"] == "typed"
    assert st["crossplay_ts15"]["kind"] == "crossplay"
    assert not any(r["study"] == "crossplay_ts15" for r in rows)
    assert "typed: 1 dirs excluded" in L.format_provenance(prov)
    rows2, _ = L.read_pool(L.PoolSpec(roots=(str(FIX),), include_typed=("crossplay_*",)))
    assert len(rows2) == len(rows) + 25
    # a plan.json 'kind' makes any dir typed
    d = tmp_path / "ladder_x"
    copy_fixture(FIX / "hx_ts16_t2", d)
    (d / "plan.json").write_text(json.dumps({"kind": "heldout"}))
    assert L.study_kind(d) == "heldout"
    assert L.study_kind(FIX / "hx_ts16_t2") is None


def test_pool_spec_file(tmp_path):
    f = tmp_path / "ts16.json"
    f.write_text(json.dumps({"roots": [str(FIX)], "include": ["hx_ts16_t[1-3]"]}))
    spec = L.PoolSpec.load(f)
    assert spec.name == "ts16" and spec.include == ("hx_ts16_t[1-3]",)
    rows, prov = L.read_pool(spec)
    assert len(rows) == 75 and len(prov["dirs"]) == 3
    with pytest.raises(ConfigError, match="unknown pool field"):
        L.PoolSpec.from_dict({"roots": [], "inclde": ["x"]})
    with pytest.raises(ConfigError, match="list of strings"):
        L.PoolSpec.from_dict({"roots": "x"})
    # relative roots resolve against the pool file's directory
    (tmp_path / "rel.json").write_text(json.dumps({"roots": ["eval"]}))
    assert L.PoolSpec.load(tmp_path / "rel.json").roots == (str(tmp_path / "eval"),)


def _cli(*argv: str) -> dict:
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert cli.main(["ratings", *argv]) == 0
    return json.loads(buf.getvalue())


def test_cli_pool_matches_manual_concat_minus_dupes():
    common = ["--eval-root", str(FIX), "--game", GAME, "--json", "--n-boot", "20",
              "--anchor", "bot:investor"]
    got = _cli("--pool", "hx_ts16_*", *common)
    # by hand: every match ledger plus the tall copy, duplicates removed
    seen, manual = set(), []
    for s in MATCH + ["hx_ts16_tall"]:
        for r in _rows(s):
            k = (r["study"], r["game_idx"])
            if k not in seen:
                seen.add(k)
                manual.append(r)
    manual = L.merge_entrants(manual)
    want = T.jsonable_ratings(T.rate(manual, primary_stream="win", anchor="bot:investor",
                                     n_boot=20, n_sim=0))
    assert got["ratings"] == want
    assert got["summary"]["games"] == 150
    assert "derived: 1 dirs dropped" in got["provenance"]
    # --exclude narrows the pool; a study and --pool together is refused
    got3 = _cli("--pool", "hx_ts16_*", "--exclude", "hx_ts16_t[4-6]", "--exclude",
                "*_tall", *common)
    assert got3["summary"]["games"] == 75
    assert cli.main(["ratings", "hx_ts16_t1", "--pool", "x", "--eval-root", str(FIX)]) == 2
