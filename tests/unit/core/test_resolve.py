"""resolve() id forms, latest pointer fallback, torch-free import."""

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest

import bgrl.core.resolve as resolve_module
from bgrl.core.errors import ConfigError
from bgrl.core.resolve import list_checkpoints, read_latest, resolve, runs_root


def make_ckpt(root: Path, run: str, step: int, wh: str = "abc") -> Path:
    d = root / run / "archive" / f"{step:08d}"
    d.mkdir(parents=True)
    (d / "meta.json").write_text(json.dumps({"run_id": run, "step": step}))
    (d / "manifest.json").write_text(json.dumps({"model.safetensors": wh}))
    return d


def point(root: Path, run: str, step, name="latest.json"):
    (root / run / name).write_text(json.dumps({"step": step, "weights_hash": None}))


def test_resolve_forms(tmp_path):
    d5 = make_ckpt(tmp_path, "r1", 5, "h5")
    make_ckpt(tmp_path, "r1", 12, "h12")
    point(tmp_path, "r1", 12)

    r = resolve("r1/5", tmp_path)
    assert (r.kind, r.canonical_id, r.path, r.weights_hash, r.step) == ("run", "r1/5", d5, "h5", 5)
    assert r.meta["step"] == 5 and r.identity() == ("r1/5", "h5")
    assert resolve("r1/00000005", tmp_path).canonical_id == "r1/5"

    lat = resolve("r1/latest", tmp_path)
    assert lat.canonical_id == "r1/12" and lat.weights_hash == "h12"

    b = resolve("bot:greedy")
    assert (b.kind, b.canonical_id, b.path, b.name) == ("bot", "bot:greedy", None, "greedy")
    ex = resolve("external:human")
    assert ex.kind == "external" and ex.name == "human"

    assert [c.step for c in list_checkpoints("r1", tmp_path)] == [5, 12]


def test_resolve_latest_fallback(tmp_path, caplog):
    make_ckpt(tmp_path, "r1", 3)
    (tmp_path / "r1" / "latest.json").write_text('{"step": 4')        # torn
    point(tmp_path, "r1", 3, "latest.prev.json")
    with caplog.at_level(logging.WARNING, logger="bgrl.core.resolve"):
        assert resolve("r1/latest", tmp_path).canonical_id == "r1/3"
    assert any("latest.prev.json" in m for m in caplog.messages)
    # a dangling pointer falls back too
    point(tmp_path, "r1", 99)
    assert read_latest(tmp_path / "r1") == 3


def test_resolve_errors(tmp_path):
    make_ckpt(tmp_path, "r1", 1)
    with pytest.raises(ConfigError, match="nope"):
        resolve("nope/1", tmp_path)
    with pytest.raises(ConfigError, match="not found"):
        resolve("r1/2", tmp_path)
    with pytest.raises(ConfigError, match="no usable latest"):
        resolve("r1/latest", tmp_path)
    for bad in ("", "r1", "r1/x", "bot:", "external:"):
        with pytest.raises(ConfigError):
            resolve(bad, tmp_path)


def test_runs_root_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("BGRL_RUNS", str(tmp_path / "env"))
    assert runs_root(tmp_path / "cli") == tmp_path / "cli"
    assert runs_root() == tmp_path / "env"
    monkeypatch.delenv("BGRL_RUNS")
    # runs/ beside the checkout, whatever the checkout folder is called
    checkout = Path(resolve_module.__file__).resolve().parents[2]
    assert runs_root() == checkout.parent / "runs"


def test_resolve_torch_free():
    code = "import sys, bgrl.core.resolve; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True,
                         timeout=60)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"
