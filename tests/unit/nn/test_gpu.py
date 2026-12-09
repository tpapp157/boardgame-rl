"""GPU process hygiene. CPU-only by default."""

import os

import pytest
import torch

from bgrl.core.errors import ConfigError, InfraError
from bgrl.core.metrics import PerfCounters
from bgrl.nn import gpu

LISTED = r"""
Timestamp                 CounterSamples
---------                 --------------
11/11/2026 5:00:00 PM     \\desktop-x\gpu adapter memory(luid_0x00000000_0x0000f1c3_phys_0)\dedicated usage :
                          2147483648

                          \\desktop-x\gpu adapter memory(luid_0x00000000_0x0000f1c3_phys_0)\shared usage :
                          167772160

                          \\desktop-x\gpu adapter memory(luid_0x00000000_0x0000a001_phys_0)\shared usage :
                          1048576

                          \\desktop-x\gpu process memory(pid_4242_luid_0x00000000_0x0000f1c3_phys_0)\shared usage :
                          5242880

                          \\desktop-x\gpu process memory(pid_4242_luid_0x00000000_0x0000f1c3_phys_0)\dedicated usage :
                          104857600

                          \\desktop-x\gpu process memory(pid_99_luid_0x00000000_0x0000f1c3_phys_0)\shared usage :
                          999999999
"""

PIPED = "\n".join([
    r"\\desktop-x\gpu adapter memory(luid_0x0_0x1_phys_0)\dedicated usage|1048576",
    r"\\desktop-x\gpu adapter memory(luid_0x0_0x1_phys_0)\shared usage|209715200",
    r"\\desktop-x\gpu process memory(pid_7_luid_0x0_0x1_phys_0)\shared usage|0",
])


def test_cpu_guard_active_in_default_run():
    if os.environ.get("BGRL_TEST_GPU") == "1":
        pytest.skip("GPU opt-in run")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    dev = gpu.setup_process("cpu", threads=4)
    assert dev.type == "cpu"
    assert torch.get_num_threads() == 4
    assert not torch.cuda.is_available()


def test_cpu_only_requires_hidden_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(InfraError):
        gpu.setup_process("cpu")
    gpu.setup_process("cpu", cpu_only=False)       # explicit opt-out is allowed


def test_cuda_config_errors():
    with pytest.raises(ConfigError):
        gpu.setup_process("cuda")                  # memory_fraction required
    with pytest.raises(ConfigError):
        gpu.setup_process("cuda", memory_fraction=1.5)
    with pytest.raises(ConfigError):
        gpu.setup_process("cpu", threads=0)
    if not torch.cuda.is_available():
        with pytest.raises(InfraError):
            gpu.setup_process("cuda", memory_fraction=0.2)


def test_clear_cache_and_policy_noop_on_cpu():
    pc = PerfCounters()
    gpu.clear_cache("cpu", pc)
    assert "empty_cache" not in pc.snapshot()
    assert gpu.CachePolicy().check("cpu") is False
    with pytest.raises(ConfigError):
        gpu.CachePolicy(mode="sometimes")
    with pytest.raises(ConfigError):
        gpu.CachePolicy(mode="threshold", frac=1.0)


def test_parse_listed_output():
    s = gpu.parse_counter_output(LISTED, pid=4242)
    assert s["dedicated_mb"] == pytest.approx(2048.0)
    assert s["shared_mb"] == pytest.approx(161.0)          # 160 + 1 over adapters
    assert len(s["adapters"]) == 2
    assert s["process_shared_mb"] == pytest.approx(5.0)    # pid 99 ignored
    assert s["process_dedicated_mb"] == pytest.approx(100.0)


def test_parse_piped_output_and_empty():
    s = gpu.parse_counter_output(PIPED, pid=7)
    assert s["shared_mb"] == pytest.approx(200.0)
    assert s["process_shared_mb"] == 0.0
    assert gpu.parse_counter_output("", pid=7) is None
    assert gpu.parse_counter_output("Get-Counter : error", pid=7) is None
    assert "process_shared_mb" not in gpu.parse_counter_output(PIPED, pid=8)


def test_counter_command_names_pid():
    cmd = gpu.counter_command(1234)
    assert r"\GPU Process Memory(pid_1234_*)\Shared Usage" in cmd
    assert r"\GPU Adapter Memory(*)\Shared Usage" in cmd


def test_shared_memory_sample_off_windows(monkeypatch):
    monkeypatch.setattr(gpu.sys, "platform", "linux")
    assert gpu.shared_memory_sample() is None


@pytest.mark.gpu
def test_cuda_setup_sets_fraction_tf32_and_clears(monkeypatch):
    calls = {"fraction": None, "empty": 0}
    real_frac = torch.cuda.set_per_process_memory_fraction
    real_empty = torch.cuda.empty_cache

    def frac(f, device=None):
        calls["fraction"] = f
        real_frac(f, device)

    def empty():
        calls["empty"] += 1
        real_empty()

    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", frac)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    try:
        dev = gpu.setup_process("cuda", memory_fraction=0.1, threads=4)
        assert dev.type == "cuda"
        assert calls["fraction"] == 0.1
        assert torch.backends.cuda.matmul.allow_tf32 is False
        assert torch.backends.cudnn.allow_tf32 is False
        x = torch.ones(8, device=dev) * 2
        assert float(x.sum()) == 16.0
        del x
        pc = PerfCounters()
        before = calls["empty"]
        gpu.clear_cache(dev, pc)
        assert calls["empty"] == before + 1
        assert pc.snapshot()["empty_cache"]["calls"] == 1
        assert gpu.CachePolicy().check(dev) is True
    finally:
        real_empty()
