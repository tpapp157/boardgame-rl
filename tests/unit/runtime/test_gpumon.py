"""GPU monitor: Get-Counter parsing and the sampler thread (no PowerShell, no
GPU: the command runner is mocked; reading counters never touches CUDA)."""

import logging
import threading
from pathlib import Path

import pytest

from bgrl.runtime.gpumon import COMMAND, GpuMonitor, parse_counters

FIX = Path(__file__).resolve().parents[2] / "fixtures" / "get_counter_sample.txt"
MB = 1024.0 * 1024.0
PIPED = ("\\\\host\\gpu adapter memory(luid_0x1_phys_0)\\dedicated usage|2097152000\n"
         "\\\\host\\gpu adapter memory(luid_0x1_phys_0)\\shared usage|209715200\n"
         "\\\\host\\gpu process memory(pid_42_luid_0x1_phys_0)\\shared usage|104857600\n"
         "\\\\host\\gpu process memory(pid_42_luid_0x1_phys_0)\\dedicated usage|1048576\n"
         "\\\\host\\gpu process memory(pid_43_luid_0x1_phys_0)\\shared usage|1048576\n")


def test_gpumon_parse():
    s = parse_counters(FIX.read_text())
    assert s["dedicated_mb"] == pytest.approx((2116804608 + 0 + 1871872) / MB)
    assert s["shared_mb"] == pytest.approx((151756800 + 8192 + 524288) / MB)
    assert 140 < s["shared_mb"] < 200                    # a typical idle baseline (~150-200 MB)
    # pid 11816 has two adapter instances: summed
    assert s["shared_by_pid"][11816] == pytest.approx((1097728 + 1048576) / MB)
    assert set(s["shared_by_pid"]) == {10500, 10952, 11816}
    only = parse_counters(FIX.read_text(), pids=[10952, 999])
    assert set(only["shared_by_pid"]) == {10952}
    # the sampler's own 'path|value' rendering
    p = parse_counters(PIPED, pids=[42])
    assert p["dedicated_mb"] == pytest.approx(2000.0) and p["shared_mb"] == pytest.approx(200.0)
    assert p["shared_by_pid"] == {42: pytest.approx(100.0)}
    assert p["dedicated_by_pid"] == {42: pytest.approx(1.0)}
    assert parse_counters("") is None and parse_counters("Get-Counter : error") is None
    assert "Shared Usage" in COMMAND and "GPU Process Memory" in COMMAND


def test_sampler_takes_and_survives_failure(caplog):
    calls = []

    def runner(cmd, timeout):
        calls.append(cmd)
        if len(calls) == 3:
            raise OSError("powershell not found")
        return PIPED

    mon = GpuMonitor(30, runner=runner, pids=lambda: [42], platform="win32")
    mon.sample_once()
    mon.sample_once()
    t = mon.take()
    assert t["samples"] == 2 and t["shared_mb"] == pytest.approx(200.0)
    assert t["shared_by_pid"] == {"42": pytest.approx(100.0)}
    assert mon.take() is None                             # reset by take()
    with caplog.at_level(logging.WARNING, logger="bgrl.gpumon"):
        assert mon.sample_once() is None                  # the failing command
        assert mon.sample_once() is None                  # disabled: not called again
    assert len(calls) == 3 and "powershell not found" in mon.failed
    assert sum("disabled" in r.message for r in caplog.records) == 1
    # bad output (no counters) disables too, without raising
    mon2 = GpuMonitor(30, runner=lambda c, t: "garbage", pids=lambda: [], platform="win32")
    assert mon2.sample_once() is None and mon2.failed


def test_sampler_thread_and_noop_off_windows():
    seen = threading.Event()

    def runner(cmd, timeout):
        seen.set()
        return PIPED

    mon = GpuMonitor(0.01, runner=runner, pids=lambda: [42], platform="win32").start()
    assert seen.wait(5)
    mon.stop(timeout=5)
    assert not mon._thread.is_alive() and mon.take()["samples"] >= 1
    # a raising runner inside the thread: the thread ends, nothing propagates
    boom = GpuMonitor(0.01, runner=lambda c, t: 1 / 0, platform="win32").start()
    boom._thread.join(5)
    assert not boom._thread.is_alive() and "ZeroDivisionError" in boom.failed
    off = GpuMonitor(30, runner=runner, platform="linux").start()
    assert off._thread is None and off.sample_once() is None and off.take() is None
    disabled = GpuMonitor(30, runner=runner, enabled=False, platform="win32").start()
    assert disabled._thread is None
