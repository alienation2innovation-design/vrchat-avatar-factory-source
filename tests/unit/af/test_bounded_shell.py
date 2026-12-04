"""Bounded shell runner: shell resolution, result classification, heartbeat accounting, and the nested-pipeline process-tree leak.  Host only."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import uuid

import pytest

from tools.af import bounded_shell as BS

try:
    SHELL = BS.resolve_shell()
except BS.ShellUnavailable:                                       # the host must have Git Bash; the first test below says so loudly
    SHELL = None

needs_shell = pytest.mark.skipif(SHELL is None, reason="no supported shell on this host")


def test_this_host_resolves_a_verified_explicit_shell_never_the_wsl_alias():
    assert SHELL is not None, "no supported shell resolved on this host"
    assert os.path.isabs(SHELL["path"]) and "windowsapps" not in SHELL["path"].lower()
    assert len(SHELL["sha256"]) == 64 and SHELL["size"] > 0


@pytest.mark.skipif(os.name != "nt", reason="WindowsApps alias is Windows-only")
def test_the_windowsapps_wsl_alias_and_relative_overrides_are_refused():
    with pytest.raises(BS.ShellUnavailable, match="WindowsApps"):
        BS.resolve_shell(r"C:\Users\x\AppData\Local\Microsoft\WindowsApps\bash.exe")
    with pytest.raises(BS.ShellUnavailable, match="not absolute"):
        BS.resolve_shell("bash")


@pytest.mark.skipif(os.name != "nt", reason="uses a .bat stand-in for the WSL stub")
def test_a_shell_that_fails_its_probe_is_refused(tmp_path):
    fake = tmp_path / "bad.bat"
    fake.write_text("@echo off\r\necho Windows Subsystem for Linux has no installed distributions.\r\nexit /b 1\r\n")
    with pytest.raises(BS.ShellUnavailable, match="probe"):
        BS.resolve_shell(str(fake))


def test_unavailable_shell_is_SHELL_UNAVAILABLE_exit_2_and_creates_no_process(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a process was created")
    monkeypatch.setattr(BS.subprocess, "Popen", boom)
    bad = r"C:\nope\bash.exe" if os.name == "nt" else "/nope/bash"
    r = BS.run_shell_bounded("echo hi", worker_id="w", operation="o", timeout_s=5, log_path=tmp_path / "l.log", heartbeat_path=tmp_path / "hb.jsonl", shell=bad)
    assert r["status"] == "SHELL_UNAVAILABLE" and r["exit_code"] is None
    assert BS.main(["--worker-id", "w", "--operation", "o", "--timeout-s", "5", "--log", str(tmp_path / "l2.log"), "--shell", bad, "echo hi"]) == 2


@needs_shell
def test_success_is_OK_exit_0_and_records_the_shell(tmp_path):
    r = BS.run_shell_bounded("echo hi", worker_id="w", operation="ok", timeout_s=30, log_path=tmp_path / "l.log", heartbeat_path=tmp_path / "hb.jsonl")
    assert r["status"] == "OK" and r["exit_code"] == 0 and r["incomplete_diagnostic"] is False
    assert r["shell"]["path"] == SHELL["path"] and r["shell"]["sha256"] == SHELL["sha256"]
    assert r["kill_method"] is None and r["allowance_s"] == 30 and r["elapsed_s"] >= 0
    recs = [json.loads(x) for x in (tmp_path / "hb.jsonl").read_text().splitlines()]
    assert recs[0]["event"] == "START" and recs[0]["shell"]["path"] == SHELL["path"]
    assert BS.main(["--worker-id", "w", "--operation", "cli", "--timeout-s", "30", "--log", str(tmp_path / "l2.log"), "true"]) == 0


@needs_shell
def test_a_completed_nonzero_command_is_COMMAND_FAILED_never_OK(tmp_path):
    r = BS.run_shell_bounded("exit 7", worker_id="w", operation="fail", timeout_s=30, log_path=tmp_path / "l.log")
    assert r["status"] == "COMMAND_FAILED" and r["exit_code"] == 7 and r["incomplete_diagnostic"] is False
    assert BS.main(["--worker-id", "w", "--operation", "cli", "--timeout-s", "30", "--log", str(tmp_path / "l2.log"), "exit 7"]) == 1


def _marker_alive(marker: str) -> list[str]:
    """Secondary check only (names are not trusted alone): command lines containing the unique marker."""
    if os.name == "nt":
        q = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*" + marker + "*' -and $_.ProcessId -ne $PID } | ForEach-Object { \"$($_.ProcessId)\" }")
        out = subprocess.run(["powershell", "-NoProfile", "-Command", q], capture_output=True, text=True, timeout=60).stdout
    else:
        out = subprocess.run(["pgrep", "-f", marker], capture_output=True, text=True).stdout
    return [x for x in out.split() if x.strip()]


def _nested(marker: str) -> str:
    py = f"import time; time.sleep(120)  # {marker}"
    return f'( python -c "{py}" | cat ) ; python -c "{py}" | tail -n 1'      # Git Bash -> subshell -> python | pipe partner


def _assert_tree_gone(rec: dict, marker: str):
    before = rec["descendants_before_kill"]
    names = {d["name"].lower() for d in before}
    assert before and any(n.startswith("python") for n in names) and any("bash" in n for n in names), before
    assert all(d["created"] is not None for d in before)
    assert rec["descendants_alive_after_kill"] == [] and rec["tree_reaped"] is True
    for delay in (0.0, 2.5):                                          # catch delayed grandchildren
        time.sleep(delay)
        assert BS.still_alive(before) == []
        assert _marker_alive(marker) == []


@needs_shell
@pytest.mark.parametrize("round_", [1, 2])
def test_timeout_is_TIME_BUDGET_EXCEEDED_exit_3_and_every_recorded_descendant_is_gone(tmp_path, round_):
    marker = "LEAKCHK" + uuid.uuid4().hex[:12]
    t0 = time.monotonic()
    r = BS.run_shell_bounded(_nested(marker), worker_id="w", operation="leak", timeout_s=4, log_path=tmp_path / "l.log", heartbeat_path=tmp_path / "hb.jsonl", heartbeat_s=1)
    assert r["status"] == "TIME_BUDGET_EXCEEDED" and r["incomplete_diagnostic"] is True and r["kill_method"]
    assert time.monotonic() - t0 < 4 + BS.KILL_WAIT_S + 5
    _assert_tree_gone(r, marker)
    assert BS.main(["--worker-id", "w", "--operation", "cli", "--timeout-s", "2", "--log", str(tmp_path / "l2.log"), "sleep 30"]) == 3


@needs_shell
@pytest.mark.parametrize("round_", [1, 2])
def test_second_stall_is_STALL_CIRCUIT_TRIPPED_exit_3_and_every_recorded_descendant_is_gone(tmp_path, round_):
    marker = "STALLCHK" + uuid.uuid4().hex[:12]
    r = BS.run_shell_bounded(_nested(marker), worker_id="w", operation="stall", timeout_s=60, log_path=tmp_path / "l.log", heartbeat_path=tmp_path / "hb.jsonl", stall_s=1.5,
                             heartbeat_s=60)
    assert r["status"] == "STALL_CIRCUIT_TRIPPED" and r["incomplete_diagnostic"]
    stalls = [json.loads(x) for x in (tmp_path / "hb.jsonl").read_text().splitlines() if '"STALL"' in x]
    assert [s["consecutive_stalls"] for s in stalls] == [1, 2] and stalls[0]["action"] == "interrupt-and-inspect"
    _assert_tree_gone(r, marker)


@needs_shell
def test_naive_kill_of_the_shell_root_does_leak_so_the_tree_test_is_meaningful():
    marker = "NAIVE" + uuid.uuid4().hex[:12]
    p = subprocess.Popen([SHELL["path"], "-c", _nested(marker)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    before = []
    try:
        time.sleep(2.5)
        before = BS.descendants(p.pid)
        p.kill()
        p.wait()
        time.sleep(1)
        assert BS.still_alive(before), "expected the naive kill to leak descendants (otherwise the regression proves nothing)"
    finally:
        for d in BS.still_alive(before):
            subprocess.run(["taskkill", "/PID", str(d["pid"]), "/F"], capture_output=True) if os.name == "nt" else os.kill(d["pid"], 9)


@needs_shell
def test_heartbeat_growth_is_since_the_previous_heartbeat(tmp_path):
    cmd = "echo aaaaaaaaaa; sleep 1.3; echo bbbbbbbbbbbbbbbbbbbb; sleep 1.5"
    r = BS.run_shell_bounded(cmd, worker_id="w", operation="hb", timeout_s=30, log_path=tmp_path / "l.log", heartbeat_path=tmp_path / "hb.jsonl", heartbeat_s=0.4)
    assert r["status"] == "OK"
    beats = [json.loads(x) for x in (tmp_path / "hb.jsonl").read_text().splitlines() if '"HEARTBEAT"' in x]
    assert len(beats) >= 3 and all({"worker_id", "operation", "elapsed_s", "last_checkpoint", "output_bytes", "output_growth_bytes", "remaining_s"} <= set(b) for b in beats)
    growth = [b["output_growth_bytes"] for b in beats]
    assert sum(growth) == beats[-1]["output_bytes"] and any(g > 0 for g in growth) and growth.count(0) >= 1      # a delta: neither always zero nor cumulative


@needs_shell
def test_checkpoint_progress_alone_resets_the_stall_timer(tmp_path):
    ck = tmp_path / "ck.jsonl"
    r = BS.run_shell_bounded("sleep 4", worker_id="w", operation="ck", timeout_s=30, log_path=tmp_path / "l.log", heartbeat_path=tmp_path / "hb.jsonl", checkpoint_path=ck,
                             stall_s=1.0, heartbeat_s=60)
    assert r["status"] == "STALL_CIRCUIT_TRIPPED"                     # no checkpoint, no output: stalls

    def tick():
        for i in range(10):
            time.sleep(0.5)
            ck.write_text(json.dumps({"phase": i}) + "\n")
    th = threading.Thread(target=tick)
    th.start()
    r2 = BS.run_shell_bounded("sleep 4.5", worker_id="w", operation="ck2", timeout_s=30, log_path=tmp_path / "l2.log", heartbeat_path=tmp_path / "hb2.jsonl", checkpoint_path=ck,
                              stall_s=1.0, heartbeat_s=60)
    th.join()
    assert r2["status"] == "OK" and r2["last_checkpoint"] is not None


def test_ttl_is_clamped_to_45_minutes():
    assert BS.MAX_TTL_S == 2700
