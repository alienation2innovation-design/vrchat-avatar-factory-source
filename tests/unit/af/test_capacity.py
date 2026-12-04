"""Measured capacity: the VRAM source ban, unmeasured-not-zero, and the
recycled-pid hazard in the live-worker count.

The headline test here is the WMI ban. It is enforced by parsing the
module rather than by trusting its docstring, because the defect it
prevents -- a false RESOURCE_BLOCKED from a uint32 overflow -- is
invisible from outside: a scheduler that defers every heavy lane looks
like a busy machine, not like a bug.
"""

from __future__ import annotations

import ast
import os
import subprocess
from pathlib import Path

import pytest

import broker
import capacity as C
import manifest as af


# ---- the WMI ban ---------------------------------------------------------

#: Every way a Windows process can ask WMI/CIM for adapter memory. The
#: first two are the actual defect; the rest are the routes to it.
_WMI_MARKERS = (
    "adapterram",
    "win32_videocontroller",
    "wmic",
    "get-ciminstance",
    "get-wmiobject",
    "cim_videocontroller",
    "wmi",
)


def _executable_strings_and_names(source: str) -> list[str]:
    """Every string constant that is NOT a docstring, plus every
    identifier. Comments and docstrings are excluded on purpose: the
    module must be free to EXPLAIN why WMI is banned while remaining
    unable to CALL it.
    """
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = getattr(node, "body", None) or []
            if body and isinstance(body[0], ast.Expr) \
                    and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                docstrings.add(id(body[0].value))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and id(node) not in docstrings:
            out.append(node.value)
        elif isinstance(node, ast.Name):
            out.append(node.id)
        elif isinstance(node, ast.Attribute):
            out.append(node.attr)
        elif isinstance(node, ast.alias):
            out.append(node.name)
    return out


def test_capacity_never_reads_vram_from_wmi():
    source = Path(C.__file__).read_text(encoding="utf-8")
    hits = [text for text in _executable_strings_and_names(source)
            if any(marker in text.lower() for marker in _WMI_MARKERS)]
    assert hits == [], (
        "capacity.py must never reach WMI for VRAM: Win32_VideoController."
        "AdapterRAM reports 4 GB for a 12227 MiB card through a uint32 "
        f"overflow, and a scheduler reading it emits a false "
        f"RESOURCE_BLOCKED. Found: {hits}")


def test_the_ban_is_actually_detectable():
    """The parser above must fail a module that DOES call WMI, or the
    test above proves nothing."""
    offender = (
        "import subprocess\n"
        "def vram():\n"
        "    '''docstring mentioning nothing'''\n"
        "    return subprocess.run(['wmic', 'path', 'Win32_VideoController',\n"
        "                           'get', 'AdapterRAM'])\n")
    hits = [t for t in _executable_strings_and_names(offender)
            if any(m in t.lower() for m in _WMI_MARKERS)]
    assert hits, "the WMI detector does not detect WMI"


def test_a_docstring_may_explain_the_ban_without_tripping_it():
    explained = (
        "'''Never read AdapterRAM from Win32_VideoController: wmic lies.'''\n"
        "X = 1\n")
    hits = [t for t in _executable_strings_and_names(explained)
            if any(m in t.lower() for m in _WMI_MARKERS)]
    assert hits == [], "a docstring must be free to name the banned surface"


# ---- vram() asks the right executable ------------------------------------

def test_vram_invokes_nvidia_smi_and_parses_mib():
    seen = {}

    def fake_run(argv, **kwargs):
        seen["argv"] = argv
        return subprocess.CompletedProcess(
            argv, 0,
            stdout="12227, 11834, 23, NVIDIA GeForce RTX 5070 Ti Laptop GPU\n",
            stderr="")

    row = C.vram(fake_run)
    assert seen["argv"][0] == "nvidia-smi"
    assert row == {"total_mib": 12227, "free_mib": 11834, "used_mib": 23,
                   "gpu": "NVIDIA GeForce RTX 5070 Ti Laptop GPU",
                   "source": "nvidia-smi", "gpus": 1}


def test_vram_reports_unmeasured_rather_than_a_number_it_did_not_measure():
    def missing(argv, **kwargs):
        raise FileNotFoundError("nvidia-smi is not on PATH")

    row = C.vram(missing)
    assert row["source"] == C.UNMEASURED
    assert row["total_mib"] is None and row["free_mib"] is None
    assert "nvidia-smi" in row["why"]


def test_vram_does_not_read_a_nonzero_exit_as_data():
    def failed(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 9, stdout="12227, 11834\n",
                                           stderr="driver error")

    row = C.vram(failed)
    assert row["source"] == C.UNMEASURED and row["total_mib"] is None


def test_vram_refuses_a_row_it_cannot_parse():
    def garbage(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, stdout="N/A, N/A, N/A, x\n",
                                           stderr="")

    assert C.vram(garbage)["source"] == C.UNMEASURED


# ---- ram() ---------------------------------------------------------------

@pytest.mark.skipif(os.name != "nt", reason="GlobalMemoryStatusEx is Win32")
def test_ram_uses_64_bit_fields_and_sees_more_than_4gb():
    row = C.ram()
    assert row["source"] == "GlobalMemoryStatusEx"
    assert row["total_mb"] > 4096, (
        "a total at or under 4096 MB on this 31 GB machine is the 32-bit "
        "saturation this API exists to avoid")
    assert 0 <= row["used_pct"] <= 100
    assert 0 <= row["free_mb"] <= row["total_mb"]


def test_memorystatusex_size_fields_are_all_64_bit():
    import ctypes
    for name, ctype in C._MEMORYSTATUSEX._fields_:
        if name.startswith("ull"):
            assert ctype is ctypes.c_uint64, (
                f"{name} must be 64-bit; a 32-bit size field is the same "
                "defect class as AdapterRAM")


# ---- processes -----------------------------------------------------------

def test_process_counts_come_from_the_process_table():
    def fake_run(argv, **kwargs):
        assert argv[0] == "tasklist"
        return subprocess.CompletedProcess(argv, 0, stdout=(
            '"blender.exe","1","Console","1","900,000 K"\n'
            '"blender.exe","2","Console","1","900,000 K"\n'
            '"Unity.exe","3","Console","1","2,000,000 K"\n'
            '"chrome.exe","4","Console","1","100,000 K"\n'), stderr="")

    row = C.processes(fake_run)
    assert row["blender"] == 2 and row["unity"] == 1 and row["vrchat"] == 0
    assert row["source"] == "tasklist"


def test_an_unreadable_process_table_is_unmeasured_not_zero():
    def broken(argv, **kwargs):
        raise OSError("no tasklist")

    row = C.processes(broken)
    assert row["source"] == C.UNMEASURED and "why" in row


# ---- live workers --------------------------------------------------------

def _prepare(repo: Path, task_id: str) -> dict:
    from test_af_wave import make_task               # noqa: PLC0415
    make_task(repo, task_id)
    broker.prepare(task_id, repo)
    return broker.load_task(task_id, repo)[0]


def test_live_workers_counts_a_prepared_lane_with_a_live_marker(tmp_path):
    from test_af_wave import make_repo                # noqa: PLC0415
    repo = make_repo(tmp_path)
    m = _prepare(repo, "cap-live-one")
    af.write_task_marker(m, repo)                     # our own live pid

    row = C.live_workers(repo)
    assert row["source"] != C.UNMEASURED
    mine = next(r for r in row["tasks"] if r["task_id"] == "cap-live-one")
    assert mine["pid"] == os.getpid()
    assert mine["pid_alive"] is True
    assert mine["live"] is True
    assert row["live"] == 1


def test_a_finished_lane_is_not_live_however_alive_its_pid_looks(tmp_path):
    """A recycled pid must not read as a live worker.

    `broker._pid_alive` matches by pid NUMBER only. The marker below
    carries THIS process's pid, which is genuinely alive, while the
    broker has recorded the lane finished. Counting it live would tell
    the scheduler it has fewer free slots than it does -- and idling
    with safe ready work is the exact defect this milestone closes.
    """
    from test_af_wave import make_repo                # noqa: PLC0415
    repo = make_repo(tmp_path)
    m = _prepare(repo, "cap-recycled")
    af.write_task_marker(m, repo)

    state = broker.read_state(m, repo)
    state["status"] = "finished"
    broker._write_state(state, m, repo)

    row = C.live_workers(repo)
    mine = next(r for r in row["tasks"] if r["task_id"] == "cap-recycled")
    assert mine["pid_alive"] is True, "the pid really is alive"
    assert mine["live"] is False
    assert "recycled" in mine["why_not_live"]
    assert row["live"] == 0 and row["pids_alive"] == 1


def test_probe_carries_a_source_for_every_block(tmp_path):
    from test_af_wave import make_repo                # noqa: PLC0415
    repo = make_repo(tmp_path)

    def fake_run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="no")

    row = C.probe(repo, fake_run)
    assert row["utc"].endswith("Z")
    for block in ("cpu", "ram", "vram", "processes", "workers"):
        assert row[block].get("source"), f"{block} must say where it came from"
    assert row["vram"]["source"] == C.UNMEASURED
