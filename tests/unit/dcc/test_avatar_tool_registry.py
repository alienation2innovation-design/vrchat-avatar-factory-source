"""Task 12: the adapter tools are registered, and none is more than
"interesting".

FOUR RUNGS, NONE IMPLIES ANOTHER: interesting -> installed -> licensed
-> production-ready. Every record here sits on the first. These tests
pin that the registry says so, that the pin file assumes no
installation, and that the two named constraints hold: SkinTokens stays
RESEARCH and Modular Avatar stays off the critical path.
"""
from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from factory import techreg
from factory.dcc import capabilities

REPO_ROOT = Path(__file__).resolve().parents[3]
REGISTRY = json.loads((REPO_ROOT / "assets" / "TECHNOLOGY.json").read_text(encoding="utf-8"))
TECH = REGISTRY["technologies"]
PINS = tomllib.loads((REPO_ROOT / "config" / "avatar-tools.toml").read_text(encoding="utf-8"))["tools"]

ADAPTER_TOOLS = ("meshoptimizer", "xatlas", "manifold", "unirig", "retopoflow",
                 "ndmf", "avatar-optimizer", "modular-avatar", "skintokens")


@pytest.mark.parametrize("tid", ADAPTER_TOOLS)
def test_every_adapter_tool_is_registered_and_not_adopted(tid):
    """RESEARCH, or EVALUATING under an explicit bounded authorisation and
    EVALUATION_ONLY -- never ACCEPTED, never canonical. meshoptimizer moved
    to EVALUATING on 2026-09-20 under Gary's section-7 approval."""
    record = TECH[tid]
    assert record["adoption_status"] in ("RESEARCH", "EVALUATING")
    assert record["canonical_output_dependency"] is False
    if record["adoption_status"] == "EVALUATING":
        assert record["permitted_use_scopes"] == ["EVALUATION_ONLY"]
        assert any("AUTHORISED BY GARY" in n for n in record["notes"]), tid
        assert record["pinned_version"] is not None
    else:
        assert record["pinned_version"] is None
    assert techreg.check_record(tid, record) == []


@pytest.mark.parametrize("tid", ADAPTER_TOOLS)
def test_a_verified_licence_cites_an_immutable_primary_source(tid):
    """GitHub's SPDX classifier is not a read of the LICENSE text. A block
    may claim VERIFIED_PRIMARY_SOURCE only when its evidence_url pins the
    licence file at an IMMUTABLE commit (a 40-hex sha in the URL) and an
    evidence record in docs/ carries the text's digest -- the way the
    Task 14/15 records for autoremesher and meshoptimizer do."""
    import re

    record = TECH[tid]
    for block in ("code_license", "model_license", "dataset_license"):
        entry = record[block]
        if entry["status"] != "VERIFIED_PRIMARY_SOURCE":
            continue
        url = entry.get("evidence_url") or ""
        assert re.search(r"/[0-9a-f]{40}/", url), (tid, block, url)
        path = entry.get("evidence_path") or ""
        assert path.startswith("docs/r14/evidence/"), (tid, block, path)
        assert (REPO_ROOT / path).is_file(), (tid, block, path)
        assert "sha256" in entry.get("note", ""), (tid, block)


def test_skintokens_stays_research_with_no_upstream_named():
    record = TECH["skintokens"]
    assert record["adoption_status"] == "RESEARCH"
    assert record["source_url"] is None
    assert "UNRESOLVED" in " ".join(record["notes"])
    assert "skintokens" not in PINS, "an unidentified tool gets no pin"


def test_modular_avatar_is_off_the_critical_path():
    """A plan fact, recorded in the registry. The pin vocabulary is
    closed and refuses a critical_path field -- proven when the first
    draft of the pin file carried one."""
    assert "OFF THE CRITICAL PATH" in " ".join(TECH["modular-avatar"]["notes"])
    assert "off the critical path" in TECH["modular-avatar"]["role_in_factory"].lower()
    assert "critical_path" not in PINS["modular-avatar"]


def test_unirig_keeps_checkpoint_and_dataset_separate_from_code():
    """An MIT code repository does not clear its weights or its data."""
    record = TECH["unirig"]
    assert record["code_license"]["license"] == "MIT"
    assert record["model_license"]["status"] == "UNKNOWN"
    assert record["dataset_license"]["status"] == "UNKNOWN"


def test_unclassified_licences_are_recorded_unknown_not_guessed():
    for tid in ("retopoflow", "modular-avatar"):
        assert TECH[tid]["code_license"]["status"] == "UNKNOWN"
        assert TECH[tid]["code_license"]["license"] == "UNKNOWN"


def test_every_pin_is_unconfigured_and_assumes_no_installation():
    for capability, row in PINS.items():
        assert row["configured"] is False, capability
        assert row["exe"] == "", capability
        assert row["required_version"] == "", capability


def test_an_unconfigured_pin_probes_absent_and_starts_nothing(tmp_path):
    pins = capabilities.load_pins(REPO_ROOT / "config" / "avatar-tools.toml")
    assert set(pins) == set(PINS)
    calls = []
    for pin in pins.values():
        observed = capabilities.probe_one(pin, runner=lambda argv: calls.append(argv))
        assert observed.state is capabilities.ToolState.ABSENT, pin.capability
    assert calls == [], "an unconfigured pin must never start a program"


def test_ready_is_refused_even_if_an_executable_existed(tmp_path):
    """Installed is not licensed. A real file at the pinned path with the
    right version still probes LICENSE_ACTION_REQUIRED for a RESEARCH
    record with an unread licence (xatlas here; meshoptimizer is
    EVALUATING under a recorded authorisation and is not the example)."""
    fake = tmp_path / "xatlas.exe"
    fake.write_text("not really", encoding="utf-8")
    import hashlib
    pin = capabilities.ToolPin(
        capability="xatlas", configured=True, exe=fake,
        required_version="1.2", version_args=("--version",),
        version_pattern=r"(\d+\.\d+)", mode="UNATTENDED",
        use_scope="EVALUATION_ONLY", technology_id="xatlas",
        exe_sha256=hashlib.sha256(fake.read_bytes()).hexdigest())
    observed = capabilities.probe_one(
        pin, runner=lambda argv: type("R", (), {"returncode": 0,
                                                 "stdout": "1.2", "stderr": ""})())
    assert observed.state is capabilities.ToolState.LICENSE_ACTION_REQUIRED
    assert observed.state is not capabilities.ToolState.READY


def test_the_research_evidence_file_exists_and_names_its_method():
    path = REPO_ROOT / "docs" / "r14" / "evidence" / "technology" / \
        "adapter-tools-upstream-research-2026-09-19.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert "NOT a read of the LICENSE text" in document["method"]
    assert document["tools"]["skintokens"]["status"] == "UNRESOLVED"
