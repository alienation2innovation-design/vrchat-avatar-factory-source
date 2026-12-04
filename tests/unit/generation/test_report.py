"""The contracts report — and the honesty rule it exists to enforce.

Every contract field must declare whether N1 actually exercises it or
whether it is speculative. A contract that pretends to have been
validated by a use it has not seen is worse than a small one, so
"undeclared" is a test failure rather than a documentation gap.
"""

from __future__ import annotations

import dataclasses

import pytest

from .neutrality import REPO_ROOT
from .report import (
    FIELD_STATUS,
    OWNED_SOURCES,
    build_contracts_report,
    write_contracts_report,
)

OUTPUT = (REPO_ROOT / "builds" / "_agents" / "afgen-provider-core"
          / "contracts_report.json")

VALID_PREFIXES = ("EXERCISED", "PARTIALLY_EXERCISED", "SPECULATIVE")


@pytest.fixture(scope="module")
def report():
    return build_contracts_report()


def test_every_declared_class_field_has_an_n1_status(report):
    undeclared = [
        f"{cls}.{field['name']}"
        for cls, fields in report["dataclasses"].items()
        for field in fields
        if cls in FIELD_STATUS and field["n1_status"] == "UNDECLARED"
    ]
    assert undeclared == [], (
        "these fields declare neither EXERCISED nor SPECULATIVE: "
        f"{undeclared}")


def test_statuses_use_the_declared_vocabulary(report):
    for cls, fields in report["dataclasses"].items():
        for field in fields:
            status = field["n1_status"]
            if status == "UNDECLARED":
                continue
            assert status.startswith(VALID_PREFIXES), (cls, field["name"],
                                                       status)


def test_the_speculative_fields_are_named_not_hidden(report):
    speculative = [
        f"{cls}.{field['name']}"
        for cls, fields in report["dataclasses"].items()
        for field in fields
        if field["n1_status"].startswith("SPECULATIVE")
    ]
    # The ones N1 provably cannot fill: nothing here normalizes a mesh
    # and nothing here measures VRAM.
    assert "CandidateArtifact.bbox_m" in speculative
    assert "CandidateArtifact.peak_vram_gb" in speculative
    assert "RunEnvironment.device_name" in speculative


def test_the_report_records_every_owned_source_digest(report):
    digests = report["source_digests"]
    for path in OWNED_SOURCES:
        assert path in digests, path
        assert len(digests[path]) == 64


def test_the_report_records_every_contract_version(report):
    versions = report["versions"]
    assert set(versions) == {"generation_package", "contract",
                             "generation_manifest", "gpu_lease",
                             "fixture_provider"}
    assert all(versions.values())


def test_the_report_records_the_state_machine_verbatim(report):
    from factory.generation.job import ALLOWED_TRANSITIONS, JobState
    for state, targets in ALLOWED_TRANSITIONS.items():
        assert report["job_state_machine"][state.value] == sorted(
            t.value for t in targets)
    assert report["job_state_machine"][JobState.SUCCEEDED.value] == []


def test_field_status_names_only_fields_that_exist():
    """A status entry for a field that was renamed away would silently
    stop covering anything."""
    from factory.generation import contracts as C
    from factory.generation.provider import Capabilities
    classes = {
        "Budget": C.Budget,
        "ReferencePackRef": C.ReferencePackRef,
        "GenerationRequest": C.GenerationRequest,
        "CandidateArtifact": C.CandidateArtifact,
        "RunEnvironment": C.RunEnvironment,
        "Capabilities": Capabilities,
    }
    for name, declared in FIELD_STATUS.items():
        real = {f.name for f in dataclasses.fields(classes[name])}
        assert set(declared) == real, (name, set(declared) ^ real)


def test_the_evidence_artifact_is_written(tmp_path):
    """Written to a TEMP path, never to the lane namespace.

    This test used to write `OUTPUT` -- the real, finished
    `builds/_agents/afgen-provider-core/contracts_report.json` -- on
    every run, silently rewriting an accepted lane's evidence that
    `builds/` being gitignored made invisible to git. The assertion
    being made here is "the writer produces a valid artifact", and a
    temp file proves that exactly as well.
    """
    out = tmp_path / "contracts_report.json"
    payload = write_contracts_report(out)
    assert out.is_file()
    assert payload["approves"].startswith("NOTHING")
    assert payload["provider_seam"]["fixture_provider"]["name"] == "fixture"
    assert "usable_as_training_data" in payload["provider_seam"][
        "abstract_methods"]
