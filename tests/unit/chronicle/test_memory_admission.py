"""A worker proposes. The Lead checks. Status is earned, never granted.

This is the flow the whole Chronicle exists to enforce, and Step 4 was
its first end-to-end run: 167 claims extracted from memory files that
lived OUTSIDE the repository, of which the worker proposed 5 as
verifiable and only 2 survived the Lead re-deriving their hashes.

Those three refusals are the point. Under any "the agent remembered it,
therefore it is true" scheme they would have entered the record as
VERIFIED.
"""
from __future__ import annotations

import json

import pytest

from factory.chronicle import admit_memory as AM
from factory.chronicle.writer import Chronicle


@pytest.fixture
def repo(tmp_path):
    (tmp_path / ".git").mkdir()
    return tmp_path


@pytest.fixture
def chronicle(repo):
    return Chronicle(repo, "lord-zyvrax")


def extraction(tmp_path, records):
    path = tmp_path / "memory-extraction.json"
    path.write_text(json.dumps({
        "schema": "af-memory-extraction/1",
        "source_dir": "somewhere outside the repo",
        "count": len(records), "records": records}),
        encoding="utf-8")
    return path


def record(**over):
    base = {"source_file": "a.md", "name": "a-claim", "type": "project",
            "claim": "something durable", "artifacts": [], "digests": [],
            "measurements": {}, "proposed_status": "UNKNOWN",
            "supersedes_hint": None}
    base.update(over)
    return base


# ---------------------------------------------------------------------
# 1 - the worker cannot grant itself VERIFIED
# ---------------------------------------------------------------------

def test_verified_candidate_is_not_a_chronicle_status():
    """It is a REQUEST for verification. Requests are not records."""
    from factory.chronicle.event import STATUSES
    assert "VERIFIED_CANDIDATE" not in STATUSES
    assert AM._PROPOSED["VERIFIED_CANDIDATE"] == "REPORTED"


def test_a_candidate_whose_artifact_is_gone_is_admitted_reported(
        repo, chronicle, tmp_path):
    path = extraction(tmp_path, [record(
        proposed_status="VERIFIED_CANDIDATE",
        artifacts=["builds/gone.blend"], digests=["a" * 64])])
    receipt = AM.admit_extraction(chronicle, repo, path)
    assert receipt["status_counts"]["VERIFIED"] == 0
    assert receipt["status_counts"]["REPORTED"] == 1
    assert "absent" in receipt["refused_upgrade"][0]["why"]
    assert chronicle.read()[0]["status"] == "REPORTED"


def test_a_candidate_whose_hash_disagrees_is_admitted_reported(
        repo, chronicle, tmp_path):
    """Right filename, wrong bytes -- the stale-artefact class."""
    artefact = repo / "candidate.blend"
    artefact.write_bytes(b"the bytes that exist now")
    path = extraction(tmp_path, [record(
        proposed_status="VERIFIED_CANDIDATE",
        artifacts=["candidate.blend"], digests=["b" * 64])])
    receipt = AM.admit_extraction(chronicle, repo, path)
    assert receipt["status_counts"]["VERIFIED"] == 0
    assert "hashes to" in receipt["refused_upgrade"][0]["why"]


def test_a_candidate_that_re_derives_becomes_verified(
        repo, chronicle, tmp_path):
    from factory.chronicle.proposal import sha256_file
    artefact = repo / "candidate.blend"
    artefact.write_bytes(b"stable bytes")
    path = extraction(tmp_path, [record(
        proposed_status="VERIFIED_CANDIDATE",
        artifacts=["candidate.blend"],
        digests=[sha256_file(artefact)])])
    receipt = AM.admit_extraction(chronicle, repo, path)
    assert receipt["status_counts"]["VERIFIED"] == 1
    event = chronicle.read()[0]
    assert event["status"] == "VERIFIED"
    assert event["subject"]["sha256"] == sha256_file(artefact)
    assert "re-hashed and matched" in event["verification_why"]


def test_a_prefix_digest_alone_never_verifies(repo, chronicle, tmp_path):
    """A 12-character digest is a display form, and the memory files are
    full of them."""
    from factory.chronicle.proposal import sha256_file
    artefact = repo / "candidate.blend"
    artefact.write_bytes(b"stable bytes")
    full = sha256_file(artefact)
    path = extraction(tmp_path, [record(
        proposed_status="VERIFIED_CANDIDATE",
        artifacts=["candidate.blend"], digests=[full[:12]])])
    receipt = AM.admit_extraction(chronicle, repo, path)
    assert receipt["status_counts"]["VERIFIED"] == 0
    assert "no full-length digest" in receipt["refused_upgrade"][0]["why"]


# ---------------------------------------------------------------------
# 2 - status never goes up for any other reason
# ---------------------------------------------------------------------

@pytest.mark.parametrize("proposed,expected", [
    ("REPORTED", "REPORTED"),
    ("UNKNOWN", "UNKNOWN"),
    ("SUPERSEDED", "SUPERSEDED"),
])
def test_other_statuses_pass_through_unchanged(repo, chronicle, tmp_path,
                                               proposed, expected):
    path = extraction(tmp_path, [record(proposed_status=proposed)])
    AM.admit_extraction(chronicle, repo, path)
    assert chronicle.read()[0]["status"] == expected


def test_an_unsupported_claim_is_kept_but_labelled_unknown(
        repo, chronicle, tmp_path):
    """93 of the 167 name no artefact. 'The Blender palm frame is
    left-handed on the right hand' cost 137.6 mm to learn and cites no
    file -- worth keeping, at the status its evidence supports."""
    path = extraction(tmp_path, [record(
        proposed_status="UNKNOWN",
        claim="the palm frame is left-handed on the right hand")])
    AM.admit_extraction(chronicle, repo, path)
    event = chronicle.read()[0]
    assert event["status"] == "UNKNOWN"
    assert "palm frame" in event["claim"]


# ---------------------------------------------------------------------
# 3 - sources are not copied, and admission is idempotent
# ---------------------------------------------------------------------

def test_the_memory_file_is_pointed_at_not_copied(repo, chronicle,
                                                  tmp_path):
    path = extraction(tmp_path, [record(source_file="lesson.md")])
    AM.admit_extraction(chronicle, repo, path)
    event = chronicle.read()[0]
    assert event["migrated_from"]["source_file"] == "lesson.md"
    assert event["migrated_from"]["proposed_by"] == "worker"
    assert "prose stays where it is" in event["why"]
    assert not (repo / "lesson.md").exists(), "no memory file was copied"


def test_admitting_twice_writes_nothing_the_second_time(repo, chronicle,
                                                        tmp_path):
    path = extraction(tmp_path, [record(name="one"), record(name="two")])
    first = AM.admit_extraction(chronicle, repo, path)
    second = AM.admit_extraction(chronicle, repo, path)
    assert first["events_written"] == 2
    assert second["events_written"] == 0
    assert second["already_present"] == 2


def test_a_record_with_no_claim_is_skipped(repo, chronicle, tmp_path):
    path = extraction(tmp_path, [record(claim=None, source_file="x.md")])
    receipt = AM.admit_extraction(chronicle, repo, path)
    assert receipt["skipped_no_claim"] == ["x.md"]
    assert chronicle.read() == []


def test_an_unrecognised_proposed_status_is_skipped_not_guessed(
        repo, chronicle, tmp_path):
    path = extraction(tmp_path, [record(proposed_status="PROBABLY_FINE",
                                        source_file="y.md")])
    receipt = AM.admit_extraction(chronicle, repo, path)
    assert receipt["skipped_no_claim"] == ["y.md"]
    assert chronicle.read() == []
