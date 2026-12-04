"""The questions that found every serious defect in this campaign.

None of them was found by reading code carefully. Each was found by
asking a specific question and running it over the whole tree -- so the
questions are written down and run again.

This is forensics, not cleanup. Nothing here deletes, prunes, restores
or promotes, and a test asserts that.
"""
from __future__ import annotations

import json
import pathlib

import pytest

from factory import archaeology as A

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------
# 1 - same basename, different lineage
# ---------------------------------------------------------------------

def test_it_finds_identical_names_with_different_content(tmp_path):
    builds = tmp_path / "builds" / "a"
    builds.mkdir(parents=True)
    (builds / "c15_solved.blend").write_bytes(b"promoted master")
    other = tmp_path / "builds" / "b"
    other.mkdir()
    (other / "c15_solved.blend").write_bytes(b"rolled back build")

    rows = A.basename_lineage_collisions(tmp_path)
    hit = [r for r in rows if r.get("name") == "c15_solved.blend"]
    assert hit and hit[0]["distinct_contents"] == 2


def test_identical_size_makes_it_critical_not_a_warning(tmp_path):
    """THE trap. Four real files named c15_solved.blend exist, every one
    exactly 27,484,567 bytes, all four hashing differently -- one the
    promoted master, one the build rolled back as visibly deformed 62
    minutes after promotion. Neither name nor size tells them apart."""
    for name in ("a", "b"):
        d = tmp_path / "builds" / name
        d.mkdir(parents=True)
        (d / "same.blend").write_bytes(name.encode() * 16)

    rows = A.basename_lineage_collisions(tmp_path)
    hit = next(r for r in rows if r.get("name") == "same.blend")
    assert hit["severity"] == A.CRITICAL
    assert hit["distinct_sizes"] == 1
    assert "neither name nor size" in hit["what"]


def test_copies_that_are_truly_identical_are_only_INFO(tmp_path):
    for name in ("a", "b"):
        d = tmp_path / "builds" / name
        d.mkdir(parents=True)
        (d / "same.blend").write_bytes(b"identical bytes")
    hit = next(r for r in A.basename_lineage_collisions(tmp_path)
               if r.get("name") == "same.blend")
    assert hit["severity"] == A.INFO
    assert hit["distinct_contents"] == 1


def test_the_lineage_map_names_the_actual_paths(tmp_path):
    """A finding that says "there is a collision" without saying WHICH
    files is a finding nobody can act on."""
    for name in ("first", "second"):
        d = tmp_path / "builds" / name
        d.mkdir(parents=True)
        (d / "x.blend").write_bytes(name.encode())
    hit = next(r for r in A.basename_lineage_collisions(tmp_path)
               if r.get("name") == "x.blend")
    joined = json.dumps(hit["lineages"])
    assert "builds/first/x.blend" in joined
    assert "builds/second/x.blend" in joined


# ---------------------------------------------------------------------
# 2 - the live tree
# ---------------------------------------------------------------------

def test_the_live_sweep_runs_every_check_without_erroring():
    report = A.sweep(REPO_ROOT)
    assert report["checks_failed"] == [], report["checks_failed"]
    assert len(report["checks_run"]) >= 5


def test_the_live_tree_still_has_the_c15_solved_collision():
    """Pinned deliberately. If this ever stops failing, either the
    hazard was fixed -- in which case delete this test and say so -- or
    the detector stopped looking."""
    rows = A.basename_lineage_collisions(REPO_ROOT)
    hit = [r for r in rows if r.get("name") == "c15_solved.blend"]
    if not hit:
        pytest.skip("builds/ not present (a fresh clone)")
    assert hit[0]["distinct_contents"] >= 2
    assert hit[0]["severity"] == A.CRITICAL


def test_findings_are_severity_sorted_into_actionable_buckets():
    report = A.sweep(REPO_ROOT)
    for row in report["findings"]:
        assert row["severity"] in (A.CRITICAL, A.WARN, A.INFO)
        assert row["what"].strip()
        assert row["check"].strip()


# ---------------------------------------------------------------------
# 3 - it must not be cleanup
# ---------------------------------------------------------------------

def test_no_check_can_delete_prune_restore_or_promote():
    """Forensics, not cleanup. Gary's rule, enforced on the source."""
    source = (REPO_ROOT / "factory" / "archaeology.py").read_text(
        encoding="utf-8")
    for forbidden in ("shutil.rmtree", "os.remove", "unlink(",
                      "git clean", "git gc", "git prune", "git reset",
                      "write_text(", "write_bytes("):
        assert forbidden not in source, (
            f"archaeology.py contains {forbidden!r}; this module "
            f"reports and never repairs")


def test_it_says_what_it_is_and_how_to_read_it():
    report = A.sweep(REPO_ROOT)
    assert "not cleanup" in report["what_this_is"]
    assert "quarantined module SHOULD be unreferenced" in \
        report["how_to_read_it"]


# ---------------------------------------------------------------------
# 4 - missing VERIFIED artefacts is a contradiction, not attrition
# ---------------------------------------------------------------------

def test_a_reported_event_with_a_missing_artifact_is_not_a_finding(
        tmp_path):
    """REPORTED means nobody re-derived the hash -- the bytes being gone
    is WHY it is REPORTED, not a contradiction."""
    (tmp_path / ".git").mkdir()
    from factory.chronicle.writer import Chronicle
    c = Chronicle(tmp_path, "lord-zyvrax")
    c.append("note", actor_type="lead", status="REPORTED",
             logical_key="k", subject={"path": "gone.blend",
                                       "sha256": "a" * 64})
    assert A.missing_referenced_artifacts(tmp_path) == []


def test_a_verified_event_with_a_missing_artifact_is_critical(tmp_path):
    (tmp_path / ".git").mkdir()
    artefact = tmp_path / "candidate.blend"
    artefact.write_bytes(b"bytes")
    from factory.chronicle.proposal import sha256_file
    from factory.chronicle.writer import Chronicle
    c = Chronicle(tmp_path, "lord-zyvrax")
    c.append("measured", actor_type="instrument", status="VERIFIED",
             logical_key="k",
             subject={"path": "candidate.blend",
                      "sha256": sha256_file(artefact)})
    artefact.unlink()

    rows = A.missing_referenced_artifacts(tmp_path)
    assert rows and rows[0]["severity"] == A.CRITICAL
    assert "contradiction" in rows[0]["what"]
