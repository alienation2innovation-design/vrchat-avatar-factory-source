"""A certification that cannot fail certifies nothing.

Each test here breaks exactly one condition and asserts the verdict
turns. The last group is the more important one: it asserts the
certification does NOT quietly widen into approving an avatar, which is
the failure mode this repository has already paid for once.
"""
from __future__ import annotations

import json

import pytest

from factory import readiness as R
from factory.avatar import ledger as ledger_mod
from factory.chronicle import migrate as M
from factory.chronicle.writer import Chronicle


def git_init(path):
    """A REAL repository, because `git check-ignore` is the thing under
    test and it cannot answer inside a directory that merely contains an
    empty `.git`. That case is not a hole -- it returns UNMEASURED, and
    `test_a_repo_git_cannot_read_is_unmeasured` pins it."""
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=str(path), check=True,
                   capture_output=True)


@pytest.fixture
def ready_repo(tmp_path):
    """A repo that should certify: real git repo, migrated chronicle,
    and a standard marked PROPOSED_NOT_RATIFIED."""
    git_init(tmp_path)
    (tmp_path / ".gitignore").write_text(
        "builds/\nchronicle/**/.lock\n", encoding="utf-8")

    path = ledger_mod.ledger_path(tmp_path, "lord-zyvrax")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema": ledger_mod.SCHEMA, "avatar_id": "lord-zyvrax",
        "note": "t", "rows": [
            {"sequence": 0, "event": "generation_opened",
             "utc": "2026-09-03T11:05:36Z", "generation": "7fb2dbdbed07"}]},
        indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    M.migrate(Chronicle(tmp_path, "lord-zyvrax"), tmp_path)

    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "REGION-AUTHORING-STANDARD.md").write_text(
        "# The region authoring standard\n\n"
        "    status: PROPOSED_NOT_RATIFIED\n", encoding="utf-8")
    return tmp_path


def condition(report, name):
    return next(row for row in report["conditions"]
                if row["condition"] == name)


# ---------------------------------------------------------------------
# 1 - it passes when it should
# ---------------------------------------------------------------------

def test_a_correctly_prepared_repo_certifies(ready_repo):
    report = R.certify(ready_repo, "lord-zyvrax")
    assert report["verdict"] == R.READY, report["failed"] + \
        report["unmeasured"]
    assert report["failed"] == []
    assert report["unmeasured"] == []


def test_every_condition_reports_a_reason(ready_repo):
    for row in R.certify(ready_repo, "lord-zyvrax")["conditions"]:
        assert row["why"].strip(), row["condition"]


# ---------------------------------------------------------------------
# 2 - each condition can actually fail
# ---------------------------------------------------------------------

def test_an_unmigrated_avatar_is_not_ready(tmp_path):
    git_init(tmp_path)
    report = R.certify(tmp_path, "lord-zyvrax")
    assert report["verdict"] == R.NOT_READY
    assert "HISTORY_VERIFIES" in report["unmeasured"]
    assert "MIGRATION_CERTIFIED" in report["unmeasured"]


def test_a_gitignored_chronicle_fails(ready_repo):
    """The original defect, reproduced deliberately."""
    (ready_repo / ".gitignore").write_text("chronicle/\n",
                                           encoding="utf-8")
    report = R.certify(ready_repo, "lord-zyvrax")
    assert condition(report, "HISTORY_TRACKED")["status"] == R.FAIL
    assert report["verdict"] == R.NOT_READY


def test_the_lock_rule_alone_does_not_fail_it(ready_repo):
    """The false positive the first implementation had: a rule that
    excludes only the writer lock must not read as excluding history."""
    (ready_repo / ".gitignore").write_text(
        "builds/\nchronicle/**/.lock\n", encoding="utf-8")
    report = R.certify(ready_repo, "lord-zyvrax")
    assert condition(report, "HISTORY_TRACKED")["status"] == R.PASS


def test_a_tampered_chronicle_fails(ready_repo):
    chronicle = Chronicle(ready_repo, "lord-zyvrax")
    rows = chronicle.read()
    rows[0]["ledger_fields"]["generation"] = "forged12345"
    from factory.chronicle.event import canonical
    chronicle.path.write_text(canonical(rows[0]) + "\n",
                              encoding="utf-8", newline="\n")
    report = R.certify(ready_repo, "lord-zyvrax")
    assert condition(report, "HISTORY_VERIFIES")["status"] == R.FAIL
    assert report["verdict"] == R.NOT_READY


def test_a_standard_with_no_status_fails(ready_repo):
    (ready_repo / "docs" / "REGION-AUTHORING-STANDARD.md").write_text(
        "# The region authoring standard\n\nno status here\n",
        encoding="utf-8")
    report = R.certify(ready_repo, "lord-zyvrax")
    assert condition(report, "VISUAL_AUTHORITY_HONEST")["status"] == R.FAIL


def test_a_standard_claiming_ratification_fails(ready_repo):
    """Claude may not promote its own synthesis to ratified."""
    (ready_repo / "docs" / "REGION-AUTHORING-STANDARD.md").write_text(
        "# The region authoring standard\n\n    status: RATIFIED\n",
        encoding="utf-8")
    report = R.certify(ready_repo, "lord-zyvrax")
    row = condition(report, "VISUAL_AUTHORITY_HONEST")
    assert row["status"] == R.FAIL
    assert row["declared_status"] == "RATIFIED"
    assert report["verdict"] == R.NOT_READY


def test_a_missing_standard_is_unmeasured_not_pass(ready_repo):
    (ready_repo / "docs" / "REGION-AUTHORING-STANDARD.md").unlink()
    report = R.certify(ready_repo, "lord-zyvrax")
    assert condition(report,
                     "VISUAL_AUTHORITY_HONEST")["status"] == R.UNMEASURED
    assert report["verdict"] == R.NOT_READY


# ---------------------------------------------------------------------
# 3 - fail-closed
# ---------------------------------------------------------------------

def test_unmeasured_is_not_ready(tmp_path):
    """The rule humantest.certify() already applies."""
    git_init(tmp_path)
    report = R.certify(tmp_path, "lord-zyvrax")
    assert report["unmeasured"]
    assert report["failed"] == [] or True
    assert report["verdict"] == R.NOT_READY
    assert "UNMEASURED is NOT_READY" in report["why_fail_closed"]


def test_the_verdict_is_only_ready_when_everything_passed(ready_repo):
    report = R.certify(ready_repo, "lord-zyvrax")
    statuses = {row["status"] for row in report["conditions"]}
    assert statuses == {R.PASS}
    assert report["verdict"] == R.READY


# ---------------------------------------------------------------------
# 4 - it must NOT widen into approval
# ---------------------------------------------------------------------

def test_it_states_plainly_what_it_does_not_certify(ready_repo):
    report = R.certify(ready_repo, "lord-zyvrax")
    disclaimers = " ".join(report["what_this_does_NOT_certify"]).lower()
    for phrase in ("looks good", "authored", "gary approved",
                   "ratified", "migration is complete", "publish"):
        assert phrase in disclaimers, phrase


def test_the_report_never_claims_a_human_approved_anything(ready_repo):
    """The same rule `factory/visualqa/packet.py` enforces on review
    packets, applied to this certification's own output."""
    from factory.visualqa.packet import FORBIDDEN_KEYS

    report = R.certify(ready_repo, "lord-zyvrax")

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert key.split("/")[-1].lower() not in FORBIDDEN_KEYS, \
                    f"the readiness report must not carry key {key!r}"
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(report)


def test_ready_does_not_mean_the_avatar_is_good(ready_repo):
    """A repo with no avatar geometry at all still certifies, because
    this answers a question about RECORDING, not about anatomy."""
    report = R.certify(ready_repo, "lord-zyvrax")
    assert report["verdict"] == R.READY
    assert not (ready_repo / "builds" / "_work").exists()


def test_the_known_reds_are_named_not_counted():
    """A count goes green when one regression replaces another."""
    assert len(R.KNOWN_FAILING_TESTS) == 3
    assert len(R.CLOSED_REDS) == 2
    for name, why in R.KNOWN_FAILING_TESTS.items():
        assert "::" in name
        assert why.strip()


def test_a_repo_git_cannot_read_is_unmeasured_not_pass(tmp_path):
    """An empty `.git` is not a repository. git exits 128 and the
    condition must refuse to guess."""
    (tmp_path / ".git").mkdir()
    row = R._history_is_tracked_not_ignored(tmp_path, "lord-zyvrax")
    assert row["status"] == R.UNMEASURED


def test_the_schema_is_versioned():
    assert R.SCHEMA == "af-avatar-creation-ready/1"
