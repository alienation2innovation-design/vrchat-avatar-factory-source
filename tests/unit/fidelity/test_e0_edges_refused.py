"""A quarantined lane is neither done nor startable, and closes no edge.

THE OBVIOUS FIX WAS WRONG, and it is worth naming because it looks
right. Returning "E0_QUARANTINED" from `_lane_outcome` produces
`measured = "FINISHED:E0_QUARANTINED"` at frontier.py:623 -- and both
`satisfied()` and the `done` bucket branch on the `FINISHED:` PREFIX, not
on the outcome. So the lane would have counted as finished, closed its
dependents' edges, and never appeared in `withheld`: the quarantine
would have read as a delivery.

The measured value therefore gets its own prefix, `QUARANTINED:`, on its
own branch. The lane is then in no bucket that means progress, and it is
reported in `withheld` so the board says out loud that work is being
held rather than silently omitting it -- which is the `empty_withheld_list`
failure this repository has already had once.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
if str(REPO / "tools" / "af") not in sys.path:
    sys.path.insert(0, str(REPO / "tools" / "af"))

import frontier  # noqa: E402
import plan as planmod  # noqa: E402
import qa  # noqa: E402
import schedule  # noqa: E402
import thumb_adoption  # noqa: E402
import wave as wavemod  # noqa: E402

from tests.unit.fidelity import e0fixtures  # noqa: E402
from tests.unit.fidelity.conftest import publish_chain  # noqa: E402

TASK_V1 = e0fixtures.TASK_V1
TASK_V2 = e0fixtures.TASK_V2
NS_V1 = e0fixtures.NS_V1
NS_V2 = e0fixtures.NS_V2
MILESTONE = "AF-SYNTHETIC"
DEPENDENT = "beta"


def _dag(root: Path, first: str) -> None:
    """A two-node graph: `first`, and a `beta` that depends on it."""
    path = root / "agents" / "dag" / ("%s.json" % MILESTONE.lower())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": "af-dag-0.1.0",
        "milestone": MILESTONE,
        "resource_classes": {"host": {"capacity": 4, "why": "synthetic"},
                             "blender": {"capacity": 1, "why": "synthetic"},
                             "unity": {"capacity": 1, "why": "synthetic"}},
        "nodes": [
            {"task_id": first, "resource": "host", "writes": True,
             "weight": "small", "depends_on": [], "state": "READY"},
            {"task_id": DEPENDENT, "resource": "host", "writes": True,
             "weight": "small", "depends_on": [first], "state": "READY"},
        ]}, indent=2, sort_keys=True), encoding="utf-8", newline="\n")


@pytest.fixture
def e0_frontier(repo_with_v2_result: Path,
                monkeypatch: pytest.MonkeyPatch) -> dict:
    _dag(repo_with_v2_result, TASK_V2)
    monkeypatch.setattr(frontier, "REPO", repo_with_v2_result)
    return frontier.evaluate(MILESTONE)


@pytest.fixture
def legacy_frontier(repo_with_v1_result: Path,
                    monkeypatch: pytest.MonkeyPatch) -> dict:
    _dag(repo_with_v1_result, TASK_V1)
    monkeypatch.setattr(frontier, "REPO", repo_with_v1_result)
    return frontier.evaluate(MILESTONE)


# ---------------------------- the frontier ---------------------------

def test_a_quarantined_lane_is_in_no_bucket_that_means_progress(
        e0_frontier: dict) -> None:
    assert TASK_V2 in e0_frontier["quarantined"]
    assert TASK_V2 not in e0_frontier["done"]
    assert TASK_V2 not in e0_frontier["ready"]
    assert TASK_V2 not in e0_frontier["startable_now"]
    assert TASK_V2 not in e0_frontier["running"]


def test_a_quarantined_lane_is_reported_as_withheld(e0_frontier: dict) -> None:
    """Silence would read as 'nothing is being held'."""
    rows = [row for row in e0_frontier["withheld"]
            if row["task_id"] == TASK_V2]
    assert rows, e0_frontier["withheld"]
    assert rows[0]["reason"] == "E0_QUARANTINED"
    assert rows[0]["why"]


def test_a_quarantined_lane_does_not_close_its_dependents_edge(
        e0_frontier: dict) -> None:
    assert DEPENDENT in e0_frontier["blocked"]
    assert TASK_V2 in e0_frontier["blocked"][DEPENDENT]


def test_a_cutoff_legacy_lane_still_closes_its_edge(
        legacy_frontier: dict) -> None:
    """THE CONTROL. 239 lanes depend on this reading."""
    assert TASK_V1 in legacy_frontier["done"]
    assert DEPENDENT not in legacy_frontier["blocked"]


# ---------------------------- the consumers --------------------------

def test_schedule_adoption_returns_false_with_the_quarantine_reason(
        repo_with_v2_result: Path) -> None:
    ok, why = schedule._disposition_allows_adoption(TASK_V2,
                                                    repo_with_v2_result)
    assert ok is False
    assert "no durable approval" in why


def test_schedule_integration_status_cannot_accept_a_quarantined_lane(
        repo_with_v2_result: Path) -> None:
    """`integration_status == "integrated"` returned ACCEPT before any
    disposition was consulted. A field in the manifest is a claim."""
    path = repo_with_v2_result / "agents" / "tasks" / ("%s.json" % TASK_V2)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["integration_status"] = "integrated"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True),
                    encoding="utf-8", newline="\n")
    row = schedule.verify_task(TASK_V2, repo_with_v2_result)
    assert row["verdict"] != "ACCEPT", row


def test_schedule_integration_status_still_accepts_a_cutoff_legacy_lane(
        repo_with_v1_result: Path) -> None:
    path = repo_with_v1_result / "agents" / "tasks" / ("%s.json" % TASK_V1)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["integration_status"] = "integrated"
    path.write_text(json.dumps(doc, indent=2, sort_keys=True),
                    encoding="utf-8", newline="\n")
    row = schedule.verify_task(TASK_V1, repo_with_v1_result)
    assert row["verdict"] == "ACCEPT"
    assert any("already integrated" in reason for reason in row["reasons"])


def test_thumb_adoption_stops_on_a_quarantined_lane(
        repo_with_v2_result: Path) -> None:
    row = thumb_adoption._disposition_gate(repo_with_v2_result / NS_V2)
    assert row is not None
    assert row["verdict"] == thumb_adoption.STOP
    assert "no durable approval" in row["why"]


def test_qa_candidate_disposition_returns_false(
        repo_with_v2_result: Path, MANIFEST_V2: dict) -> None:
    ok, why = qa._candidate_disposition(MANIFEST_V2, repo_with_v2_result)
    assert ok is False
    assert "no durable approval" in why


def test_wave_lane_disposition_reports_the_quarantine(
        repo_with_v2_result: Path, MANIFEST_V2: dict) -> None:
    """ITS CONTRACT IS NOT "RAISE". `_lane_disposition` raises
    BrokerLikeEvidenceError only when a chain fails to VALIDATE, and a
    quarantined chain validates perfectly -- that is the entire point of
    separating integrity from rights. So it returns a disposition, and
    what must be true is that the disposition grants nothing.

    An earlier version of this test asserted a raise and would have
    passed against a `_lane_disposition` that refused every E0 chain as
    corrupt, which is a different and much worse behaviour.
    """
    disposition = wavemod._lane_disposition(MANIFEST_V2, repo_with_v2_result)
    assert disposition is not None
    assert disposition.integrity_valid is True
    assert disposition.evidence_class == "E0_QUARANTINED"
    assert disposition.integration_ready is False


def test_wave_cannot_infer_integration_readiness_for_a_quarantined_lane(
        repo_with_v2_result: Path, MANIFEST_V2: dict) -> None:
    """The consumer of that disposition is what must refuse."""
    from factory.fidelity import collectability as K
    from factory.fidelity.identity import FidelityRefused
    disposition = wavemod._lane_disposition(MANIFEST_V2, repo_with_v2_result)
    with pytest.raises(FidelityRefused, match="no durable approval"):
        K.assert_integration_ready(disposition)


def test_plan_reconcile_does_not_integrate_a_quarantined_lane(
        repo_with_v2_result: Path) -> None:
    """plan.py turned a raw `integration_status` OR a merged completion
    commit into INTEGRATED, both without consulting a disposition."""
    doc = {"schema_version": "af-plan-0.1.0", "plan_id": "synthetic-plan",
           "tasks": [{"task_id": TASK_V2, "avatar": "synthetic-avatar",
                      "mission": "synthetic", "priority": "P1",
                      "state": "VERIFYING", "backend": "claude",
                      "read_or_write": "write", "human_boundary": False,
                      "timeout": 600, "resource_class": "LIGHT",
                      "depends_on": [],
                      "resource_profile": {"class": "LIGHT", "locks": []},
                      "capabilities": [],
                      "owned_paths": [NS_V2], "expected_outputs": [],
                      "verification": []}]}
    reconciled = planmod.reconcile(doc, repo_with_v2_result)
    states = {row["task_id"]: row["state"] for row in reconciled["tasks"]}
    assert states[TASK_V2] != "INTEGRATED"
