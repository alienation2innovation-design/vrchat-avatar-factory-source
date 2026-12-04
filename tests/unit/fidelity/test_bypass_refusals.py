"""Four routes reach adoption, and none of them may take a short cut.

THE SHAPE OF A BYPASS. `factory.fidelity.collectability` refuses a
quarantined lane, and that is worth nothing on its own -- because the
question "may this be used?" is asked in four other places, each of which
used to answer it for itself:

  tools/af/wave.py:724      `row["integration_ready"] = not row["problems"]`
                            -- process completion plus output hashes, i.e.
                            a worker exited and its files did not move
  tools/af/schedule.py      `outcome == "DELIVERED"` -> ACCEPT, taking the
                            lane's own word for itself
  tools/af/thumb_adoption.py five checks over numbers lifted out of the
                            lane's result.json, read SIX times, uncached
  tools/af/qa.py            an audit that rebuilds and compares, and never
                            asks whether the lane was entitled to deliver

Each is a perfectly good check of the thing it checks. None of them is a
check of ENTITLEMENT, and a candidate that reached any one of them would
have been adopted, made current, called integration-ready, or put through
the visual gate.

So every one of the four gets the same fixture: a lane that filed a
genuine, internally consistent `QUARANTINED_UNMEASURED` chain -- terminal,
durably collected, adoptable by nobody -- and every route must refuse it.

AND THE BOUNDARY EACH TIME. A route that refused everything would pass
every test above while being useless, so each refusal is paired with the
same lane filing a supported DELIVERED chain and being accepted.

Marked `record_not_live`: each negative case is a record that would have
been read as live entitlement.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "af"))
sys.path.insert(0, str(REPO))

import laneresult  # noqa: E402
import schedule  # noqa: E402
import thumb_adoption  # noqa: E402
import wave as wavemod  # noqa: E402

from factory.fidelity import certificate as CERT  # noqa: E402
from factory.fidelity import collectability as K  # noqa: E402
from factory.fidelity import context as C  # noqa: E402
from factory.fidelity import dagprojection as P  # noqa: E402
from factory.fidelity import sealed  # noqa: E402

pytestmark = pytest.mark.record_not_live

UTC = "2026-09-10T00:00:00Z"
TASK = "synthetic-lane"
NAMESPACE = "builds/_agents/%s/" % TASK


def _mission():
    dag = {"schema_version": "af-dag-0.1.0", "milestone": "AF-SYNTHETIC",
           "nodes": [{"task_id": TASK, "resource": "host", "writes": True,
                      "depends_on": [], "state": "READY"}]}
    return C.mission_authority_context(
        avatar="synthetic-avatar", milestone="AF-SYNTHETIC", lineage="syn1",
        projection=P.project(dag), ruling_digests=[], authority_events=[],
        utc=UTC)


def _prerun():
    return C.pre_run_context(
        mission=_mission(), task_id=TASK, attempt_id="attempt-1",
        dependency_claims=[], base_sha="0" * 40, input_artifact_hashes={},
        owned_paths=[NAMESPACE], forbidden_paths=["builds/"], utc=UTC)


def _manifest():
    return {"schema_version": "af-task-0.1.0", "task_id": TASK,
            "milestone": "AF-SYNTHETIC", "role": "candidate-worker",
            "output_namespace": NAMESPACE,
            "owned_paths": [NAMESPACE], "forbidden_paths": ["builds/"],
            "worktree_path": "worktrees/%s" % TASK,
            "required_outputs": [NAMESPACE + "result.json",
                                 NAMESPACE + "thing.txt"],
            "base_sha": "0" * 40, "branch": "agents/%s" % TASK,
            "input_artifact_hashes": {}, "required_tests": [],
            "canonical_write": False, "completion_commit": None,
            "created_resources": [], "qa_status": "pending",
            "integration_status": "pending", "status": "created"}


@pytest.fixture(params=["QUARANTINED", "DELIVERED"])
def lane(request, tmp_path):
    """A real, internally consistent evidence chain on disk.

    Parametrised so every refusal below is measured against the SAME
    fixture in its accepting form. A route that refused everything would
    otherwise pass every negative test in this file.
    """
    quarantined = request.param == "QUARANTINED"
    outcome = K.QUARANTINED if quarantined else "DELIVERED"
    root = tmp_path / "repo"
    namespace = root / NAMESPACE
    namespace.mkdir(parents=True)
    (namespace / "thing.txt").write_text("the artefact\n", encoding="utf-8",
                                         newline="\n")
    thing = hashlib.sha256((namespace / "thing.txt").read_bytes()).hexdigest()

    certificate = sealed.seal({
        "schema": CERT.CERTIFICATE_SCHEMA,
        "verdict": CERT.UNMEASURED if quarantined else CERT.SUPPORTED,
        "refusals": [],
        "scope": {"covers": ["the bytes of thing.txt"],
                  "excludes": ["anything about how it looks"]},
        "subject": {"artifact_ids": [NAMESPACE + "thing.txt"]},
        "utc": UTC})
    receipt = C.post_run_receipt(
        pre_run=_prerun(), run_id="run-1", outcome=outcome,
        certificate_digest=certificate["digest"],
        artifact_ids=[NAMESPACE + "thing.txt"],
        artifact_byte_hashes={NAMESPACE + "thing.txt": thing},
        artifact_disposition="QUARANTINED" if quarantined else "ADOPTABLE",
        utc=UTC)
    result = {
        "schema_version": laneresult.SCHEMA_VERSION_V2,
        "task_id": TASK, "outcome": outcome,
        "receipt_digest": receipt["digest"],
        "headline": "the synthetic lane produced one synthetic artefact",
        "produced": [{"path": NAMESPACE + "thing.txt", "what": "one line"}],
        "tests": [], "assumptions": [], "deliberately_not_done": [],
        "open_for_the_lead": [], "blockers": [],
        "approves": "nothing", "rights": "no rights dimension"}
    state = K.seal_receipt_anchor(
        {"status": "finished",
         "completion": {"commit": "0" * 40,
                        "output_hashes": {NAMESPACE + "thing.txt": thing}}},
        receipt["digest"])

    for name, doc in (("result.json", result), ("receipt.json", receipt),
                      ("certificate.json", certificate),
                      ("task.state.json", state)):
        (namespace / name).write_text(json.dumps(doc, indent=2),
                                      encoding="utf-8", newline="\n")

    return {"root": root, "manifest": _manifest(), "quarantined": quarantined,
            "namespace": namespace, "outcome": outcome}


# ---------------------------------------------------------------------
# the four routes
# ---------------------------------------------------------------------

def test_wave_route_cannot_bypass(lane):
    """`row["integration_ready"] = not row["problems"]` was the single
    decision point, and it derived entitlement from a worker exiting."""
    disposition = wavemod._lane_disposition(lane["manifest"], lane["root"])
    assert disposition is not None, (
        "the wave route did not consult the lane's evidence chain at all")
    assert disposition.integration_ready is (not lane["quarantined"])


def test_scheduler_route_cannot_bypass(lane):
    """`outcome == "DELIVERED"` -> ACCEPT took the lane's own word."""
    adoptable, why = schedule._disposition_allows_adoption(TASK, lane["root"])
    assert adoptable is (not lane["quarantined"]), why
    if lane["quarantined"]:
        assert "cannot accept" in why or "outcome" in why


def test_thumb_adoption_cannot_bypass_disposition_enforcement(lane):
    """It returns ADOPT from five separate places, over numbers lifted
    out of `result.json` -- read six times in one call, uncached, with no
    check that the six reads saw the same bytes."""
    row = thumb_adoption._disposition_gate(lane["namespace"])
    assert row is not None
    if lane["quarantined"]:
        assert row["verdict"] == thumb_adoption.STOP
        assert "does not support adoption" in row["why"]
    else:
        assert row["verdict"] == thumb_adoption.ADOPT


def test_qa_launch_route_cannot_bypass_disposition_enforcement(lane):
    """The audit rebuilds and compares. It never asked whether the lane
    was entitled to deliver, so a quarantined candidate would rebuild
    deterministically and be declared ELIGIBLE_FOR_VISUAL_GATE."""
    import qa
    adoptable, why = qa._candidate_disposition(lane["manifest"],
                                               lane["root"])
    assert adoptable is (not lane["quarantined"]), why


def test_direct_broker_route_cannot_bypass(lane):
    """The shared validator itself, on the same fixture, so the four
    routes above are demonstrably consistent with it rather than merely
    similar."""
    read = {name: json.loads((lane["namespace"] / name).read_text(
        encoding="utf-8"))
        for name in ("result.json", "receipt.json", "certificate.json",
                     "task.state.json")}
    disposition = K.validate_evidence_binding(
        read["certificate.json"], read["receipt.json"], read["result.json"],
        K.read_receipt_anchor(read["task.state.json"]),
        manifest=lane["manifest"])
    assert disposition.adoptable is (not lane["quarantined"])
    assert disposition.collectable is True, (
        "quarantine is COLLECTED. Refusing to collect it would delete the "
        "only record that it happened, which is the opposite of the point.")


# ---------------------------------------------------------------------
# a legacy lane is not swept up
# ---------------------------------------------------------------------

def test_a_legacy_lane_is_reported_as_not_covered_not_as_refused(tmp_path):
    """BOUNDARY, and it is the one that would have broken everything.

    No lane in this repository files a v2 chain yet. A seam that treated
    "no chain" as "refused" would fail every candidate, every wave and
    every audit -- which is not fail-closed, it is breaking the route to
    enforce a rule at a seam that has no inputs. Each route returns None
    or its legacy answer, and SAYS SO.
    """
    root = tmp_path / "repo"
    namespace = root / NAMESPACE
    namespace.mkdir(parents=True)
    (namespace / "result.json").write_text(json.dumps({
        "schema_version": laneresult.SCHEMA_VERSION, "task_id": TASK,
        "outcome": "DELIVERED", "headline": "a legacy lane filed a legacy "
                                            "result document",
        "produced": [], "tests": [], "assumptions": [],
        "deliberately_not_done": [], "open_for_the_lead": [], "blockers": [],
        "approves": "nothing", "rights": "none"}), encoding="utf-8",
        newline="\n")

    assert wavemod._lane_disposition(_manifest(), root) is None
    assert schedule._disposition_allows_adoption(TASK, root) == (None, "")
    assert thumb_adoption._disposition_gate(namespace) is None
    import qa
    assert qa._candidate_disposition(_manifest(), root) == (None, "")


def test_a_lane_with_no_namespace_at_all_is_not_covered(tmp_path):
    """The other absence: nothing on disk. Also not a refusal, and also
    not a pass."""
    root = tmp_path / "empty"
    root.mkdir()
    assert wavemod._lane_disposition(_manifest(), root) is None
    assert schedule._disposition_allows_adoption(TASK, root) == (None, "")


# ---------------------------------------------------------------------
# and the routes are demonstrably wired, not merely importable
# ---------------------------------------------------------------------

@pytest.mark.parametrize("module,symbol", [
    ("tools/af/wave.py", "_lane_disposition"),
    ("tools/af/schedule.py", "_disposition_allows_adoption"),
    ("tools/af/thumb_adoption.py", "_disposition_gate"),
    ("tools/af/qa.py", "_candidate_disposition"),
])
def test_each_route_calls_the_shared_validator(module, symbol):
    """A helper nobody calls is a comment. Each route's DECISION site must
    reference its own gate, not merely define one."""
    body = (REPO / module).read_text(encoding="utf-8")
    assert "validate_evidence_binding" in body, module
    assert body.count(symbol) >= 2, (
        "%s defines %s and never calls it" % (module, symbol))


#: The exact line at each decision site that consumes the disposition.
#:
#: A SOURCE-LEVEL RATCHET, AND IT IS HERE BECAUSE MUTATION TESTING SHOWED
#: IT WAS NEEDED. The behavioural tests above call each gate directly, so
#: cutting the wire between a gate and the decision it is supposed to
#: govern left them ALL GREEN: stubbing wave's `disposition = None` broke
#: only the census, and removing qa's `check(...)` call broke nothing at
#: all. Testing a helper is not testing that anything uses it.
#:
#: `_collect_lane` below is the behavioural counterpart for the wave
#: route. qa's decision lives inside `audit()`, which spawns two full
#: rebuilds, so this ratchet stands in for it deliberately rather than
#: by omission.
DECISION_LINES = {
    "tools/af/wave.py":
        'row["integration_ready"] = disposition.integration_ready',
    "tools/af/schedule.py":
        'adoptable, why = _disposition_allows_adoption(task_id, repo_root)',
    "tools/af/thumb_adoption.py":
        'disposition_row = _disposition_gate(ns)',
    "tools/af/qa.py":
        'check("candidate_disposition", _adoptable, _why)',
}


@pytest.mark.parametrize("module", sorted(DECISION_LINES))
def test_the_wire_between_the_gate_and_the_decision_is_intact(module):
    line = DECISION_LINES[module]
    body = (REPO / module).read_text(encoding="utf-8")
    assert line in body, (
        "%s no longer consumes its disposition at the decision site. The "
        "expected line was: %s. If this moved deliberately, update "
        "DECISION_LINES -- but check first that the decision still reads "
        "the gate, because cutting that wire leaves every behavioural test "
        "in this file green." % (module, line))
