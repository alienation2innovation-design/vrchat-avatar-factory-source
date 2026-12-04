"""A PARTIAL lane must not silently satisfy its successors' edges.

On 2026-09-04 `z11-hand-shell` finished PARTIAL. Its acceptance had read, in
its own words: "the palm carrying the loops its arch and depth need, and
knuckle geometry existing to be found. hand spread final, because ruling 5
gates the thumb on it."  It delivered the fingertips, none of those three,
and said so plainly.  The scheduler then offered `z12-thumb-solver` as READY
-- because `TERMINAL_OK` was `{"DELIVERED", "PARTIAL"}` -- and ruling 5 gates
the thumb on exactly the parts that were missing.

The incentive is the worst part: a lane that reports shortfall accurately was
treated identically to one that met its bar.  These tests pin the repair, and
each one is written so that reverting the repair turns it red.
"""
import json

import pytest

from tools.af import frontier


@pytest.fixture
def dag(tmp_path, monkeypatch):
    """A two-node DAG whose head finishes PARTIAL, on a fake repo."""
    repo = tmp_path
    (repo / "agents" / "dag").mkdir(parents=True)
    monkeypatch.setattr(frontier, "REPO", repo)

    def write(head_extra=None):
        doc = {
            "schema_version": "af-dag-0.1.0",
            "resource_classes": {"host": {"capacity": 4}},
            "nodes": [
                dict({"task_id": "head", "state": "RUNNING", "resource": "host",
                      "writes": True, "depends_on": []}, **(head_extra or {})),
                {"task_id": "tail", "state": "BLOCKED", "resource": "host",
                 "writes": True, "depends_on": ["head"]},
            ],
        }
        (repo / "agents" / "dag" / "m.json").write_text(
            json.dumps(doc), encoding="utf-8")

    def outcome(task_id, value):
        ns = repo / "builds" / "_agents" / task_id
        ns.mkdir(parents=True, exist_ok=True)
        (ns / "result.json").write_text(
            json.dumps({"outcome": value}), encoding="utf-8")

    # the frontier must not consult the real machine from a unit test
    monkeypatch.setattr(frontier, "_live_workers", lambda: 0)
    return write, outcome


def _where(result, task_id):
    for bucket in ("ready", "blocked", "running", "done", "closed"):
        if task_id in result.get(bucket, []):
            return bucket
    return "missing"


def test_a_delivered_head_unblocks_its_successor(dag):
    """The control. Without this, a red below proves only that nothing runs."""
    write, outcome = dag
    write()
    outcome("head", "DELIVERED")
    assert _where(frontier.evaluate("m"), "tail") == "ready"


def test_an_unadjudicated_partial_does_not_unblock_its_successor(dag):
    """THE REGRESSION. This is z11-hand-shell -> z12-thumb-solver exactly."""
    write, outcome = dag
    write()
    outcome("head", "PARTIAL")
    result = frontier.evaluate("m")
    assert _where(result, "tail") == "blocked", (
        "a PARTIAL satisfied a dependency edge with no adjudication; this is "
        "the defect that offered the thumb solver in violation of ruling 5")
    assert result["ready"] == [], (
        f"nothing may be READY here; got {result['ready']}")


def test_an_adjudication_naming_the_successor_unblocks_it(dag):
    """The escape hatch works -- but only where it was actually written."""
    write, outcome = dag
    write({"partial_adjudication": {
        "tail": "the part head skipped is tail's whole scope"}})
    outcome("head", "PARTIAL")
    assert _where(frontier.evaluate("m"), "tail") == "ready"


def test_an_adjudication_naming_a_DIFFERENT_successor_does_not_transfer(dag):
    """An adjudication is per-successor, and this is the whole point of it.

    hand-shell's PARTIAL was adjudicated for the palm lane and NOT for the
    thumb solver.  If the presence of any adjudication unblocked everything,
    the mechanism would be a rubber stamp -- one waiver written for the
    successor it genuinely does not block, silently covering the successor
    it does.
    """
    write, outcome = dag
    write({"partial_adjudication": {"some-other-lane": "unrelated"}})
    outcome("head", "PARTIAL")
    assert _where(frontier.evaluate("m"), "tail") == "blocked"


def test_an_empty_adjudication_reason_does_not_count(dag):
    """A key present with no reason is not a decision anybody made."""
    write, outcome = dag
    write({"partial_adjudication": {"tail": ""}})
    outcome("head", "PARTIAL")
    assert _where(frontier.evaluate("m"), "tail") == "blocked"


def test_the_live_campaign_dag_still_blocks_the_thumb_on_the_palm(dag):
    """Not a synthetic: read the shipped DAG and assert ruling 5 holds in it.

    A synthetic graph can prove the mechanism and still leave the real
    campaign mis-wired, which is how this defect survived in the first
    place.
    """
    import pathlib
    real = json.loads(
        (pathlib.Path(__file__).resolve().parents[3] / "agents" / "dag" /
         "af-r14.json").read_text(encoding="utf-8"))
    nodes = {n["task_id"]: n for n in real["nodes"]}

    thumb = nodes["z12-thumb-solver"]
    assert "z11-palm-shell" in thumb["depends_on"], (
        "ruling 5 gates the thumb on the palm; the DAG must say so")

    adj = nodes["z11-hand-shell"].get("partial_adjudication", {})
    assert adj.get("z11-palm-shell"), (
        "the palm lane's edge is the one adjudication that was intended")

    # THIS ASSERTED "never", AND NEVER WAS TOO STRONG -- my own guard,
    # written while the palm was unauthored, pinning a state the
    # campaign then correctly moved past. It is the same shape I spent
    # the session finding in other lanes' tests: a test that goes red
    # when the tree IMPROVES is measuring the backlog.
    #
    # What is actually true is CONDITIONAL. z11-hand-shell's PARTIAL may
    # be adjudicated for the thumb solver only once the three criteria
    # it missed are CLOSED -- which is what z11-palm-shell did: it
    # authored the palm, and it measured the spread contradiction out of
    # existence (the palm is 97.1796mm and contains the 74.9426mm
    # spread). So the adjudication is legitimate exactly when the palm
    # lane is DELIVERED, and it must say so in writing.
    if "z12-thumb-solver" in adj:
        assert nodes["z11-palm-shell"].get("state") == "DELIVERED", (
            "the thumb solver's edge may only be adjudicated once "
            "z11-palm-shell has DELIVERED the preconditions ruling 5 "
            "gates it on; adjudicating it earlier is the waiver this "
            "whole mechanism exists to prevent")
        reason = adj["z12-thumb-solver"]
        assert len(reason) > 200, (
            "an adjudication of the campaign's most gated edge needs its "
            "reasoning written out, not a phrase")
        assert "palm" in reason.lower(), reason


def test_z21_cannot_run_around_unresolved_z25_evidence(monkeypatch,
                                                       tmp_path):
    """The feasibility lane is a real edge, not an advisory `unlocks` note.

    z25 was DELIVERED-ROUTE-C by Gary's ruling of 2026-09-06, so the old
    form of this test -- which pinned it as READY with PARTIAL evidence --
    no longer describes anything true. It is REPLACED rather than deleted,
    because the thing it was guarding still needs guarding: a successor
    must not become reachable because the DAG SAYS a predecessor
    finished.

    `_lead_outcome` is what makes that safe, and this proves it in both
    directions on the LIVE node: the state alone is not enough, the named
    evidence file must exist.
    """
    import pathlib
    real = json.loads(
        (pathlib.Path(__file__).resolve().parents[3] / "agents" / "dag" /
         "af-r14.json").read_text(encoding="utf-8"))
    nodes = {node["task_id"]: node for node in real["nodes"]}

    z25 = nodes["z25-thumb-pinch-feasibility"]
    z21 = nodes["z21-hinge-writer-multiaxis"]

    assert "z25-thumb-pinch-feasibility" in z21["depends_on"]
    assert z25["state"] == "DELIVERED"
    assert z25["delivered_by"] == "lead"
    assert z25["partial_evidence_status"] == "DELIVERED_ROUTE_C"
    # The delivery names its own limit rather than implying full validity.
    assert "thumb-collar weight override" in z25["delivered_scope"]
    assert z25["terminal_classification"].startswith("C ")
    assert "remaining_engineering_blockers" not in z25
    assert z25["transferred_to_z21"]

    # It MEASURES delivered, against a file that is really there.
    assert frontier._lead_outcome(z25) == "DELIVERED"

    # And the state alone cannot do it. Point the repo at an empty tree
    # and the same node measures nothing at all.
    monkeypatch.setattr(frontier, "REPO", tmp_path)
    assert frontier._lead_outcome(z25) is None
    assert frontier._lead_outcome(dict(z25, evidence=None)) is None
    assert frontier._lead_outcome(dict(z25, delivered_by=None)) is None


def test_nothing_schedulable_depends_on_a_closed_node(dag):
    """A closed node never satisfies a dependent, so depending on one is
    permanent unreachability wearing the costume of "blocked".

    Found 2026-09-04 on the campaign's OWN ENDPOINT.
    `HUMAN_BOUNDARY:visual-review` still depended on `z6-shoulder-board`,
    which had been killed and marked TERMINAL.  `evaluate()` is explicitly
    written so that closing a node says it will NOT be done rather than
    that it WAS -- which is right -- and the consequence was that the goal
    of the whole campaign sat behind an edge nothing could ever satisfy.
    The frontier would have printed it as blocked, forever, and never once
    said it was impossible.

    A stale edge is cheap to fix and expensive to notice, so it gets a
    test rather than vigilance.
    """
    import pathlib
    real = json.loads(
        (pathlib.Path(__file__).resolve().parents[3] / "agents" / "dag" /
         "af-r14.json").read_text(encoding="utf-8"))
    nodes = {n["task_id"]: n for n in real["nodes"]}
    closed = {"CLOSED_BY_RULING", "TERMINAL"}

    stranded = [
        f"{n['task_id']} <- {dep} ({nodes[dep]['state']})"
        for n in real["nodes"] if n.get("state") not in closed
        for dep in n.get("depends_on", [])
        if nodes.get(dep, {}).get("state") in closed
    ]
    assert stranded == [], (
        "these nodes can never become READY, because a closed dependency "
        f"never satisfies an edge: {stranded}")


def test_the_human_boundary_is_the_visual_packet_and_is_reachable(dag):
    """Gary's rulings moved the boundary; the graph must have moved with it.

    The old boundary was "Gary chooses a shoulder elevation on the corrected
    board".  His 2026-09-04 rulings settled that question outright, and the
    only remaining interruption is the finished visual packet -- which he
    was explicit is NOT another campaign report.
    """
    import pathlib
    real = json.loads(
        (pathlib.Path(__file__).resolve().parents[3] / "agents" / "dag" /
         "af-r14.json").read_text(encoding="utf-8"))
    nodes = {n["task_id"]: n for n in real["nodes"]}

    boundary = nodes["HUMAN_BOUNDARY:visual-review"]
    assert boundary["depends_on"] == ["z14-review-packet"], (
        "the one remaining human boundary must hang off the packet that "
        f"actually produces it; got {boundary['depends_on']}")
    assert nodes["z14-review-packet"].get("state") not in {
        "CLOSED_BY_RULING", "TERMINAL"}, (
        "the packet node itself is closed, so the boundary is unreachable")
