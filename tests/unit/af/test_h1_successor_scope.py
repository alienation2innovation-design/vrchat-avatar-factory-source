"""z21's subject survives; z21's candidate state does not.

Gary, 2026-09-08: reconcile z21 with the H1 mission without
resurrecting the old repair lane. Keep `z21-hinge-writer-multiaxis`
terminal, preserve its history, and stand up a properly scoped H1
successor bound to the ACTUAL new hand candidate.

THE FAILURE THIS GUARDS AGAINST is specific and quiet. z21 accumulated
a great deal of hard-won measurement -- vertex sets, weight digests,
frozen controls, joint placements, axis numbers, pad gaps to four
decimal places -- and every one of them was measured on the FOUR-DIGIT
hand at 6071c3ee, which is the mesh being replaced. Carried into a new
five-digit candidate they would not fail loudly. They would score the
new hand against the old one's anatomy and produce numbers that look
like evidence.

So the distinction is asserted rather than trusted: the SUBJECT, the
TOOLS and the LESSONS transfer; the CANDIDATE STATE does not.
"""
from __future__ import annotations

import json
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DAG = json.loads((REPO_ROOT / "agents" / "dag" / "af-r14.json")
                 .read_text(encoding="utf-8"))
NODES = {n["task_id"]: n for n in DAG["nodes"]}
MANIFEST = json.loads(
    (REPO_ROOT / "agents" / "tasks" / "h1-rig-and-deformation.json")
    .read_text(encoding="utf-8"))

SUCCESSOR = "h1-rig-and-deformation"
OLD_LANE = "z21-hinge-writer-multiaxis"


# =====================================================================
# the old lane stays closed, and stays readable
# =====================================================================

def test_z21_stays_terminal_and_is_not_reopened():
    node = NODES[OLD_LANE]
    assert node["state"] == "TERMINAL"
    assert node["resource"] == "blender"


def test_z21_keeps_its_history():
    """Preserved, not summarised away.

    A terminal lane's measurements are the durable record of WHY the
    old hands were rejected. That record is worth more intact than
    resurrected, and it is worth more than a tidy node.
    """
    node = NODES[OLD_LANE]
    for field in ("closed_why", "outcome_note", "superseded_by",
                  "acceptance", "blocked_by"):
        assert node.get(field), f"z21 lost {field}"
    assert "6071c3ee" in node["outcome_note"], (
        "the candidate it measured must stay named")


def test_z21_points_forward_to_its_successor():
    """A terminal node with no forward pointer drops its subject.

    z21's subject -- a thumb that opposes and pinches, deformation that
    holds, a clearance certificate -- is unfinished. Closing the lane
    without naming an owner is how that becomes invisible.
    """
    forward = NODES[OLD_LANE]["succeeded_by"]
    assert forward["node"] == SUCCESSOR
    assert forward["what_transfers"]
    assert forward["what_does_not_transfer"]


# =====================================================================
# the successor is bound to the NEW candidate
# =====================================================================

def test_the_successor_exists_and_owns_rig_fit():
    """The gap it fills. Nothing in the H1 chain owned deformation.

    h1-rest-form-inspection reads, h1-construction-loop shapes,
    h1-unity-integration exports. Rig fit, weighting and clearance had
    no owner at all -- so the chain would have reached Unity with a
    hand that had never been weighted.
    """
    node = NODES[SUCCESSOR]
    assert node["succeeds"] == OLD_LANE
    assert node["resource"] == "blender", "it takes the capacity-1 lease"
    assert node["writes"] is True
    # UNITY MUST FOLLOW RIG AND DEFORMATION -- REACHED, NOT ADJACENT.
    #
    # This asserted `depends_on == [SUCCESSOR]` and went red on
    # 2026-09-09 when the pinch ruling inserted h1-open-close-motion
    # BETWEEN rig and Unity. The DAG was right and the assertion was
    # stale: exact-list equality pins one day's topology, so inserting a
    # correct node in the middle of a chain breaks a test whose own
    # stated intent the insertion satisfies. What the rule actually
    # says is that no path reaches Unity without passing through rig
    # and deformation first, and that is a reachability question.
    def _reaches(start, target, seen=None):
        seen = seen if seen is not None else set()
        if start in seen:
            return False
        seen.add(start)
        for dep in NODES.get(start, {}).get("depends_on", []):
            if dep == target or _reaches(dep, target, seen):
                return True
        return False

    assert _reaches("h1-unity-integration", SUCCESSOR), (
        "Unity must follow rig and deformation: exporting an unrigged "
        "hand verifies nothing about the bone and shape consumers")

    # And the stronger half, which exact equality never checked: EVERY
    # path must pass through it, not merely one.
    def _paths(node):
        deps = NODES.get(node, {}).get("depends_on", [])
        if not deps:
            return [[node]]
        out = []
        for dep in deps:
            for tail in _paths(dep):
                out.append([node] + tail)
        return out

    for path in _paths("h1-unity-integration"):
        assert SUCCESSOR in path, (
            "a route to Unity avoids rig and deformation entirely: "
            + " -> ".join(reversed(path)))


def test_both_sides_are_measured_independently():
    """Never one side inferred from the other's mirror.

    The old hands' two collars came from ONE function with ONE
    parameter set and still differed, because the Right's rest frame
    carried ZERO index attachment rows. A per-side number that was not
    per-side measured is not evidence.
    """
    text = NODES[SUCCESSOR]["measurements_come_from_the_new_candidate"]
    assert "independently" in text.lower()
    assert "mirror" in text.lower()
    assert "independently" in MANIFEST["notes"].lower()


def test_the_forbidden_list_names_every_old_hand_evidence_directory():
    """The enforcement, not the intention.

    A brief saying "do not carry old state" is a hope. These paths are
    where the vertex sets, weights, joint placements and PASS evidence
    actually live, and the broker refuses writes to them.
    """
    forbidden = set(MANIFEST["forbidden_paths"])
    for stale in ("docs/r14/evidence/z21-thumb-cause/",
                  "docs/r14/evidence/z21-web-ring/",
                  "docs/r14/evidence/z25-evaluated-refinement/",
                  "docs/r14/evidence/z26-digit-base-folds/",
                  "docs/r14/evidence/z28-web-repair/",
                  "docs/r14/evidence/z29-production-weights/",
                  "docs/r14/evidence/z30-collar/",
                  "docs/r14/evidence/z37-hand-form/"):
        assert stale in forbidden, stale

    # The four-digit hand's own writers, too. Reusing one of these is
    # how a four-digit assumption re-enters as an import rather than
    # as a number.
    for writer in ("blender_scripts/authoring/hand/handweight.py",
                   "blender_scripts/authoring/hand/handshell.py",
                   "blender_scripts/authoring/hand/handweb.py",
                   "blender_scripts/authoring/hand/handform.py"):
        assert writer in forbidden, writer


def test_the_gates_and_contracts_are_not_editable_from_this_lane():
    """A lane that can move its own gate cannot be evidence for itself."""
    forbidden = set(MANIFEST["forbidden_paths"])
    for pinned in ("factory/motion/gates.py",
                   "factory/motion/o4traj.py",
                   "factory/motion/data/o4_thresholds.json",
                   "contracts/", "schema/"):
        assert pinned in forbidden, pinned


def test_no_old_candidate_evidence_is_in_owned_paths():
    """It writes its own evidence and cannot overwrite anyone else's."""
    for owned in MANIFEST["owned_paths"]:
        assert SUCCESSOR in owned or owned.startswith(
            ("docs/r14/H1-", "docs/r14/evidence/h1-",
             "blender_scripts/authoring/hand/h1",
             "tests/unit/motion/test_h1")), owned


def test_the_carried_forward_items_are_tools_and_lessons_only():
    """Reuse validated tools and lessons -- not stale candidate state.

    Each reused tool is named WITH its known fault, because a tool
    whose fault is not carried alongside it is a trap: region_freeze
    prints PASS on a candidate it never compared, and both hand probes
    flip the palm-frame normal on the Right.
    """
    node = NODES[SUCCESSOR]
    reuse = " ".join(node["reuse_the_tools_not_the_state"])
    assert "lbs.py" in reuse
    assert "region_freeze" in reuse and "BLIND" in reuse
    assert "137.6mm" in reuse, "the right-hand frame flip must travel"
    assert "exits 0" in reuse, "Blender's silent-failure mode must travel"

    banned = node["must_not_carry_forward"]
    joined = " ".join(banned).lower()
    for term in ("four-digit", "vertex", "weight", "joint placement",
                 "pass"):
        assert term in joined, term


# =====================================================================
# it may not launch yet, and that is COMPUTED
# =====================================================================

def test_the_successor_cannot_be_launched_before_its_prerequisites():
    """Launch authoring only when its real prerequisites are met.

    Asserted through the FRONTIER rather than by reading the node's own
    `state`, because a DAG node's state does not withhold it -- the
    frontier measures readiness, and a node declared BLOCKED has been
    read as READY before.
    """
    from tools.af import frontier

    result = frontier.evaluate("AF-R14")
    assert SUCCESSOR not in result["startable_now"]
    assert SUCCESSOR not in result["ready"]
    assert SUCCESSOR in result["blocked"]


def test_the_prerequisite_chain_terminates_at_a_human_boundary():
    """And no lane outcome can satisfy it.

    The chain is h1-rig-and-deformation -> h1-construction-loop ->
    h1-rest-form-inspection -> HUMAN_BOUNDARY:h1-bounded-cost. The last
    edge is `resource: human`, which the frontier can never satisfy
    from any lane result -- so there is no path to authoring before
    Gary rules on cost and an actual rest form is accepted.
    """
    seen, frontier_ids = [], [SUCCESSOR]
    while frontier_ids:
        tid = frontier_ids.pop()
        if tid in seen:
            continue
        seen.append(tid)
        frontier_ids.extend(NODES[tid].get("depends_on", []))

    assert "h1-construction-loop" in seen
    assert "h1-rest-form-inspection" in seen
    assert "HUMAN_BOUNDARY:h1-bounded-cost" in seen

    # THE RULE, NOT THE MOMENT. This used to assert the boundary is
    # NOT_ASKED, which went red the instant Gary answered it -- reporting
    # his own decision as a regression. What must hold before, during and
    # after is that the edge is a HUMAN one no lane outcome can satisfy.
    boundary = NODES["HUMAN_BOUNDARY:h1-bounded-cost"]
    assert boundary["resource"] == "human"

    # And authoring stays unreachable while the rest form has not been
    # accepted -- which is the state today: the gate delivered a REJECT.
    from tools.af import frontier

    result = frontier.evaluate("AF-R14")
    gate = NODES["h1-rest-form-inspection"]
    if str(gate.get("verdict", "")).upper().startswith("REJECT"):
        assert SUCCESSOR not in result["startable_now"]
        assert "h1-construction-loop" not in result["startable_now"]


def test_the_successor_is_a_valid_task_the_broker_would_accept():
    """It uses the existing worker framework, not a new mechanism."""
    from tools.af import broker

    assert MANIFEST["role"] == "candidate-worker"
    assert MANIFEST["canonical_write"] is False
    assert MANIFEST["status"] == "created"
    assert MANIFEST["worktree_path"] == f"worktrees/{SUCCESSOR}"
    assert MANIFEST["output_namespace"] == f"builds/_agents/{SUCCESSOR}/"
    problems = broker.validate_task(SUCCESSOR, REPO_ROOT)
    assert problems == [], problems


def test_it_authorises_no_promotion_or_headset_request():
    node = NODES[SUCCESSOR]
    text = (node["not_authorised_here"] + " " + MANIFEST["notes"]).lower()
    for banned in ("promotion", "upload", "visual approval",
                   "headset request", "threshold change"):
        assert banned in text, banned
