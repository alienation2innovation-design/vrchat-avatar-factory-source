"""Every route says whether its answer is bound, and an unbound one refuses.

THE SHAPE OF THIS CHANGE, AND WHY IT IS NOT "JUST A LABEL".

Making the mission binding MANDATORY everywhere at once would have been
the wrong move and the tempting one. Every route here answers without a
binding today; 239 task manifests and some 1,600 tests depend on that. A
change that required it would turn a real improvement into a mass edit
nobody can review, and the first thing anyone would reach for to make the
tests pass is a DEFAULT binding -- which is strictly worse than none,
because it is indistinguishable from a real one.

So the binding is additive and the ABSENCE IS LABELLED. What makes it
more than decoration is that `require_bound` REFUSES: any caller about to
treat a route's answer as authority asks through it, and an unresolved
answer raises rather than returning None. None is the value every caller
treats as "nothing was wrong", which is how an unbound answer becomes an
authoritative one three function calls later.

THE LEASE IS THE ONE WITH A MEASURED DEFECT BEHIND IT. `declared_capacity`
returned 1 for a MISSING mission graph, and `acquire()` guarded on
`capacity != 1` -- so an absence passed the guard exactly as a real
capacity-1 declaration would. The lease was enforcing a number nobody
wrote down, and it looked identical to enforcing one somebody had.

Nothing here reads or writes a real path under `builds/`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools" / "af"))
sys.path.insert(0, str(REPO))

from factory.fidelity import context as C  # noqa: E402
from factory.fidelity import dagprojection as P  # noqa: E402
from factory.fidelity import e0 as E  # noqa: E402
from factory.fidelity.identity import FidelityRefused  # noqa: E402
from factory.supervisor import board as B  # noqa: E402
from factory.supervisor import lease as L  # noqa: E402
from factory.supervisor import refill as R  # noqa: E402

UTC = "2026-09-10T00:00:00Z"


def _dag():
    return {"schema_version": "af-dag-0.1.0", "milestone": "AF-SYNTHETIC",
            "resource_classes": {"blender": {"capacity": 1, "why": "one"},
                                 "host": {"capacity": 4}},
            "nodes": [{"task_id": "alpha", "resource": "host", "writes": True,
                       "depends_on": [], "state": "READY"}]}


def _mission(**over):
    kwargs = dict(avatar="synthetic-avatar", milestone="AF-SYNTHETIC",
                  lineage="syn1", projection=P.project(_dag()),
                  ruling_digests=[], authority_events=[], utc=UTC)
    kwargs.update(over)
    return C.mission_authority_context(**kwargs)


# --- the binding itself -----------------------------------------------

def test_an_unbound_answer_is_labelled_rather_than_silent():
    row = E.binding(None)
    assert row["authority"] == E.UNRESOLVED
    assert row["mission_authority_digest"] is None
    assert "not authority" in row["authority_why"]


def test_a_bound_answer_carries_the_verified_digest():
    """BOUNDARY."""
    mission = _mission()
    row = E.binding(mission)
    assert row["authority"] == E.BOUND
    assert row["mission_authority_digest"] == mission["digest"]
    assert E.require_bound(row, "advance") == mission["digest"]


def test_require_bound_refuses_rather_than_returning_none():
    """None is the value every caller treats as 'nothing was wrong'."""
    with pytest.raises(FidelityRefused, match="UNRESOLVED"):
        E.require_bound(E.binding(None), "advance the frontier")


def test_a_label_without_the_thing_it_labels_refuses():
    """THE FIXTURE THAT WOULD HAVE FOOLED IT: a record that says BOUND
    and carries no digest. Checking only the label is how a binding
    becomes decoration."""
    with pytest.raises(FidelityRefused, match="carries no digest"):
        E.require_bound({"authority": E.BOUND,
                         "mission_authority_digest": None}, "advance")


def test_binding_to_a_string_refuses():
    with pytest.raises(FidelityRefused, match="Binding to a string"):
        E.binding("af-r15")


def test_binding_to_an_edited_mission_refuses():
    mission = _mission()
    mission["milestone"] = "AF-SOMETHING-ELSE"
    with pytest.raises(FidelityRefused, match="does not match its content"):
        E.binding(mission)


def test_two_routes_bound_to_different_missions_cannot_be_compared():
    left = E.binding(_mission())
    right = E.binding(_mission(lineage="syn2"))
    with pytest.raises(FidelityRefused, match="different missions"):
        E.same_mission(left, right, "join these")


def test_two_routes_bound_to_the_same_mission_agree():
    """BOUNDARY."""
    mission = _mission()
    assert E.same_mission(E.binding(mission), E.binding(mission),
                          "join these") == mission["digest"]


# --- the frontier ------------------------------------------------------

def test_frontier_binds_authority():
    import frontier
    evaluation = frontier.evaluate("AF-R14")
    assert evaluation["authority"] == E.UNRESOLVED
    assert evaluation["projection_digest"], (
        "the frontier must carry the graph's PROJECTION digest even when "
        "unbound -- that number is a fact about the graph, not about a "
        "mission")
    with pytest.raises(FidelityRefused):
        E.require_bound(evaluation, "advance the frontier")


def test_the_frontier_projection_digest_is_not_the_file_hash():
    """The distinction the whole of T1.1 rests on, asserted where it is
    actually consumed."""
    import frontier
    path = REPO / "agents" / "dag" / "af-r14.json"
    if not path.is_file():
        pytest.skip("af-r14.json is not present in this checkout")
    evaluation = frontier.evaluate("AF-R14")
    raw = P.raw_dag_sha256(json.loads(path.read_text(encoding="utf-8")))
    assert evaluation["projection_digest"] != raw


# --- the board ---------------------------------------------------------

def test_board_binds_authority():
    mission = _mission()
    evaluation = dict(E.binding(mission), milestone="AF-SYNTHETIC",
                      projection_digest="c" * 64,
                      withheld=[], startable_now=[], ready=[], running=[],
                      done=[], closed=[], blocked={},
                      open_human_boundaries=[], orchestrator_defect=False,
                      human_decisions_outstanding=[])
    carried = B.binding_of(evaluation)
    assert carried["authority"] == E.BOUND
    assert E.require_bound(carried, "act") == mission["digest"]
    # AND NOT ON THE BOARD ITSELF. `BOARD_KEYS` is exact and
    # `verdict.decide()` reads the board, so a key added there is a new
    # input to a verdict -- "this assessment is bound to a mission" must
    # not be able to change what the verdict says.
    built = B.from_frontier(evaluation)
    assert set(built) == set(B.BOARD_KEYS) | {"defect_detail"}
    assert "authority" not in built


def test_a_board_built_from_an_unresolved_evaluation_is_unresolved():
    """CARRIED, NEVER RE-DERIVED. A board that invented a binding the
    frontier did not have would be the exact defect, one layer up."""
    evaluation = dict(milestone="AF-SYNTHETIC", withheld=[],
                      startable_now=[], ready=[], running=[], done=[],
                      closed=[], blocked={}, open_human_boundaries=[],
                      orchestrator_defect=False,
                      human_decisions_outstanding=[])
    carried = B.binding_of(evaluation)
    assert carried["authority"] == E.UNRESOLVED
    with pytest.raises(FidelityRefused):
        E.require_bound(carried, "act")


# --- refill ------------------------------------------------------------

def test_refill_binds_authority():
    """The hard-coded `DAG_PATH` is gone.

    It named `af-r14.json` unconditionally while `frontier.load_dag` has
    been milestone-parameterised all along, so a non-r14 milestone read
    the WRONG graph and nothing said so.
    """
    assert not hasattr(R, "DAG_PATH"), (
        "the hard-coded milestone constant is back; it made a non-r14 "
        "milestone silently read af-r14.json")
    assert R.dag_path("af-r14").as_posix() == "agents/dag/af-r14.json"
    assert R.dag_path("AF-R15").as_posix() == "agents/dag/af-r15.json"


def test_refill_reads_the_milestone_it_was_given(tmp_path):
    """BOUNDARY, and a control: the function really does read the file,
    rather than always answering the same way."""
    (tmp_path / "agents" / "dag").mkdir(parents=True)
    (tmp_path / "agents" / "dag" / "af-synthetic.json").write_text(
        json.dumps({"nodes": [{"task_id": "only-in-synthetic"}]}),
        encoding="utf-8")
    nodes = R._dag_nodes(tmp_path, "af-synthetic")
    assert "only-in-synthetic" in nodes
    assert R._dag_nodes(tmp_path, "af-r14") == {}


# --- the lease ---------------------------------------------------------

def _repo_with_dag(tmp_path, resource_classes):
    root = tmp_path / "repo"
    (root / "agents" / "dag").mkdir(parents=True)
    (root / "agents" / "dag" / "af-r14.json").write_text(
        json.dumps({"schema_version": "af-dag-0.1.0",
                    "resource_classes": resource_classes}), encoding="utf-8")
    return root


def test_the_capacity_source_is_reported_beside_the_number(tmp_path):
    """`declared_capacity` alone cannot tell a declared 1 from a missing
    declaration -- it answers 1 for both -- and that conflation is the
    defect."""
    declared = _repo_with_dag(tmp_path / "a", {"blender": {"capacity": 1}})
    assert L.capacity_projection(declared, "blender") == (1, L.FROM_PROJECTION)

    silent = _repo_with_dag(tmp_path / "b", {"host": {"capacity": 4}})
    assert L.capacity_projection(silent, "blender") == (None, L.NOT_DECLARED)

    assert L.capacity_projection(tmp_path / "nowhere",
                                 "blender") == (None, L.NO_DAG)

    # ...and the reporting accessor still answers 1 for all three, which
    # is exactly why it cannot be the one that guards a lease.
    assert L.declared_capacity(silent, "blender") == 1
    assert L.declared_capacity(tmp_path / "nowhere", "blender") == 1


def test_lease_refuses_without_projection(tmp_path):
    """A graph that EXISTS and declares nothing about this resource had
    its chance. Reading 1 out of it is inventing a number."""
    silent = _repo_with_dag(tmp_path, {"host": {"capacity": 4}})
    with pytest.raises(L.LeaseError, match="UNDECLARED capacity is not"):
        L.require_declared_capacity(silent, "blender")
    with pytest.raises(L.LeaseError):
        L.WriterLease(silent).acquire()


def test_a_lease_under_a_resolved_mission_requires_a_graph(tmp_path):
    with pytest.raises(L.LeaseError, match="no mission graph"):
        L.require_declared_capacity(tmp_path / "nowhere", "blender",
                                    require_graph=True)
    with pytest.raises(L.LeaseError, match="no mission graph"):
        L.WriterLease(tmp_path / "nowhere",
                      mission_authority_digest="a" * 64).acquire()


def test_a_lease_outside_a_mission_still_works_with_no_graph(tmp_path):
    """BOUNDARY, and it is a deliberate contract, not an oversight.

    `tests/unit/supervisor/test_inherited_transaction.py` pins that a
    non-git directory still gets a lease: a census fixture and a scratch
    tree are legitimate places to hold one. Refusing here would have
    broken eight passing tests to enforce a rule nobody asked for at
    this seam.
    """
    root = tmp_path / "bare"
    root.mkdir()
    held = L.WriterLease(root).acquire()
    try:
        assert held.held
        assert held.capacity_source == L.NO_DAG, (
            "the lease must RECORD that it enforced a fallback, or a reader "
            "of a held lease cannot tell what was actually enforced")
    finally:
        held.release()


def test_a_declared_capacity_of_one_is_recorded_as_declared(tmp_path):
    """BOUNDARY for the check above: the two cases must be
    distinguishable on the held lease, not only inside the function."""
    declared = _repo_with_dag(tmp_path, {"blender": {"capacity": 1}})
    held = L.WriterLease(declared).acquire()
    try:
        assert held.capacity_source == L.FROM_PROJECTION
    finally:
        held.release()


def test_a_capacity_other_than_one_is_still_refused(tmp_path):
    """The pre-existing rule, unchanged."""
    declared = _repo_with_dag(tmp_path, {"blender": {"capacity": 3}})
    with pytest.raises(L.LeaseError, match="capacity 3"):
        L.WriterLease(declared).acquire()


def test_a_non_integer_capacity_is_not_quietly_coerced(tmp_path):
    """`int(capacity) if isinstance(capacity, int) else 1` silently made
    a JSON float or string mean 1."""
    for value in (1.0, "1", True, None):
        root = _repo_with_dag(tmp_path / str(value),
                              {"blender": {"capacity": value}})
        assert L.capacity_projection(root, "blender")[1] == L.NOT_DECLARED, \
            value


def test_an_unprojectable_graph_gives_no_digest_but_still_reports(monkeypatch):
    """A zero-node graph is a legitimate thing to ask capacity about.

    `tests/unit/supervisor/test_capacity_reaches_the_verdict.py` does
    exactly that, deliberately, to isolate the arithmetic. Refusing it
    would have broken three passing tests to enforce a rule at a seam
    nobody asked for it at -- and the evaluation is already UNRESOLVED,
    so nothing can be advanced on it either way.
    """
    import frontier
    monkeypatch.setattr(frontier, "load_dag", lambda m: {
        "resource_classes": {"host": {"capacity": 4},
                             "blender": {"capacity": 1}},
        "nodes": []})
    evaluation = frontier.evaluate("AF-EMPTY")
    assert evaluation["projection_digest"] is None
    assert "cannot be projected" in evaluation["projection_why"]
    with pytest.raises(FidelityRefused):
        E.require_bound(evaluation, "advance the frontier")


def test_a_BOUND_evaluation_of_an_unprojectable_graph_refuses(monkeypatch):
    """THE OTHER HALF, and the one that matters.

    With a mission resolved, the evaluation IS authority -- and authority
    carrying no projection digest is exactly the "label without the thing
    it labels" defect. It raises rather than reporting a bound answer
    about a graph nobody could project.
    """
    import frontier
    monkeypatch.setattr(frontier, "load_dag", lambda m: {
        "resource_classes": {"host": {"capacity": 4},
                             "blender": {"capacity": 1}},
        "nodes": []})
    with pytest.raises(FidelityRefused, match="declares no nodes"):
        frontier.evaluate("AF-EMPTY", mission=_mission())
