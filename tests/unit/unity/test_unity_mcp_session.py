"""Admission: whether ONE Unity MCP operation may start at all.

THE FLOOR IS NOT LOWERED FOR THIS. `memory_admits` enforces 6.0 GiB and
its own message names 5.0 GiB as where an OOM once took three launchers
with it. That figure is a DANGER MARKER, not a launch threshold, and
these tests pin that the module requires the floor AND `host_free >= 1`.

NOTHING HERE STARTS ANYTHING. `admit()` decides and the caller acts, so
every test runs with injected measurements and injected editor state --
which is also the only way to test the refusals, since a machine with a
user's Unity open is not a fixture anyone can arrange on demand.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.unity.mcp.clone import CloneIdentity
from factory.unity.mcp.policy import PINNED_COMMIT, UnityMcpRefused
from factory.unity.mcp.session import (MEMORY_FLOOR_GIB, REQUIRED_HOST_FREE,
                                       UNITY_RESOURCE, admit,
                                       measure_capacity, unity_lease)

REPO_ROOT = Path(__file__).resolve().parents[3]


class _Editor:
    def __init__(self, ownership):
        self.ownership = ownership


def _identity(**over) -> CloneIdentity:
    values = {
        "operation_id": "op-unity-pilot-001",
        "candidate_id": "lord-z-dcc-pilot",
        "candidate_sha256": "c" * 64,
        "unity_version": "2022.3.22f1",
        "sdk_version": "3.10.4",
        "unity_mcp_commit": PINNED_COMMIT,
        "manifest_sha256": "d" * 64,
        "lockfile_sha256": "e" * 64,
    }
    values.update(over)
    return CloneIdentity(**values)


def _capacity(admits: int):
    return {"memory_admits": admits, "why": f"injected: {admits}",
            "floor_gib": MEMORY_FLOOR_GIB,
            "required_host_free": REQUIRED_HOST_FREE,
            "measured_utc": "2026-09-19T09:00:00Z"}


def _admit(tmp_path, *, admits=1, ownership="none", identity=None,
           clone=None, authoritative=None):
    clone = clone or (tmp_path / "clone")
    authoritative = authoritative or (tmp_path / "Authoritative")
    clone.mkdir(parents=True, exist_ok=True)
    authoritative.mkdir(parents=True, exist_ok=True)
    return admit(REPO_ROOT, clone_root=clone,
                 identity=identity or _identity(),
                 evidence_dir=tmp_path / "evidence",
                 authoritative_root=authoritative,
                 capacity=_capacity(admits),
                 editor_state=_Editor(ownership))


# ------------------------------------------------------- the floor

def test_zero_host_free_refuses(tmp_path):
    with pytest.raises(UnityMcpRefused, match="host_free is 0"):
        _admit(tmp_path, admits=0)


def test_the_refusal_says_the_floor_is_not_lowered(tmp_path):
    with pytest.raises(UnityMcpRefused) as caught:
        _admit(tmp_path, admits=0)
    message = " ".join(caught.value.refusals)
    assert "6.0 GiB floor is not lowered" in message
    assert "danger marker, not a launch threshold" in message


def test_one_host_free_admits(tmp_path):
    """The control. A gate that refuses everything proves nothing."""
    decision = _admit(tmp_path, admits=1)
    assert decision["admitted"] is True
    assert decision["capacity"]["memory_admits"] == 1


def test_the_required_floor_constants_are_what_they_claim():
    assert MEMORY_FLOOR_GIB == 6.0
    assert REQUIRED_HOST_FREE == 1


def test_live_capacity_is_measured_not_cached():
    """It reads the frontier every time, and reports the same floor."""
    first = measure_capacity(REPO_ROOT)
    assert first["floor_gib"] == 6.0
    assert first["required_host_free"] == 1
    assert isinstance(first["memory_admits"], int)
    assert first["why"]
    assert measure_capacity(REPO_ROOT)["measured_utc"]


# ----------------------------------------------- who owns the editor

@pytest.mark.parametrize("ownership", ["user-owned", "stale"])
def test_a_user_or_stale_editor_refuses_and_is_never_closed(tmp_path,
                                                            ownership):
    with pytest.raises(UnityMcpRefused) as caught:
        _admit(tmp_path, ownership=ownership)
    message = " ".join(caught.value.refusals)
    assert "will not close it" in message
    assert "Gary decides" in message


def test_a_second_factory_editor_refuses(tmp_path):
    """Unity capacity is 1. Two on one project is a corruption risk."""
    with pytest.raises(UnityMcpRefused, match="capacity is 1"):
        _admit(tmp_path, ownership="factory-owned")


def test_no_editor_admits(tmp_path):
    assert _admit(tmp_path, ownership="none")["editor_state"] == "none"


# -------------------------------------- never the canonical project

def test_attaching_to_the_authoritative_project_refuses(tmp_path):
    shared = tmp_path / "Authoritative"
    shared.mkdir(parents=True, exist_ok=True)
    with pytest.raises(UnityMcpRefused, match="AUTHORITATIVE"):
        _admit(tmp_path, clone=shared, authoritative=shared)


# -------------------------------------------------- bound identity

@pytest.mark.parametrize("missing", ["operation_id", "candidate_id",
                                     "candidate_sha256", "unity_version",
                                     "sdk_version"])
def test_an_unbound_operation_refuses(tmp_path, missing):
    with pytest.raises(UnityMcpRefused, match=missing):
        _admit(tmp_path, identity=_identity(**{missing: ""}))


def test_a_server_that_is_not_the_pinned_build_refuses(tmp_path):
    with pytest.raises(UnityMcpRefused, match="the pin is"):
        _admit(tmp_path, identity=_identity(unity_mcp_commit="0" * 40))


def test_every_refusal_is_reported_at_once(tmp_path):
    shared = tmp_path / "Authoritative"
    shared.mkdir(parents=True, exist_ok=True)
    with pytest.raises(UnityMcpRefused) as caught:
        _admit(tmp_path, admits=0, ownership="user-owned",
               clone=shared, authoritative=shared,
               identity=_identity(candidate_id=""))
    assert len(caught.value.refusals) >= 4


# ------------------------------------------------- the session token

def test_the_session_is_bound_to_everything_that_decides_it(tmp_path):
    decision = _admit(tmp_path)
    record = decision["session"]
    assert len(record["token"]) == 64
    assert record["identity"]["unity_version"] == "2022.3.22f1"
    assert record["identity"]["sdk_version"] == "3.10.4"
    assert record["identity"]["unity_mcp_commit"] == PINNED_COMMIT
    assert record["identity_digest"] == decision["_session"].identity.digest()


def test_admission_starts_nothing(tmp_path):
    decision = _admit(tmp_path)
    did_not = decision["what_this_did_not_do"]
    assert "start Unity" in did_not
    assert "take the Unity lease" in did_not


def test_admission_is_read_only(tmp_path):
    assert _admit(tmp_path)["admission_mode"] == "READ_ONLY"


# ---------------------------------------------------- the real lease

def test_the_unity_lease_is_the_existing_capacity_one_lease():
    """Not a new lock. The DAG has declared unity: capacity 1 since
    Gary lifted it from 0 on 2026-09-04."""
    from factory.supervisor import lease as L

    assert UNITY_RESOURCE == "unity"
    assert L.declared_capacity(REPO_ROOT, UNITY_RESOURCE) == 1
    capacity, source = L.capacity_projection(REPO_ROOT, UNITY_RESOURCE)
    assert (capacity, source) == (1, L.FROM_PROJECTION), (
        "an UNDECLARED capacity is not capacity 1; this must come from "
        "the projection, not from a default")


def test_the_lease_handle_is_a_writer_lease_on_unity():
    from factory.supervisor.lease import WriterLease

    handle = unity_lease(REPO_ROOT, holder="test")
    assert isinstance(handle, WriterLease)
    assert handle.resource == "unity"
    assert handle.held is False, "constructing a lease must not take it"


# ------------------------------------ a Unity Editor is not a lane

def test_the_unity_cost_is_measured_not_borrowed_from_the_lane_figure():
    """`frontier.WORKER_COST_GIB` is 1.0 and its own comment says it was
    measured on Claude and Cursor workers. A Unity Editor is not one.

    The measured figure is 3.5 GiB, taken in batchmode -nographics on
    this machine, which is a FLOOR on the real cost: an interactive
    editor with a GUI plus the MCP server beside it costs more.
    """
    from tools.af import frontier
    from factory.unity.mcp import session as S

    assert frontier.WORKER_COST_GIB == 1.0
    assert S.UNITY_EDITOR_COST_GIB == 3.5
    assert S.UNITY_EDITOR_COST_GIB > frontier.WORKER_COST_GIB * 3, (
        "if these ever converge, one of them has stopped being measured")


def test_host_free_alone_does_not_admit_an_editor(tmp_path):
    """NECESSARY IS NOT SUFFICIENT, and this is the fixture for it.

    host_free counts 1.0 GiB Python lanes. Here it says 1 -- the
    condition that would once have launched -- and the measured Editor
    cost still refuses, because 7.1 - 3.5 is below the floor.
    """
    capacity = {"memory_admits": 1, "free_gib": 7.1, "why": "lane count 1",
                "floor_gib": MEMORY_FLOOR_GIB,
                "required_host_free": REQUIRED_HOST_FREE,
                "measured_utc": "2026-09-19T11:00:00Z"}
    clone = tmp_path / "clone"; auth = tmp_path / "auth"
    clone.mkdir(); auth.mkdir()
    with pytest.raises(UnityMcpRefused, match="below the 6.0 GiB floor"):
        admit(REPO_ROOT, clone_root=clone, identity=_identity(),
              evidence_dir=tmp_path / "ev", authoritative_root=auth,
              capacity=capacity, editor_state=_Editor("none"))


def test_an_unmeasured_editor_cost_refuses_rather_than_defaults(tmp_path):
    """UNMEASURED refuses. It never becomes a convenient number."""
    from factory.unity.mcp import session as S

    capacity = {"memory_admits": 4, "free_gib": 20.0, "why": "plenty",
                "floor_gib": MEMORY_FLOOR_GIB,
                "required_host_free": REQUIRED_HOST_FREE,
                "measured_utc": "2026-09-19T11:00:00Z"}
    clone = tmp_path / "clone"; auth = tmp_path / "auth"
    clone.mkdir(); auth.mkdir()
    saved = (S.UNITY_EDITOR_COST_GIB, S.COMBINED_PEAK_GIB)
    S.UNITY_EDITOR_COST_GIB = None
    S.COMBINED_PEAK_GIB = None       # no measured combined peak either
    try:
        with pytest.raises(UnityMcpRefused, match="UNMEASURED"):
            admit(REPO_ROOT, clone_root=clone, identity=_identity(),
                  evidence_dir=tmp_path / "ev", authoritative_root=auth,
                  capacity=capacity, editor_state=_Editor("none"))
    finally:
        S.UNITY_EDITOR_COST_GIB, S.COMBINED_PEAK_GIB = saved


def test_enough_headroom_admits(tmp_path):
    """The control. The gate is not simply always-no."""
    capacity = {"memory_admits": 12, "free_gib": 12.0, "why": "roomy",
                "floor_gib": MEMORY_FLOOR_GIB,
                "required_host_free": REQUIRED_HOST_FREE,
                "measured_utc": "2026-09-19T11:00:00Z"}
    clone = tmp_path / "clone"; auth = tmp_path / "auth"
    clone.mkdir(); auth.mkdir()
    decision = admit(REPO_ROOT, clone_root=clone, identity=_identity(),
                     evidence_dir=tmp_path / "ev", authoritative_root=auth,
                     capacity=capacity, editor_state=_Editor("none"))
    assert decision["admitted"] is True
    assert decision["operation_cost_gib"] == 4.837


def test_the_measured_cost_has_evidence_on_disk():
    """A number in a constant with no measurement behind it is a guess."""
    from factory.unity.mcp import session as S

    path = REPO_ROOT / S.UNITY_COST_EVIDENCE
    assert path.is_file(), f"{S.UNITY_COST_EVIDENCE} is missing"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["returncode"] == 0
    assert record["peak_unity_working_set_gib"] > 3.0
    assert record["free_gib_lowest_during"] < MEMORY_FLOOR_GIB, (
        "the whole point: the launch crossed the floor it is meant to hold")
    assert "FLOOR on the real cost" in record["why_batchmode"]


# ------------------------------- the COMPLETE operation cost

def test_the_complete_cost_is_both_processes_plus_a_margin():
    """Gary's formula, 2026-09-19."""
    from factory.unity.mcp import session as S

    assert S.UNITY_EDITOR_COST_GIB == 3.5
    assert S.MCP_SERVER_COST_GIB == 0.127
    assert S.LAUNCH_MARGIN_GIB >= 0.5
    # the sum-of-components path, with the combined peak set aside
    assert S.operation_cost_gib(combined=None) == round(
        S.UNITY_EDITOR_COST_GIB + S.MCP_SERVER_COST_GIB
        + S.LAUNCH_MARGIN_GIB, 3)
    assert S.required_free_gib() == round(
        MEMORY_FLOOR_GIB + S.operation_cost_gib(), 3)


def test_a_measured_combined_peak_outranks_the_sum():
    """The pilot measured the real thing at 4.337 GiB, ABOVE the 3.628
    the two separate probes add to. A measurement of the real thing
    outranks an estimate assembled from two other things."""
    from factory.unity.mcp import session as S

    assert S.COMBINED_PEAK_GIB == 4.337
    assert S.COMBINED_PEAK_GIB > S.UNITY_EDITOR_COST_GIB + S.MCP_SERVER_COST_GIB
    assert S.operation_cost_gib() == round(
        S.COMBINED_PEAK_GIB + S.LAUNCH_MARGIN_GIB, 3)
    assert S.required_free_gib() == 10.837


def test_the_combined_peak_has_pilot_evidence():
    from factory.unity.mcp import session as S

    record = json.loads(
        (REPO_ROOT / S.COMBINED_PEAK_EVIDENCE).read_text(encoding="utf-8"))
    memory = record["memory"]
    assert memory["peak_COMBINED_gib"] == S.COMBINED_PEAK_GIB
    assert memory["peak_unity_gib"] > 0 and memory["peak_server_gib"] > 0
    assert record["authoritative"]["verdict"] == "BYTE_IDENTICAL"
    # the boundary fired: the run was refused at inventory negotiation
    assert record["refusals"], "the pilot's inventory refusal is evidence"
    assert "this policy has never seen" in record["refusals"][0]


@pytest.mark.parametrize("missing", ["unity", "server"])
def test_either_component_missing_makes_the_whole_cost_unmeasured(missing):
    """A cost missing a component is not conservative, it is incomplete."""
    from factory.unity.mcp import session as S

    kwargs = {"unity": 3.5, "server": 0.127, "combined": None}
    kwargs[missing] = None
    assert S.operation_cost_gib(**kwargs) is None
    assert S.required_free_gib(**kwargs) is None


def test_an_incomplete_cost_refuses_admission(tmp_path):
    from factory.unity.mcp import session as S

    capacity = {"memory_admits": 12, "free_gib": 30.0, "why": "roomy",
                "floor_gib": MEMORY_FLOOR_GIB,
                "required_host_free": REQUIRED_HOST_FREE,
                "measured_utc": "2026-09-19T12:00:00Z"}
    clone = tmp_path / "clone"; auth = tmp_path / "auth"
    clone.mkdir(); auth.mkdir()
    saved = (S.MCP_SERVER_COST_GIB, S.COMBINED_PEAK_GIB)
    S.MCP_SERVER_COST_GIB = None
    S.COMBINED_PEAK_GIB = None       # no measured combined peak either
    try:
        with pytest.raises(UnityMcpRefused, match="UNMEASURED"):
            admit(REPO_ROOT, clone_root=clone, identity=_identity(),
                  evidence_dir=tmp_path / "ev", authoritative_root=auth,
                  capacity=capacity, editor_state=_Editor("none"))
    finally:
        S.MCP_SERVER_COST_GIB, S.COMBINED_PEAK_GIB = saved


def test_the_floor_must_survive_the_complete_operation(tmp_path):
    """10.127 GiB is required; 9.0 refuses even though host_free says 3."""
    from factory.unity.mcp import session as S

    capacity = {"memory_admits": 3, "free_gib": 9.0, "why": "lane count 3",
                "floor_gib": MEMORY_FLOOR_GIB,
                "required_host_free": REQUIRED_HOST_FREE,
                "measured_utc": "2026-09-19T12:00:00Z"}
    clone = tmp_path / "clone"; auth = tmp_path / "auth"
    clone.mkdir(); auth.mkdir()
    with pytest.raises(UnityMcpRefused, match="below the 6.0 GiB floor"):
        admit(REPO_ROOT, clone_root=clone, identity=_identity(),
              evidence_dir=tmp_path / "ev", authoritative_root=auth,
              capacity=capacity, editor_state=_Editor("none"))
    assert S.required_free_gib() == 10.837


def test_enough_for_the_complete_operation_admits(tmp_path):
    """The control, at the real required figure."""
    from factory.unity.mcp import session as S

    capacity = {"memory_admits": 12, "free_gib": S.required_free_gib() + 0.1,
                "why": "roomy", "floor_gib": MEMORY_FLOOR_GIB,
                "required_host_free": REQUIRED_HOST_FREE,
                "measured_utc": "2026-09-19T12:00:00Z"}
    clone = tmp_path / "clone"; auth = tmp_path / "auth"
    clone.mkdir(); auth.mkdir()
    decision = admit(REPO_ROOT, clone_root=clone, identity=_identity(),
                     evidence_dir=tmp_path / "ev", authoritative_root=auth,
                     capacity=capacity, editor_state=_Editor("none"))
    assert decision["admitted"] is True
    assert decision["cost_components"]["mcp_server_peak_gib"] == 0.127


def test_the_server_measurement_has_evidence_and_actually_ran():
    """A crash and a clean early exit are not measurements."""
    from factory.unity.mcp import session as S

    record = json.loads(
        (REPO_ROOT / S.MCP_COST_EVIDENCE).read_text(encoding="utf-8"))
    assert record["ran_seconds"] > 40, (
        "a run that ended early measured a server that was not resident")
    assert record["sample_count"] >= 10
    assert record["peak_server_working_set_gib"] == S.MCP_SERVER_COST_GIB
    assert "127.0.0.1" in record["command"], "loopback-only transport"
    assert record["non_loopback_connections_observed"] == []
