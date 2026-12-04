"""Host-side ingest authorization, and the evaluation boundary.

A SEALED RETURN IS A RECORD. It says an operator did the work and that
the bytes are intact; it says NOTHING about whether the mission it was
made for is still the live one, whether the candidate it branched from
is still the parent, or whether the tool that made it is cleared today.
Those are live-state questions, and every test here is a fixture for a
way the receipt could have been read as the answer to one of them.

The joins are deliberately NOT taken from the return. The return names
its exchange by digest and nothing else: the mission, lineage, parent
candidate and operation all come from the VERIFIED EXCHANGE, and the
capability comes from the ATTEMPT the Lead opened. A return that could
state its own mission would be re-parenting itself, which is the exact
failure the attempt seal already refuses one level down.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from factory.dcc.attempts import create_attempt, seal_return
from factory.dcc.exchange import build_exchange, sha256_file
from factory.dcc.ingest import (FORBIDDEN_DOWNSTREAM, IngestAuthorization,
                                IngestRefused, LiveState, UNMEASURED,
                                authorize_ingest, authorize_production_ingest,
                                live_state_from_repository, ownership_is_unique)
from factory.dcc.model import ToolState

REPO_ROOT = Path(__file__).resolve().parents[3]

MISSION = "lord-z-phase-2"
LINEAGE = "lord-z-full-rebuild-v1"
PARENT = "b" * 64
OPERATION = "op-a"


# --------------------------------------------------------------- fixtures

def _operation(**over) -> dict:
    document = {
        "operation_id": OPERATION,
        "avatar_id": "lord-z",
        "mission_id": MISSION,
        "lineage_id": LINEAGE,
        "candidate_id": "lord-z-dcc-pilot",
        "parent_candidate_sha256": PARENT,
        "coordinate_frame": "BLENDER_Z_UP_RIGHT_HANDED",
        "units": "METERS",
        "tool_capability": "TOPOLOGY_TRANSFER",
        "tool_version_required": "unpinned-evaluation",
        "permitted_changes": ["VERTEX_POSITIONS"],
        "frozen_properties": ["VERTEX_ORDER"],
    }
    document.update(over)
    return document


def _sources(tmp_path: Path) -> list[dict]:
    src = tmp_path / "src"
    src.mkdir(exist_ok=True)
    target = src / "target.obj"
    target.write_text("v 0 0 0\nv 1 0 0\n", encoding="utf-8")
    board = src / "target-front-clay.png"
    board.write_bytes(b"\x89PNG target board")
    return [{"role": "target_mesh", "source": target},
            {"role": "target_board", "source": board}]


def _returned_files(tmp_path: Path) -> dict:
    out = tmp_path / "from-wrap"
    out.mkdir(exist_ok=True)
    mesh = out / "out.obj"
    mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
    board = out / "candidate-front-clay.png"
    board.write_bytes(b"PNG candidate board")
    return {"game_resolution_mesh": mesh, "candidate_board": board}


def _return(tmp_path: Path, *, operation=None, owners=("body", "eye"),
            topology_mode="PRESERVED", attempt_id="attempt-001",
            capability="faceform-wrap") -> Path:
    """One sealed, byte-verified return on disk. The receipt, complete."""
    record = build_exchange(
        tmp_path, _operation(**(operation or {})), _sources(tmp_path),
        tmp_path / "packages" / attempt_id / "exchange")
    attempt = create_attempt(tmp_path, record.manifest_path, capability,
                             attempt_id)
    manifest = {
        "schema": "af-dcc-return/1",
        "exchange_sha256": attempt.exchange_sha256,
        "attempt_id": attempt_id,
        "operator": "gary",
        "topology_mode": topology_mode,
        "authoring_note": "Restored the collar the reducer flattened.",
    }
    if owners is not None:
        manifest["surface_owners"] = list(owners)
    return seal_return(attempt, manifest, _returned_files(tmp_path))


def _ready(*, state=ToolState.READY, use_scope="EVALUATION_ONLY",
           technology_id="faceform-wrap", reasons=()):
    """A probe that answers without starting anything."""
    class _Observed:
        pass

    def probe(capability):
        observed = _Observed()
        observed.capability = capability
        observed.technology_id = technology_id
        observed.state = state
        observed.use_scope = use_scope
        observed.reasons = tuple(reasons)
        return observed

    return probe


def _live(**over) -> LiveState:
    values = {
        "mission_id": MISSION,
        "lineage_id": LINEAGE,
        "parent_candidate_sha256": PARENT,
        "active_operation_ids": frozenset({OPERATION}),
        "mission_authority": "RESOLVED",
        "probe": _ready(),
        "derived_from": ("a hand-built LiveState; tests only",),
    }
    values.update(over)
    return LiveState(**values)


# ------------------------------------------------------- the happy join

def test_a_return_that_matches_live_state_authorizes(tmp_path: Path):
    path = _return(tmp_path)
    authorization = authorize_ingest(tmp_path, path, _live())
    assert isinstance(authorization, IngestAuthorization)
    assert authorization.operation_id == OPERATION
    assert authorization.attempt_id == "attempt-001"
    assert authorization.return_sha256 == sha256_file(path)
    assert authorization.source_candidate_sha256 == PARENT
    assert authorization.topology_mode == "PRESERVED"
    assert authorization.surface_owners == ("body", "eye")
    assert {a.role for a in authorization.expected_artifacts} == {
        "game_resolution_mesh", "candidate_board"}


def test_evaluation_scope_forbids_unity_publishing_and_the_headset(
        tmp_path: Path):
    """EVALUATION_ONLY is carried FORWARD, not merely recorded."""
    authorization = authorize_ingest(tmp_path, _return(tmp_path), _live())
    assert authorization.use_scope == "EVALUATION_ONLY"
    assert authorization.forbidden_downstream == FORBIDDEN_DOWNSTREAM
    assert set(FORBIDDEN_DOWNSTREAM) == {"unity", "publish", "human_test"}


def test_commercial_scope_does_not_invent_a_prohibition(tmp_path: Path):
    """The control: the boundary is real, not applied to everything."""
    authorization = authorize_ingest(
        tmp_path, _return(tmp_path),
        _live(probe=_ready(use_scope="CANONICAL_COMMERCIAL")))
    assert authorization.use_scope == "CANONICAL_COMMERCIAL"
    assert authorization.forbidden_downstream == ()


# ------------------------------------------------------------- refusals

def test_old_verified_return_cannot_enter_new_mission(tmp_path: Path):
    path = _return(tmp_path, operation={"mission_id": "old"})
    with pytest.raises(IngestRefused, match="mission"):
        authorize_ingest(tmp_path, path, _live(mission_id="current"))


def test_a_return_from_another_lineage_is_refused(tmp_path: Path):
    path = _return(tmp_path, operation={"lineage_id": "lord-z-hands-v1"})
    with pytest.raises(IngestRefused, match="lineage"):
        authorize_ingest(tmp_path, path, _live())


def test_wrong_parent_candidate_is_refused(tmp_path: Path):
    path = _return(tmp_path, operation={"parent_candidate_sha256": "a" * 64})
    with pytest.raises(IngestRefused, match="parent"):
        authorize_ingest(tmp_path, path,
                         _live(parent_candidate_sha256="b" * 64))


def test_an_operation_no_longer_live_is_refused(tmp_path: Path):
    path = _return(tmp_path)
    with pytest.raises(IngestRefused, match="operation is not live"):
        authorize_ingest(tmp_path, path,
                         _live(active_operation_ids=frozenset({"op-z"})))


def test_duplicate_owned_surface_is_refused(tmp_path: Path):
    path = _return(tmp_path, owners=["body", "body"])
    with pytest.raises(IngestRefused, match="exactly one owner"):
        authorize_ingest(tmp_path, path, _live())


def test_an_undeclared_ownership_is_unmeasured_not_unique(tmp_path: Path):
    """An absent declaration is refused, never read as 'no duplicates'."""
    path = _return(tmp_path, owners=None)
    with pytest.raises(IngestRefused, match=UNMEASURED):
        authorize_ingest(tmp_path, path, _live())


def test_a_tool_that_is_not_ready_is_refused(tmp_path: Path):
    path = _return(tmp_path)
    with pytest.raises(IngestRefused, match="LICENSE_ACTION_REQUIRED"):
        authorize_ingest(
            tmp_path, path,
            _live(probe=_ready(state=ToolState.LICENSE_ACTION_REQUIRED,
                               reasons=("the licence was never read",))))


def test_an_absent_probe_is_unmeasured_not_ready(tmp_path: Path):
    """No producer means UNMEASURED. It never means clear."""
    path = _return(tmp_path)
    with pytest.raises(IngestRefused, match=UNMEASURED):
        authorize_ingest(tmp_path, path, _live(probe=None))


def test_unresolved_mission_authority_refuses(tmp_path: Path):
    path = _return(tmp_path)
    with pytest.raises(IngestRefused, match="UNRESOLVED"):
        authorize_ingest(tmp_path, path,
                         _live(mission_authority="UNRESOLVED"))


def test_every_refusal_is_reported_at_once(tmp_path: Path):
    """All of them, not the first. A caller fixing one at a time never
    learns how many walls there are."""
    path = _return(tmp_path, operation={"mission_id": "old",
                                        "lineage_id": "other"},
                   owners=["body", "body"])
    with pytest.raises(IngestRefused) as caught:
        authorize_ingest(tmp_path, path,
                         _live(mission_authority="UNRESOLVED", probe=None))
    assert len(caught.value.refusals) >= 5


def test_tampered_return_bytes_refuse(tmp_path: Path):
    path = _return(tmp_path)
    document = json.loads(path.read_text(encoding="utf-8"))
    (tmp_path / document["artifacts"][0]["path"]).write_text(
        "tampered\n", encoding="utf-8")
    with pytest.raises(Exception):
        authorize_ingest(tmp_path, path, _live())


def test_a_return_whose_exchange_drifted_refuses(tmp_path: Path):
    """The ancestry is READ from the exchange, so the exchange is
    re-verified byte for byte and not taken from the receipt."""
    path = _return(tmp_path)
    attempt = json.loads(
        (path.parent / "attempt.json").read_text(encoding="utf-8"))
    victim = tmp_path / json.loads(
        (tmp_path / attempt["exchange_path"]).read_text(
            encoding="utf-8"))["artifacts"][0]["path"]
    victim.write_text("v 9 9 9\n", encoding="utf-8")
    with pytest.raises(Exception):
        authorize_ingest(tmp_path, path, _live())


def test_a_return_with_no_attempt_beside_it_is_refused(tmp_path: Path):
    path = _return(tmp_path)
    (path.parent / "attempt.json").unlink()
    with pytest.raises(IngestRefused, match="attempt"):
        authorize_ingest(tmp_path, path, _live())


# ------------------------------------------------- the ownership helper

def test_ownership_is_unique_names_every_duplicate():
    ok, why = ownership_is_unique(["body", "body", "eye", "eye", "cuff"])
    assert ok is False
    assert "body" in why and "eye" in why and "cuff" not in why


def test_ownership_is_unique_admits_many_components():
    """Gary's correction: one avatar is not one connected mesh."""
    ok, why = ownership_is_unique(["body", "eye_l", "eye_r", "garment"])
    assert (ok, why) == (True, "")


# ------------------------------------------------------ the live producer

def test_the_repository_producer_reports_unresolved_authority():
    """Measured, not asserted: it reads the mission plan's own value."""
    from factory.components import mission

    state = live_state_from_repository(REPO_ROOT)
    assert state.mission_authority == mission.SCHEDULER_AUTHORITY
    assert state.mission_authority == "UNRESOLVED"
    assert state.derived_from, "a LiveState must say where it came from"


def test_production_ingest_fails_closed_while_authority_is_unresolved(
        tmp_path: Path):
    """Gary's constraint, as a test rather than a promise.

    The production entry point takes NO LiveState argument, so there is
    no seam through which a caller can hand it a RESOLVED one.

    The authority word differs by where the producer runs, and BOTH
    refuse: against this repository it is UNRESOLVED, because the plan
    loader pins it there; inside a tmp tree with no mission plan it is
    UNMEASURED, because nothing produced one. What is asserted is that
    neither is ever RESOLVED.
    """
    path = _return(tmp_path)
    with pytest.raises(IngestRefused, match="fails closed") as caught:
        authorize_production_ingest(tmp_path, path)
    authority = [r for r in caught.value.refusals if "fails closed" in r]
    assert len(authority) == 1
    assert "RESOLVED;" not in authority[0]
    assert live_state_from_repository(REPO_ROOT).mission_authority         == "UNRESOLVED"


def test_production_ingest_has_no_live_state_parameter():
    import inspect

    parameters = list(
        inspect.signature(authorize_production_ingest).parameters)
    assert "live_state" not in parameters
    assert parameters == ["repo_root", "return_path"]
