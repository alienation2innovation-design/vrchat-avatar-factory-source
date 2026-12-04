# tests/unit/preserve/test_coverage.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen
from tests.unit.preserve.test_drafts import _exterior, _need


def _draft_under_shell():
    """A draft disk BELOW the featured sheet; the sheet itself is the 'garment'."""
    from factory.preserve import drafts
    V, F, part, ext = _exterior()
    Vs, Fs = gen.covered_patch(V, F, -0.02)
    d = drafts.construct_missing_surface_draft(
        V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), np.arange(len(V)), ext, V, F, _need(),
        draft_V=Vs, draft_F=Fs + len(V), absence_region_ids=(), transition_mask_sha256="m" * 64,
        kind="authored_interior", tolerance_m=0.002)
    return V, F, d


BONES = {"root": {"head": [0.5, 0.5, -1.0], "axis": [0, 0, 1], "parent": None}}
VIEWS = [{"id": "first_person", "kind": "first_person", "direction": None, "origin": [0.5, 0.5, 3.0], "min_distance_m": 0.0},
         {"id": "close_front", "kind": "external", "direction": [0, 0, -1], "min_distance_m": 0.3},
         {"id": "close_below", "kind": "external", "direction": [0, 0, 1], "min_distance_m": 0.3}]
# close_below looks UP (+z): at rest the draft's normal (+z) faces away from it, so the
# draft is covered by the sheet from above and unseen from below.
#
# THE EXPOSING DEFORMATION. A rigid 180-degree flip of the WHOLE figure does not
# expose the draft: the sheet flips with it and stays between the draft and every
# viewer (measured: every draft face COVERED under the plan's original fixture).
# What exposes a covered patch is the garment moving AWAY from it: the sheet follows
# a second bone `lift` and swings 90 degrees about x while the draft stays on `root`,
# so the first-person and close_front views reach the draft with nothing in between.
LIFT_BONES = {**BONES, "lift": {"head": [0.5, 0.0, 0.0], "axis": [1, 0, 0], "parent": "root"}}
LIFT = {"id": "lift", "bone_rotations": {"lift": [1, 0, 0, 90.0]}, "applies_to": ["*"]}


def _lift_weights(n_parent: int, n_total: int) -> np.ndarray:
    """Sheet (parent) vertices on `lift`, draft vertices on `root`; columns follow
    bone_order ["root", "lift"]."""
    W = np.zeros((n_total, 2))
    W[:n_parent, 1] = 1.0
    W[n_parent:, 0] = 1.0
    return W


def test_provisional_covered_under_the_sheet_and_exposed_when_the_sheet_is_toggled_off():
    from factory.preserve import coverage, refusals
    V, F, d = _draft_under_shell()
    cov = coverage.evaluate_provisional_coverage(
        d, foundation_sha256="f" * 64, bones=BONES, joint_ranges={"root": [[0, 0, 1, 15.0]]},
        garment_V=V, garment_F=F, clearance_m=0.05, physbone_max={}, toggles=[], views=VIEWS)
    assert (cov.per_face[len(F):] == coverage.COVERED).all()
    assert "rest" in cov.poses_evaluated and any(p.startswith("root") for p in cov.poses_evaluated)
    with pytest.raises(refusals.Refused) as info:
        coverage.evaluate_provisional_coverage(
            d, foundation_sha256="f" * 64, bones=BONES, joint_ranges={}, garment_V=V, garment_F=F,
            clearance_m=0.05, physbone_max={}, toggles=[{"id": "sheet_off", "garment": "sheet", "states": ["worn", "off"]}],
            views=VIEWS)
    assert info.value.code == "PROVISIONALLY_EXPOSED"


def _final_kwargs(V, F, d, **over):
    n = len(d.V)
    kw = dict(component_id="torso-back-pelvis", candidate_V=d.V, candidate_F=d.F, face_state=d.face_state,
              weights=np.ones((n, 1)), bone_order=["root"], bones=BONES, camera_digest="c" * 64,
              final={k: "1" * 64 for k in ("skeleton_sha256", "weights_sha256", "garments_sha256",
                                            "physbones_sha256", "toggles_sha256", "assembly_sha256")})
    kw.update(over)
    return kw


REST = {"id": "rest", "bone_rotations": {}, "applies_to": ["*"], "source": "rest"}


def _states(tmp_path, poses, physbones=()):
    """A REVIEWED synthetic declaration: written under its own repo root, answered
    APPROVE_STATES at a Tty console through the real ceremony (Task 1), then
    declared. No shortcut exists, so the test takes the road production takes."""
    import json
    import tempfile
    from pathlib import Path
    from factory.preserve import states, statesreview
    from tests.unit.components.lordz_synthetic import ORDINARY, TrackedGit, Tty
    root = Path(tempfile.mkdtemp(prefix="states-", dir=tmp_path))
    doc = {"schema": states.PRODUCT_SCHEMA, "avatar_id": "synthetic", "poses": poses, "deformations": [],
           "physbones": list(physbones), "garment_toggles": [], "views": VIEWS, "review": {"status": "PROPOSED"}}
    path = root / "contracts/components/synthetic/product-states.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc), encoding="utf-8", newline="\n")
    statesreview.record_states_review("contracts/components/synthetic/product-states.json", interactive=True,
                                      result=root / "result.json", repo_root=root, stdin=Tty("APPROVE_STATES c\n"),
                                      stdout=Tty(), env={}, ancestry=ORDINARY, git=TrackedGit(root), challenge="c")
    return states.declare_product_states("synthetic", path, repo_root=root)


def test_final_coverage_promotes_covered_and_exposes_a_rotated_patch(tmp_path):
    from factory.preserve import coverage
    V, F, d = _draft_under_shell()
    env = coverage.evaluate_final_product_visibility(product_states=_states(tmp_path, [REST]), **_final_kwargs(V, F, d))
    assert (env.per_face[:len(F)] == "PROTECTED").all()
    assert (env.per_face[len(F):] == "COVERED_IN_ALL_PRODUCT_STATES").all()
    assert env.states_review_event_id                       # the declaration that decided this was reviewed
    # a deformation that swings the sheet away from the draft exposes it (LIFT above);
    # a rigid flip of the whole figure keeps the sheet in the way and does not
    W = _lift_weights(len(V), len(d.V))
    env2 = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, LIFT]),
        **_final_kwargs(V, F, d, weights=W, bone_order=["root", "lift"], bones=LIFT_BONES))
    assert (env2.per_face[len(F):] == "VISIBLE_IN_SOME_PRODUCT_STATE").all()
    flipped = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, {"id": "flip", "bone_rotations": {"root": [1, 0, 0, 180.0]}, "applies_to": ["*"]}]),
        **_final_kwargs(V, F, d))
    assert (flipped.per_face[len(F):] == "COVERED_IN_ALL_PRODUCT_STATES").all() and "flip" in flipped.states_evaluated
    # a pose declared for another component is neither evaluated nor unresolved here
    env3 = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, {**LIFT, "applies_to": ["hands-digits"]}]),
        **_final_kwargs(V, F, d, weights=W, bone_order=["root", "lift"], bones=LIFT_BONES))
    assert (env3.per_face[len(F):] == "COVERED_IN_ALL_PRODUCT_STATES").all() and "lift" not in env3.states_evaluated


def test_a_state_the_rig_cannot_pose_is_unresolved_and_missing_final_digest_refuses(tmp_path):
    """Every declared state is evaluable (Task 1) — but THIS candidate's rig may
    still lack the bone or the contract axis the state moves. That is UNRESOLVED,
    never COVERED."""
    from factory.preserve import coverage, refusals, states
    V, F, d = _draft_under_shell()
    env = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, {"id": "wave", "bone_rotations": {"RightUpperArm": [0, 0, 1, 45.0]}, "applies_to": ["*"]}]),
        **_final_kwargs(V, F, d))
    assert (env.per_face[len(F):] == "UNRESOLVED").all() and env.states_unresolved == ("wave",)
    assert "RightUpperArm" in env.evidence["wave"]["unresolved"]
    # a contract-axis channel with no resolver on this component
    chan = {"id": "pose:tpose", "bone_rotations": {}, "channels": [{"role": "upper", "axis_ref": "ABDUCTION", "degrees": -90.0}], "applies_to": ["*"]}
    env2 = coverage.evaluate_final_product_visibility(product_states=_states(tmp_path, [REST, chan]), **_final_kwargs(V, F, d))
    assert env2.states_unresolved == ("pose:tpose",)
    # the same channel WITH a resolver that maps it onto this rig is evaluated
    env3 = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, chan]), axis_resolver=lambda role, ref: ("root", [0.0, 0.0, 1.0]),
        **_final_kwargs(V, F, d))
    assert "pose:tpose" in env3.states_evaluated and env3.states_unresolved == ()
    # a physbone whose chain this rig lacks, and one with a stretch nobody can simulate
    env4 = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST], physbones=[{"id": "tail", "chain": ["Tail1"], "max_swing_deg": 45.0, "max_stretch": 0.0, "applies_to": ["*"]}]),
        **_final_kwargs(V, F, d))
    assert env4.states_unresolved == ("physbone:tail",)
    env5 = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST], physbones=[{"id": "root_pb", "chain": ["root"], "max_swing_deg": 15.0, "max_stretch": 0.2, "applies_to": ["*"]}]),
        **_final_kwargs(V, F, d))
    assert env5.states_unresolved == ("physbone:root_pb",)
    # an unreviewed declaration decides nothing
    doc = _states(tmp_path, [REST]).document
    unreviewed = states.ProductStates("synthetic", doc, states.declaration_digest(doc), None)
    with pytest.raises(refusals.Refused) as info0:
        coverage.evaluate_final_product_visibility(product_states=unreviewed, **_final_kwargs(V, F, d))
    assert info0.value.code == "PRODUCT_STATE_UNEVALUABLE"
    final = {k: "1" * 64 for k in ("skeleton_sha256", "weights_sha256", "garments_sha256",
                                   "physbones_sha256", "toggles_sha256")}
    with pytest.raises(refusals.Refused) as info:
        coverage.evaluate_final_product_visibility(product_states=_states(tmp_path, [REST]), **_final_kwargs(V, F, d, final=final))
    assert info.value.code == "CANDIDATE_NOT_FINAL" and "assembly_sha256" in info.value.why
