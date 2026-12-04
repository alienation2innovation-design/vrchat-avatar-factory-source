# tests/unit/preserve/test_finalize.py
import numpy as np
import pytest

from tests.unit.preserve.test_coverage import (LIFT, LIFT_BONES, REST, _draft_under_shell, _final_kwargs,
                                               _lift_weights, _states)


def _finalise(env, d):
    from factory.preserve import finalize
    V, F, d0 = d
    ext = __import__("tests.unit.preserve.test_drafts", fromlist=["_exterior"])._exterior()[3]
    # a ProvisionalCoverage carries no product_states_sha256 (it decided nothing);
    # the helper still hands finalize a digest so the refusal under test is reached
    return finalize.finalize_authored_surface_classes(ext, d0, env, getattr(env, "product_states_sha256", "p" * 64),
                                                      owner_domain=np.zeros(len(d0.F), dtype=np.int64))


def test_covered_draft_becomes_occluded_reconstruction_and_protected_stays(tmp_path):
    from factory.preserve import coverage
    V, F, d = _draft_under_shell()
    env = coverage.evaluate_final_product_visibility(product_states=_states(tmp_path, [REST]), **_final_kwargs(V, F, d))
    sc = _finalise(env, (V, F, d))
    assert (sc.face_class[:len(F)] == "VISIBLE_SOURCE_PRESERVED").all()
    assert (sc.face_class[len(F):] == "OCCLUDED_RECONSTRUCTION").all()
    assert sc.needs_gary_scoped_approval.size == 0 and sc.product_states_sha256 == env.product_states_sha256
    assert sc.states_review_event_id == env.states_review_event_id


def test_exposed_draft_becomes_visible_missing_and_is_flagged(tmp_path):
    from factory.preserve import coverage
    V, F, d = _draft_under_shell()
    env = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, LIFT]),
        **_final_kwargs(V, F, d, weights=_lift_weights(len(V), len(d.V)), bone_order=["root", "lift"], bones=LIFT_BONES))
    sc = _finalise(env, (V, F, d))
    assert (sc.face_class[len(F):] == "VISIBLE_MISSING_SOURCE_AUTHORED").all()
    assert sc.needs_gary_scoped_approval.size == (sc.face_class == "VISIBLE_MISSING_SOURCE_AUTHORED").sum()


def test_provisional_and_unresolved_are_refused(tmp_path):
    from factory.preserve import coverage, refusals
    from tests.unit.preserve.test_coverage import BONES, VIEWS
    V, F, d = _draft_under_shell()
    prov = coverage.evaluate_provisional_coverage(d, foundation_sha256="f" * 64, bones=BONES, joint_ranges={},
                                                  garment_V=V, garment_F=F, clearance_m=0.05, physbone_max={}, toggles=[], views=VIEWS)
    with pytest.raises(refusals.Refused) as info:
        _finalise(prov, (V, F, d))
    assert info.value.code == "PROVISIONAL_USED_AS_FINAL"
    env = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, {"id": "x", "bone_rotations": {"NoSuchBone": [0, 0, 1, 10.0]}, "applies_to": ["*"]}]),
        **_final_kwargs(V, F, d))
    with pytest.raises(refusals.Refused) as info2:
        _finalise(env, (V, F, d))
    assert info2.value.code == "VISIBILITY_UNRESOLVED" and info2.value.evidence["states_unresolved"] == ["x"]


def test_inspection_digest_is_not_an_input():
    from factory.preserve import finalize
    with pytest.raises(TypeError):
        finalize.finalize_authored_surface_classes(None, None, None, "p" * 64, owner_domain=np.zeros(0), inspection_states_sha256="i" * 64)
