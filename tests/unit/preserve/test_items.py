# tests/unit/preserve/test_items.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen
from tests.unit.preserve.test_coverage import (LIFT, LIFT_BONES, REST, _draft_under_shell, _final_kwargs,
                                               _lift_weights, _states)


def _with_item(tmp_path):
    from factory.preserve import coverage
    V, F, d = _draft_under_shell()
    env = coverage.evaluate_final_product_visibility(product_states=_states(tmp_path, [REST]), **_final_kwargs(V, F, d))
    return V, F, d, env


def test_atomic_replacement_removes_item_faces_adds_item_and_patch(tmp_path):
    from factory.preserve import items, partition as P
    from tests.unit.preserve.test_drafts import _exterior
    V, F, part, ext = _exterior()
    _, _, d, env = _with_item(tmp_path)
    item_V = np.array([[0.4, 0.4, 0.05], [0.6, 0.4, 0.05], [0.5, 0.6, 0.05]]); item_F = np.array([[0, 1, 2]])
    rep = items.replace_fused_item(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), part.owner_domain, part,
                                   item_domain=1, item_candidate_sha256="i" * 64, item_V=item_V, item_F=item_F,
                                   patch_draft=d, final_envelope_with_item=env, tolerance_m=0.002)
    assert rep.removed_faces.size == P.faces_of(part, 1).size
    assert (rep.face_class == "FUNCTIONAL_SURFACE_AUTHORED").sum() == 1
    assert (rep.face_class == "OCCLUDED_RECONSTRUCTION").sum() == (d.face_state == "UNVERIFIED_MISSING_SURFACE_DRAFT").sum()
    assert (rep.face_class == "VISIBLE_SOURCE_PRESERVED").sum() == len(F) - rep.removed_faces.size


def test_uncovered_patch_or_unready_item_is_unresolved(tmp_path):
    from factory.preserve import items, refusals, coverage
    from tests.unit.preserve.test_drafts import _exterior
    V, F, part, ext = _exterior()
    V2, F2, d = _draft_under_shell()
    exposed = coverage.evaluate_final_product_visibility(
        product_states=_states(tmp_path, [REST, LIFT]),
        **_final_kwargs(V2, F2, d, weights=_lift_weights(len(V2), len(d.V)), bone_order=["root", "lift"], bones=LIFT_BONES))
    item_V = np.array([[0.4, 0.4, 0.05], [0.6, 0.4, 0.05], [0.5, 0.6, 0.05]]); item_F = np.array([[0, 1, 2]])
    with pytest.raises(refusals.Refused) as info:
        items.replace_fused_item(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), part.owner_domain, part,
                                 item_domain=1, item_candidate_sha256="i" * 64, item_V=item_V, item_F=item_F,
                                 patch_draft=d, final_envelope_with_item=exposed, tolerance_m=0.002)
    assert info.value.code == "SOURCE_SEPARATION_UNRESOLVED"
    _, _, _, env = _with_item(tmp_path)
    with pytest.raises(refusals.Refused) as info2:
        items.replace_fused_item(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), part.owner_domain, part,
                                 item_domain=1, item_candidate_sha256="short", item_V=item_V, item_F=item_F,
                                 patch_draft=d, final_envelope_with_item=env, tolerance_m=0.002)
    assert info2.value.code == "SOURCE_SEPARATION_UNRESOLVED"


def test_a_provisional_record_or_an_absent_item_is_refused(tmp_path):
    """Amendment 4: the fused item is located by semantic provenance; an
    exterior that carries no face of the named item has nothing to replace
    and is ITEM_REMOVED_WITHOUT_REPLACEMENT, and a provisional coverage
    record is never the phase-4 envelope the transaction needs."""
    from factory.preserve import items, refusals, coverage, partition as P
    from tests.unit.preserve.test_coverage import BONES, VIEWS
    from tests.unit.preserve.test_drafts import _exterior
    V, F, part, ext = _exterior()
    _, _, d, env = _with_item(tmp_path)
    item_V = np.array([[0.4, 0.4, 0.05], [0.6, 0.4, 0.05], [0.5, 0.6, 0.05]]); item_F = np.array([[0, 1, 2]])
    prov = coverage.evaluate_provisional_coverage(d, foundation_sha256="f" * 64, bones=BONES, joint_ranges={},
                                                  garment_V=V, garment_F=F, clearance_m=0.05, physbone_max={}, toggles=[], views=VIEWS)
    with pytest.raises(refusals.Refused) as info:
        items.replace_fused_item(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), part.owner_domain, part,
                                 item_domain=1, item_candidate_sha256="i" * 64, item_V=item_V, item_F=item_F,
                                 patch_draft=d, final_envelope_with_item=prov, tolerance_m=0.002)
    assert info.value.code == "PROVISIONAL_USED_AS_FINAL"
    # a partition whose semantic rows carry no face of the item: nothing to replace
    gone = P.DomainPartition(part.source_sha256, part.domain_names, part.domain_kinds, part.owner_domain, part.loops,
                             part.rules_sha256, part.digest, np.where(part.semantic_class == 1, 0, part.semantic_class),
                             part.semantic_names)
    with pytest.raises(refusals.Refused) as info2:
        items.replace_fused_item(V, F, np.full(len(F), "VISIBLE_SOURCE_PRESERVED"), part.owner_domain, gone,
                                 item_domain=1, item_candidate_sha256="i" * 64, item_V=item_V, item_F=item_F,
                                 patch_draft=d, final_envelope_with_item=env, tolerance_m=0.002)
    assert info2.value.code == "ITEM_REMOVED_WITHOUT_REPLACEMENT"
