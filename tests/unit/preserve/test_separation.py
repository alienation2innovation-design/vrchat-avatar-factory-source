# tests/unit/preserve/test_separation.py
import numpy as np
import pytest

from tests.fixtures.preserve.synthetic import gen
from tests.unit.preserve.test_drafts import _exterior


def test_relabelling_with_identical_exterior_passes_and_names_parts():
    from factory.preserve import separation
    V, F, part, ext = _exterior()
    sep = separation.separate_garments(V, F, part.owner_domain, ext, part, "r" * 64,
                                       after_V=V.copy(), after_F=F.copy(), after_owner_face=part.owner_domain.copy())
    assert set(sep.parts) == {"skin", "vest"}
    assert sep.exterior_check["max_displacement_mm"] == 0.0 and sep.render_check is None


def test_a_moved_vertex_is_refused():
    from factory.preserve import separation, refusals
    V, F, part, ext = _exterior()
    moved = V.copy(); moved[10, 2] += 0.001
    with pytest.raises(refusals.Refused) as info:
        separation.separate_garments(V, F, part.owner_domain, ext, part, "r" * 64,
                                     after_V=moved, after_F=F.copy(), after_owner_face=part.owner_domain.copy())
    assert info.value.code == "SEPARATION_MOVED_THE_EXTERIOR"


def test_unresolved_owner_is_unresolved():
    from factory.preserve import separation, refusals
    V, F, part, ext = _exterior()
    owner = part.owner_domain.copy(); owner[3] = -1
    with pytest.raises(refusals.Refused) as info:
        separation.separate_garments(V, F, owner, ext, part, "r" * 64,
                                     after_V=V.copy(), after_F=F.copy(), after_owner_face=owner.copy())
    assert info.value.code == "SOURCE_SEPARATION_UNRESOLVED" and info.value.evidence["faces"] == [3]


def test_boundary_ring_vertices_are_reported_and_shared_by_both_parts():
    """The skin|vest ring: every vertex on it touches a face of each domain, and
    the report names it so the per-part split can copy it to both sides."""
    from factory.preserve import separation
    V, F, part, ext = _exterior()
    sep = separation.separate_garments(V, F, part.owner_domain, ext, part, "r" * 64,
                                       after_V=V.copy(), after_F=F.copy(), after_owner_face=part.owner_domain.copy())
    ring = sep.boundary_rings["skin|vest"]
    assert ring.size > 0
    skin_verts = set(np.unique(F[sep.parts["skin"]]).tolist()); vest_verts = set(np.unique(F[sep.parts["vest"]]).tolist())
    assert set(ring.tolist()) == skin_verts & vest_verts
    # the same ring, read from Plan 1's partition loops, agrees vertex for vertex
    loop = next(l for l in part.loops if {l.domain_a, l.domain_b} == {0, 1})
    assert set(ring.tolist()) == set(loop.vertices.tolist())


def test_render_difference_beyond_noise_is_refused():
    from factory.preserve import separation, refusals
    V, F, part, ext = _exterior()
    depth = np.zeros((8, 8)); mask = np.ones((8, 8), bool)
    before = {"depth_front": depth, "mask_front": mask}
    after = {"depth_front": depth + 0.01, "mask_front": mask}
    with pytest.raises(refusals.Refused) as info:
        separation.separate_garments(V, F, part.owner_domain, ext, part, "r" * 64,
                                     after_V=V.copy(), after_F=F.copy(), after_owner_face=part.owner_domain.copy(),
                                     render_before=before, render_after=after,
                                     render_noise={"depth": 1e-6, "normal_deg": 0.01, "iou": 1e-6})
    assert info.value.code == "SEPARATION_RENDER_DIFFERS"
