# tests/unit/preserve/test_project_after.py
import numpy as np
import pytest

from tests.unit.preserve.test_mesh import _grid
from tests.unit.preserve.test_partition import RULES


def _setup():
    from factory.preserve import partition, mesh, domainindex
    V, F = _grid(7, 7)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    return V, F, part, domainindex.DomainIndex(V, F, part)


def _coarse_patch(domain, part, V, F):
    """A coarse 'remeshed' patch: the domain's own vertices lifted 5 mm, so
    operation zero has something to project."""
    from factory.preserve import partition
    faces = partition.faces_of(part, domain)
    used = np.unique(F[faces])
    remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
    Vq = V[used] + np.array([0, 0, 0.005])
    Fq = remap[F[faces]]
    return Vq, Fq, faces


def test_operation_zero_projects_only_against_the_patch():
    from blender_scripts.authoring.preserve import project_after as PA
    V, F, part, idx = _setup()
    Vq, Fq, faces = _coarse_patch(1, part, V, F)
    state = PA.operation_zero(Vq, Fq, faces, 1, idx, name="vest")
    assert np.allclose(state.V[:, 2], 0.0)
    assert (state.domain == 1).all()
    assert np.isin(state.origin_face, faces).all()
    rows = state.history.rows()
    assert (rows["op"] == 0).all() and np.allclose(rows["before_m"], 0.005)
    assert np.allclose(rows["after_m"], 0.0)
    assert state.log[0]["name"] == "vest" and len(state.log[0]["snapshot_after"]) == 64


def test_relax_then_reproject_stays_in_domain_and_appends():
    from blender_scripts.authoring.preserve import project_after as PA
    V, F, part, idx = _setup()
    Vq, Fq, faces = _coarse_patch(0, part, V, F)
    state = PA.operation_zero(Vq, Fq, faces, 0, idx, name="skin")
    pinned = np.flatnonzero(np.isclose(Vq[:, 0], 0.5))     # the loop side
    op = PA.relax_op(Fq, factor=0.25, iterations=1, max_step_m=0.02, pinned=pinned)
    state = PA.project_after(state, "relax", op, idx, radius_m=0.5, min_normal_dot=0.0,
                             ambiguity_margin_m=0.001, tolerance_m=1e-9)
    assert state.next_op == 2
    latest = state.history.latest()
    assert (latest["op"] == 1).sum() >= 1
    assert (latest["domain"] == 0).all()
    assert np.allclose(state.V[:, 2], 0.0)
    assert state.log[-1]["snapshot_before"] != state.log[-1]["snapshot_after"] or \
        state.log[-1]["max_after_m"] == 0.0


def test_relaxation_bound_is_declared_and_enforced():
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import refusals
    V, F, part, idx = _setup()
    Vq, Fq, faces = _coarse_patch(0, part, V, F)
    state = PA.operation_zero(Vq, Fq, faces, 0, idx, name="skin")
    with pytest.raises(refusals.Refused) as info:
        PA.project_after(state, "relax", PA.relax_op(Fq, factor=0.9, iterations=1,
                                                     max_step_m=0.02, pinned=np.array([], int)),
                         idx, radius_m=0.5, min_normal_dot=0.0, ambiguity_margin_m=0.001,
                         tolerance_m=1e-9)
    assert info.value.code == "RELAXATION_BOUND_EXCEEDED"


def test_a_jump_across_the_domain_boundary_is_ambiguous():
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import refusals
    V, F, part, idx = _setup()
    Vq, Fq, faces = _coarse_patch(0, part, V, F)
    state = PA.operation_zero(Vq, Fq, faces, 0, idx, name="skin")

    def push_into_vest(Vc):
        Vc[:, 0] += 0.45          # every skin vertex now sits over domain 1
        return Vc
    with pytest.raises(refusals.Refused) as info:
        PA.project_after(state, "push", push_into_vest, idx, radius_m=0.15,
                         min_normal_dot=0.0, ambiguity_margin_m=0.001, tolerance_m=1e-9)
    assert info.value.code == "PROJECTION_DOMAIN_AMBIGUOUS"
    assert info.value.evidence["vertices"]        # the offending set is evidence


def test_protected_vertex_may_not_move():
    from blender_scripts.authoring.preserve import project_after as PA
    from factory.preserve import refusals
    V, F, part, idx = _setup()
    Vq, Fq, faces = _coarse_patch(0, part, V, F)
    state = PA.operation_zero(Vq, Fq, faces, 0, idx, name="skin")
    state.protected = np.array([0])

    def nudge(Vc):
        Vc[0, 1] += 0.001
        return Vc
    with pytest.raises(refusals.Refused) as info:
        PA.project_after(state, "nudge", nudge, idx, radius_m=0.5, min_normal_dot=0.0,
                         ambiguity_margin_m=0.001, tolerance_m=1e-9)
    assert info.value.code == "PROTECTED_VERTEX_MOVED"
