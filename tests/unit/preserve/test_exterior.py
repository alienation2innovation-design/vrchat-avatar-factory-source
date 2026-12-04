# tests/unit/preserve/test_exterior.py
import numpy as np
import pytest

from tests.unit.preserve.test_mesh import _grid
from tests.unit.preserve.test_partition import RULES


def _part():
    from factory.preserve import partition, mesh
    V, F = _grid(5, 5)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    return V, F, partition.partition_domains("a" * 64, V, F, fc, RULES)


def test_protected_is_reachability_and_absence_regions_are_the_garment_edge():
    from factory.preserve import exterior
    V, F, part = _part()
    reachable = np.ones(len(F), bool); reachable[3] = False
    ext = exterior.classify_source_exterior("a" * 64, V, F, part, reachable)
    assert ext.protected.tolist() == reachable.tolist()
    kinds = sorted(r.kind for r in ext.absence_regions)
    assert kinds == ["garment_edge", "open_boundary"]
    edge = next(r for r in ext.absence_regions if r.kind == "garment_edge")
    assert edge.loop_id == "skin|vest|0"
    assert ext.classifier_version == "1" and len(ext.digest) == 64
    assert ext.unresolved_faces.size == 0


def test_no_state_declaration_is_consulted():
    """The signature has no states parameter: phase 1 reads the source only."""
    import inspect
    from factory.preserve import exterior
    params = inspect.signature(exterior.classify_source_exterior).parameters
    assert "states" not in params and "envelope" not in params


def test_negative_owner_is_unresolved_and_refuses():
    from factory.preserve import exterior, refusals, partition
    V, F, part = _part()
    owner = part.owner_domain.copy(); owner[2] = -1
    broken = partition.DomainPartition(part.source_sha256, part.domain_names,
                                       part.domain_kinds, owner, part.loops,
                                       part.rules_sha256, part.digest,
                                       part.semantic_class, part.semantic_names)
    with pytest.raises(refusals.Refused) as info:
        exterior.classify_source_exterior("a" * 64, V, F, broken, np.ones(len(F), bool))
    assert info.value.code == "SURFACE_CLASS_UNRESOLVED"
    assert info.value.evidence["faces"] == [2]


def test_reachability_length_mismatch_refuses():
    from factory.preserve import exterior, refusals
    V, F, part = _part()
    with pytest.raises(refusals.Refused) as info:
        exterior.classify_source_exterior("a" * 64, V, F, part, np.ones(3, bool))
    assert info.value.code == "SURFACE_CLASS_UNRESOLVED"
