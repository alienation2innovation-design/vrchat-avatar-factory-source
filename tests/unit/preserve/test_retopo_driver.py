# tests/unit/preserve/test_retopo_driver.py
import numpy as np
import pytest

from tests.unit.preserve.test_mesh import _grid
from tests.unit.preserve.test_partition import RULES
from tests.unit.preserve.test_spike_report import _synthetic_remesh


def _frozen():
    from factory.preserve.source import FrozenSource
    return FrozenSource("x.glb", "a" * 64, 10, "c" * 64, "f" * 64)


def _inputs():
    from factory.preserve import partition, mesh, exterior
    V, F = _grid(7, 7)
    fc = np.where(mesh.face_centroids(V, F)[:, 0] < 0.5, 0, 1)
    part = partition.partition_domains("a" * 64, V, F, fc, RULES)
    ext = exterior.classify_source_exterior("a" * 64, V, F, part, np.ones(len(F), bool))
    arrays = {"V": V, "F": F, "face_class": fc, "reachable": np.ones(len(F), bool),
              "source_face": np.arange(len(F))}
    return part, ext, arrays, {"source_sha256": "a" * 64, "digest": "d" * 64}


def test_driver_produces_a_sealed_candidate_package(tmp_path):
    from factory.preserve import retopo, formats
    part, ext, arrays, meta = _inputs()
    calls = []

    def assemble(package_path, blend_path):
        calls.append((package_path, blend_path)); return {"ok": True}
    cand = retopo.retopologise_projected(
        _frozen(), ext, part, retopo.DensityRequests.uniform(1 / 6, part.domain_names), None,
        retopo.ProjectionDomain(0.5, 0.0, 1e-3, 1e-9), retopo.RelaxBound(0.25, 1, 0.5),
        probe_arrays=arrays, probe_meta=meta, remesh=_synthetic_remesh, assemble=assemble,
        out_dir=tmp_path)
    assert cand.straddling_faces == 0 and cand.faces > 0
    got, m = formats.read_package(tmp_path / "candidate")
    assert m["digest"] == cand.package_digest
    assert set(got) >= {"V", "F", "owner_face", "origin_face", "domain", "history", "pinned", "pair_ring_a", "pair_ring_b"}
    assert len(m["pairs"]) == 1 and np.allclose(got["V"][got["pair_ring_a"]], got["V"][got["pair_ring_b"]])
    assert m["log"][-1]["name"].startswith("relax")
    assert calls and calls[0][1].name == "candidate.blend"


def test_symmetry_is_refused_unless_none(tmp_path):
    from factory.preserve import retopo, refusals
    part, ext, arrays, meta = _inputs()
    with pytest.raises(refusals.Refused) as info:
        retopo.retopologise_projected(
            _frozen(), ext, part, retopo.DensityRequests.uniform(1 / 6, part.domain_names),
            {"mirror": "x"}, retopo.ProjectionDomain(0.5, 0.0, 1e-3, 1e-9),
            retopo.RelaxBound(0.25, 1, 0.5), probe_arrays=arrays, probe_meta=meta,
            remesh=_synthetic_remesh, assemble=lambda p, b: {"ok": True}, out_dir=tmp_path)
    assert info.value.code == "SYMMETRY_NOT_AUTHORISED"


def test_driver_keeps_a_fused_item_with_provenance_and_records_its_evidence(tmp_path):
    """Amendment 4: the candidate package carries the per-vertex semantic
    class read from origin faces; the meta carries item coverage,
    provenance and registration; a fused strip is still there."""
    from factory.preserve import retopo, formats, partition, exterior
    from tests.unit.preserve.test_partition import RULES_V2, _grid_with_strip
    V, F, fc, strip = _grid_with_strip()
    part = partition.partition_domains("a" * 64, V, F, fc, RULES_V2)
    ext = exterior.classify_source_exterior("a" * 64, V, F, part, np.ones(len(F), bool))
    arrays = {"V": V, "F": F, "face_class": fc, "reachable": np.ones(len(F), bool), "source_face": np.arange(len(F))}
    cand = retopo.retopologise_projected(
        _frozen(), ext, part, retopo.DensityRequests.uniform(1 / 6, part.domain_names), None,
        retopo.ProjectionDomain(0.5, 0.0, 1e-3, 1e-9), retopo.RelaxBound(0.25, 1, 0.5),
        probe_arrays=arrays, probe_meta={"source_sha256": "a" * 64, "digest": "d" * 64},
        remesh=_synthetic_remesh, assemble=lambda p, b: {"ok": True}, out_dir=tmp_path)
    got, m = formats.read_package(tmp_path / "candidate")
    gold = list(part.semantic_names).index("gold")
    assert "semantic" in got and (got["semantic"] == gold).sum() > 0
    assert m["semantic_names"] == list(part.semantic_names)
    assert m["items"]["gold"]["candidate_faces"] > 0 and m["items"]["gold"]["provenance_intact"] is True
    assert m["items"]["gold"]["max_m"] <= 1e-3
    assert "registration" in m and cand.straddling_faces == 0
