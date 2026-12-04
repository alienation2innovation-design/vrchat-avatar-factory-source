"""Exporter side of region-packet-index/1: explicit window declaration, registration identity from the evidence file, producer-eligibility fields.  Synthetic only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.dcc import relay_eye_author_export as X
from factory.qa import face_producer as FP
from tests.unit.qa import face_fixtures as FX

SRC, TGT = "a" * 64, "b" * 64


def _evidence(tmp_path, matrix=None, src=SRC, tgt=TGT):
    doc = {"construction_source": {"source": {"sha256": src}, "target": {"sha256": tgt}},
           "acceptance": {"normal_surface": {"target_to_source_gltf": matrix or FX.MATRIX}}}
    p = tmp_path / "body-point.json"
    p.write_text(json.dumps(doc), "utf-8")
    return p


def test_registration_identity_comes_from_the_transform_bytes_not_the_file_path(tmp_path):
    a = X.registration_from_evidence(_evidence(tmp_path), source_sha256=SRC, target_sha256=TGT, scale=0.95)
    (tmp_path / "copy").mkdir()
    b = X.registration_from_evidence(_evidence(tmp_path / "copy"), source_sha256=SRC, target_sha256=TGT)
    assert a["registration_id"] == b["registration_id"] == FP.registration_identity(FX.MATRIX, source_sha256=SRC, target_sha256=TGT)
    other = [list(r) for r in FX.MATRIX]
    other[0][3] += 1e-9
    assert X.registration_from_evidence(_evidence(tmp_path, other), source_sha256=SRC, target_sha256=TGT)["registration_id"] != a["registration_id"]
    assert FP.registration_problems(a, source_sha256=SRC) == [] and FP.registration_problems(dict(a, role="x"), source_sha256=SRC)


def test_registration_for_another_source_target_or_scale_is_refused(tmp_path):
    with pytest.raises(X.ExportRefused, match="another source/target"):
        X.registration_from_evidence(_evidence(tmp_path), source_sha256="c" * 64, target_sha256=TGT)
    with pytest.raises(X.ExportRefused, match="another source/target"):
        X.registration_from_evidence(_evidence(tmp_path), source_sha256=SRC, target_sha256="c" * 64)
    with pytest.raises(X.ExportRefused, match="scale"):
        X.registration_from_evidence(_evidence(tmp_path), source_sha256=SRC, target_sha256=TGT, scale=0.9)
    bad = [list(r) for r in FX.MATRIX]
    bad[3] = [0, 0, 0, 2]
    with pytest.raises(X.ExportRefused, match="4x4"):
        X.registration_from_evidence(_evidence(tmp_path, bad), source_sha256=SRC, target_sha256=TGT)


def test_content_hash_covers_every_declaration():
    d = FX.packet_data("left")
    base = dict(vertex_index_map=d["map"], window_vertex_ids=np.arange(5), replaced_interface_faces=np.arange(3), boundary_directed_edges=np.array([[0, 1], [1, 2]]), n_interface=10)
    h = FP.index_map_content_sha256(**base)
    assert h == FP.index_map_content_sha256(**{k: (np.asarray(v).astype(np.int32) if k != "n_interface" else v) for k, v in base.items()})      # dtype-independent
    for k, v in (("vertex_index_map", d["map"][::-1].copy()), ("window_vertex_ids", np.arange(6)), ("replaced_interface_faces", np.arange(4)),
                 ("boundary_directed_edges", np.array([[0, 1], [2, 1]])), ("n_interface", 11)):
        assert FP.index_map_content_sha256(**dict(base, **{k: v})) != h, k


def test_window_declaration_is_explicit_lists_and_matches_the_directed_boundary(tmp_path):
    w = FX.build_world(tmp_path / "w")
    d = FX.packet_data("left")
    decl = X.window_declaration(d["map"], w["interface"])
    assert decl["window_vertex_ids"].tolist() == FX.window_verts("left")
    assert len(decl["replaced_interface_faces"]) == 50 and len(decl["boundary_directed_edges"]) == 20
    _n, T, _g, N = FP.interface_faces(w["interface"])
    assert np.array_equal(decl["boundary_directed_edges"], FP.directed_boundary_edges(T[decl["replaced_interface_faces"]]))
    arrs = X.declaration_arrays(d["map"], decl)
    assert set(arrs) == set(FP.DECLARATION_ARRAYS) and int(arrs["n_interface"]) == N


def test_removed_interface_faces_are_added_with_their_vertices(tmp_path):
    w = FX.build_world(tmp_path / "w")
    _n, T, _g, N = FP.interface_faces(w["interface"])
    d = FX.packet_data("left")
    outside = int(np.nonzero(~np.isin(T, FX.window_verts("left")).any(1))[0][0])           # an interface face wholly outside the window
    base = X.window_declaration(d["map"], w["interface"])
    more = X.window_declaration(d["map"], w["interface"], [outside])
    assert len(more["replaced_interface_faces"]) == len(base["replaced_interface_faces"]) + 1
    assert set(T[outside].tolist()) <= set(more["window_vertex_ids"].tolist())
    with pytest.raises(X.ExportRefused, match="replaces no interface face"):
        X.window_declaration(np.array([N + 1, N + 2]), w["interface"])
    with pytest.raises(X.ExportRefused, match="absent from"):
        X.interface_face_ids(w["interface"], np.array([[0, 1, N - 1]]))


def test_check_producer_fields_refuses_inconsistent_identity(tmp_path):
    w = FX.build_world(tmp_path / "w")
    sc = json.loads(Path(w["left"]).with_name(X.SIDECAR_NAME).read_text("utf-8"))
    pk = {k: sc[k] for k in X.PRODUCER_FIELDS}
    X.check_producer_fields(pk)
    with pytest.raises(X.ExportRefused, match="registration"):
        X.check_producer_fields(dict(pk, registration_id="d" * 64))
    with pytest.raises(X.ExportRefused, match="lowercase sha256"):
        X.check_producer_fields(dict(pk, index_map_sha256="xyz"))
    with pytest.raises(X.ExportRefused, match="packet_format"):
        X.check_producer_fields(dict(pk, packet_format="region-packet-index/0"))


def test_vertex_uv_set_is_declared_per_packet_vertex_and_is_bound_into_the_content_hash():
    """The real interface carries one TEXCOORD_0 per primitive: each interface vertex declares which primitive's UV it carries (0 budget, 1 patch), packet-added vertices -1."""
    owner = np.array([0, 1, 2, 1, 3, 1], np.int64)
    vm = np.array([5, 3, 0, 1, 7, 9], np.int64)                     # 7 and 9 are packet-added (n_interface = 6)
    got = X.vertex_uv_set_for(vm, owner, 6)
    assert got.tolist() == [1, 1, 0, 1, -1, -1]
    decl = {"n_interface": 6, "window_vertex_ids": np.array([1], np.int64), "replaced_interface_faces": np.array([0], np.int64),
            "boundary_directed_edges": np.zeros((0, 2), np.int64)}
    arrays = X.declaration_arrays(vm, decl, vertex_uv_set=got)
    assert arrays["vertex_uv_set"].tolist() == got.tolist()
    base = FP.index_map_content_sha256(vm, decl["window_vertex_ids"], decl["replaced_interface_faces"], decl["boundary_directed_edges"], 6)
    with_uv = FP.index_map_content_sha256(vm, decl["window_vertex_ids"], decl["replaced_interface_faces"], decl["boundary_directed_edges"], 6, vertex_uv_set=got)
    flipped = FP.index_map_content_sha256(vm, decl["window_vertex_ids"], decl["replaced_interface_faces"], decl["boundary_directed_edges"], 6, vertex_uv_set=1 - np.clip(got, 0, 1))
    assert len({base, with_uv, flipped}) == 3                       # a different UV declaration is a different packet
