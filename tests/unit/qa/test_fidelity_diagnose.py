"""Controls for tools/relay_fidelity_diagnose.py.  SYNTHETIC only (a procedural sphere); nothing here is Relay evidence.

Each control builds a candidate that is wrong in exactly ONE way and asserts that the diagnostic names exactly that failure (a distinct finding set), and that a correctly
registered copy reads clean."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from factory.qa import face_fidelity as FF
from tests.unit.qa import fidelity_fixtures as FX
from tools import relay_fidelity_diagnose as D

REPO = Path(__file__).resolve().parents[3]


def _mesh():
    p, f, n = FX.uv_sphere(24, 48)
    return D.mesh_from_arrays(p, f[:, ::-1].copy(), n)          # uv_sphere winds inward; flip so winding agrees with the outward stored normals


def _budget_matrix(scale=0.95, ang=0.02, t=(0.01, -0.02, 0.03)):
    c, s = np.cos(ang), np.sin(ang)
    m = np.eye(4)
    m[:3, :3] = scale * np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    m[:3, 3] = t
    return m


def _candidate_for(src, M):
    """The source expressed in the candidate's own frame by the INVERSE of the registration (what a correctly registered copy is)."""
    return FF.apply_registration(src, np.linalg.inv(M))


def _ids(packet):
    return sorted(f["id"] for f in packet["findings"])


def _run(src, cand, M=None, **kw):
    return D.diagnose_meshes(src, cand, np.eye(4) if M is None else M, FX.cameras(), with_nearest=False, **kw)


def _worst(packet):
    return packet["aggregate"]["worst_p99_stored_pair_deg"]


# ------------------------------------------------------------------ the clean control
def test_correct_registered_copy_reads_clean():
    src, M = _mesh(), _budget_matrix()
    pk = _run(src, _candidate_for(src, M), M)
    assert _ids(pk) == []
    assert pk["status"] == D.STATUS and pk["fidelity_pass"] is None
    assert pk["transforms"]["registration"]["handedness"] == "right" and pk["transforms"]["registration"]["uniform_scale"]
    assert _worst(pk) < 1.0, "a registered exact copy must agree to well under a degree"
    for c in pk["per_camera_after_registration"]:
        assert c["fraction_pixels_not_corresponding"] == 0.0
        assert c["where_large_errors_are"]["opposite_pixels"] == 0
    for who in ("source", "candidate_raw", "candidate_registered"):
        assert pk["normals_vs_geometry"][who]["reading"] == "CONSISTENT"


def test_registration_changes_the_unregistered_reading_but_not_the_registered_one():
    src, M = _mesh(), _budget_matrix(scale=0.8)
    pk = _run(src, _candidate_for(src, M), M)
    assert _ids(pk) == []
    assert any(c["silhouette_mismatch"] > 0.05 for c in pk["per_camera_before_registration"])      # unregistered, the 0.8 scale is visible
    assert all(c["silhouette_mismatch"] < 0.01 for c in pk["per_camera_after_registration"])


# ------------------------------------------------------------------ one control per failure
def test_reversed_triangle_winding_is_named_and_is_not_negated_normals():
    src = _mesh()
    cand = dict(src)
    cand["faces"] = np.asarray(src["faces"])[:, ::-1].copy()
    pk = _run(src, cand)
    assert _ids(pk) == ["REVERSED_TRIANGLE_WINDING", "STORED_NORMALS_VS_OWN_GEOMETRY_REVERSED_RELATIVE_TO_GEOMETRY"]
    c = pk["per_camera_after_registration"][0]["normal_pairs"]
    assert c["stored_cand_vs_stored_src(MEASURED)"]["p50"] < 1.0, "the stored-normal metric cannot see a winding reversal"
    assert c["geometric_cand_vs_geometric_src"]["p50"] > 170.0
    assert pk["normals_vs_geometry"]["candidate_registered"]["face_mean_dot_negative_fraction"] > 0.99


def test_negated_vertex_normals_are_named_and_are_not_a_winding_reversal():
    src = _mesh()
    cand = dict(src)
    cand["normals"] = -np.asarray(src["normals"])
    pk = _run(src, cand)
    assert _ids(pk) == ["NEGATED_VERTEX_NORMALS", "STORED_NORMALS_VS_OWN_GEOMETRY_REVERSED_RELATIVE_TO_GEOMETRY"]
    c = pk["per_camera_after_registration"][0]["normal_pairs"]
    assert c["stored_cand_vs_stored_src(MEASURED)"]["p50"] > 170.0
    assert c["geometric_cand_vs_geometric_src"]["p50"] < 1.0
    assert _worst(pk) > 170.0


def test_mirrored_registration_is_named_and_its_winding_is_now_compensated():
    """CLOSED latent gap (CAUSE-PACKET measurement 6): face_fidelity.apply_registration re-winds the faces of a negative-determinant registration, so a mirror can no longer blind the
    stored-normal metric.  The diagnostic still NAMES the mirrored registration; the winding is consistent after it."""
    src = _mesh()
    M = _budget_matrix()
    M[:3, :3] = M[:3, :3] @ np.diag([-1.0, 1.0, 1.0])
    cand = _candidate_for(src, M)                                     # the source in the candidate's mirrored frame; apply_registration(inverse) re-wound it outward
    pk = _run(src, cand, M)
    assert pk["transforms"]["registration"]["handedness"] == "left_MIRRORED" and pk["transforms"]["registration"]["determinant"] < 0
    ids = _ids(pk)
    assert "MIRRORED_REGISTRATION" in ids and "REVERSED_TRIANGLE_WINDING" not in ids and "NEGATED_VERTEX_NORMALS" not in ids
    assert _worst(pk) < 1.0
    assert pk["normal_transform_selftest"]["verdict"]["winding_compensated_when_determinant_negative"] is True
    assert pk["normal_transform_selftest"]["mirror_x_uniform"]["stored_vs_new_geometric_face_normal_max_dot"] > 0.999


def test_nonuniform_scale_is_named_and_the_normal_transform_stays_correct():
    src = _mesh()
    M = np.diag([1.0, 1.0, 1.3, 1.0])
    pk = _run(src, _candidate_for(src, M), M)
    assert _ids(pk) == ["NONUNIFORM_REGISTRATION_SCALE"]
    assert pk["transforms"]["registration"]["anisotropy_max_over_min"] == pytest.approx(1.3)
    assert _worst(pk) < 1.0                                  # inverse-transpose keeps the stored normals right
    v = pk["normal_transform_selftest"]["verdict"]
    assert v["normal_transform_is_inverse_transpose"] and v["naive_A_n_would_be_wrong_for_nonuniform_scale"]
    assert pk["normals_vs_geometry"]["candidate_registered"]["reading"] == "CONSISTENT"


def test_split_normals_are_counted_at_identical_positions():
    src = _mesh()
    f = np.asarray(src["faces"])
    g = D.face_normals(src)
    P = src["positions"][f].reshape(-1, 3)
    cand = D.mesh_from_arrays(P, np.arange(len(P)).reshape(-1, 3), np.repeat(g, 3, axis=0))       # unwelded, flat shaded
    pk = _run(src, cand)
    assert _ids(pk) == ["SPLIT_NORMALS"]
    s = pk["split_normals"]
    assert s["candidate"]["groups_with_normal_split"] > 0.9 * s["candidate"]["distinct_positions"] * 0.5
    assert s["candidate"]["vertices_per_position"] > 3.0
    assert s["source"]["groups_with_normal_split"] == 0 and s["source"]["groups_with_duplicates"] == 2     # the two pole rings


def test_missing_normals_are_named_from_the_glb(tmp_path):
    parts = FX.source_parts()
    pth = tmp_path / "nonormal.glb"
    FX.write_glb(pth, parts, metadata=None)
    _patch_glb(pth, lambda js: [p["attributes"].pop("NORMAL") for m in js["meshes"] for p in m["primitives"]])
    src = _mesh()
    cand = FF.load_glb_mesh(pth)                                  # face_fidelity substitutes smooth normals
    pk = _run(src, cand, cand_glb_report=D.glb_report(pth), src_glb_report=None)
    assert "NORMALS_MISSING_FALLBACK_SMOOTH" in _ids(pk)
    assert D.glb_report(pth)["any_missing_NORMAL"] is True
    ok = tmp_path / "ok.glb"
    FX.write_glb(ok, parts, metadata=None)
    assert D.glb_report(ok)["any_missing_NORMAL"] is False


def test_glb_report_flags_mirrored_and_nonuniform_nodes(tmp_path):
    a = tmp_path / "mirror.glb"
    FX.write_glb(a, FX.source_parts(), metadata=None)
    _patch_glb(a, lambda js: js["nodes"][0].update({"scale": [-1.0, 1.0, 1.0]}))
    r = D.glb_report(a)
    assert r["any_mirrored_node"] and r["nodes_with_mesh"][0]["world"]["determinant"] == pytest.approx(-1.0)
    b = tmp_path / "aniso.glb"
    FX.write_glb(b, FX.source_parts(), metadata=None)
    _patch_glb(b, lambda js: js["nodes"][0].update({"scale": [1.0, 2.0, 1.0]}))
    r = D.glb_report(b)
    assert r["any_nonuniform_node"] and not r["any_mirrored_node"]


def test_aperture_with_back_facing_cap_is_localised_not_global():
    """The shape of the real Relay reading: a cap behind a removed patch, wound away from the viewer.  Local, non-corresponding, and not any global failure."""
    src = _mesh()
    f = np.asarray(src["faces"])
    cen = src["positions"][f].mean(1)
    cen = cen / np.linalg.norm(cen, axis=1, keepdims=True)
    hole = cen @ np.array([0.0, 0.0, 1.0]) > 0.97
    assert hole.sum() > 5
    keep = ~hole
    P2 = src["positions"][f[hole]].reshape(-1, 3) - np.array([0.0, 0.0, 0.15])
    F2 = np.arange(len(P2)).reshape(-1, 3)[:, ::-1]
    N2 = -np.asarray(src["normals"])[f[hole]].reshape(-1, 3)
    P = np.concatenate([src["positions"], P2])
    F = np.concatenate([f[keep], F2 + len(src["positions"])])
    N = np.concatenate([np.asarray(src["normals"]), N2])
    cand = D.mesh_from_arrays(P, F, N)
    pk = _run(src, cand)
    assert _ids(pk) == ["LOCALISED_OPPOSITE_NORMALS_AT_NON_CORRESPONDING_PIXELS"]
    fnd = pk["findings"][0]
    assert "front" in fnd["cameras"]
    front = next(c for c in pk["per_camera_after_registration"] if c["camera"] == "front")
    w = front["where_large_errors_are"]
    assert w["opposite_pixels_candidate_back_facing_fraction"] > 0.95 and w["opposite_pixels_candidate_behind_source_fraction"] > 0.95
    cf = front["counterfactual_populations_NOT_METRICS"]
    assert cf["p99_deg_all_joint(as measured)"] > 90.0 and cf["p99_deg_excluding_opposite_pixels"] < 5.0
    assert cf["if_candidate_back_faces_culled"]["candidate_triangles_removed_fraction"] > 0.4


# ------------------------------------------------------------------ determinism, labelling, CLI
def test_packet_is_deterministic():
    src, M = _mesh(), _budget_matrix()
    cand = _candidate_for(src, M)
    a, b = _run(src, cand, M), _run(src, cand, M)
    assert D.sha_obj(a) == D.sha_obj(b)
    assert D.canon(a) == D.canon(b)


def test_cli_refuses_an_unlabelled_output_directory_and_labels_a_real_run(tmp_path):
    root = tmp_path / "repo"
    (root / "docs/afgen/relay-baseline").mkdir(parents=True)
    src_p, cand_p = tmp_path / "src.glb", tmp_path / "cand.glb"
    parts = FX.source_parts()
    parts[0]["faces"] = np.asarray(parts[0]["faces"])[:, ::-1].copy()                  # outward winding
    FX.write_glb(src_p, parts, metadata=None)
    FX.write_glb(cand_p, parts, metadata=None)
    reg = tmp_path / "reg.json"
    reg.write_text(json.dumps({"registration_id": "synthetic", "target_to_source_gltf": np.eye(4).tolist()}), encoding="utf-8")
    cams = tmp_path / "cams.json"
    cams.write_text(json.dumps(FX.cameras()), encoding="utf-8")
    with pytest.raises(SystemExit):
        D.main(["--repo-root", str(REPO), "--source", str(src_p), "--interface", str(cand_p), "--registration", str(reg), "--cameras", str(cams), "--out-dir", str(tmp_path / "plain")])
    out = tmp_path / "relay-diagnostic-run"
    assert D.main(["--repo-root", str(REPO), "--source", str(src_p), "--interface", str(cand_p), "--registration", str(reg), "--cameras", str(cams), "--out-dir", str(out)]) == 0
    doc = json.loads((out / "cause-packet.json").read_text("utf-8"))
    assert doc["status"] == D.STATUS and doc["fidelity_pass"] is None
    assert doc["findings"] == []
    assert doc["inputs"]["source"]["sha256"] == FF._file_sha(src_p)
    assert doc["code_locations"]["face_fidelity.view_metrics_normal_p99"]["lines"], "the file:line evidence must be located in the real face_fidelity.py"
    assert doc["code_locations"]["face_appearance.never_reads_normals_or_normalTexture"]["normalTexture_mentions"] == []


# ------------------------------------------------------------------ helper
def _patch_glb(path, mutate):
    """Rewrite a GLB's JSON chunk (keeping the BIN chunk) after ``mutate(js)``."""
    b = Path(path).read_bytes()
    n, _ = struct.unpack_from("<II", b, 12)
    js = json.loads(b[20:20 + n].decode())
    rest = b[20 + n:]
    mutate(js)
    raw = json.dumps(js, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 4)
    Path(path).write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(raw) + len(rest)) + struct.pack("<I4s", len(raw), b"JSON") + raw + rest)
