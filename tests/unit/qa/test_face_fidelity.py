"""Controls for factory.qa.face_fidelity and the mask-level eye checks.  SYNTHETIC controls only -- none of this is Relay appearance evidence."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from factory.qa import eye_local_checks as LC
from factory.qa import face_fidelity as FF

ROOT = Path(__file__).resolve().parents[3]
IDENTITY = ROOT / "contracts/identity/visual/relay.json"
V2 = ROOT / "contracts/eye/relay-eye-source-target-v2.json"
REPORT = ROOT / "docs/afgen/relay-eye-reject-9f03d8ed/eye-author.json"


def _normals(n=1500, seed=1):
    v = np.random.default_rng(seed).normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_shading_smooth_passes_and_faceted_fails_and_shape_mismatch_raises():
    s = _normals()
    smooth = s + np.random.default_rng(2).normal(scale=0.01, size=s.shape)
    q = np.round(s * 2) / 2
    q[np.linalg.norm(q, axis=1) == 0] = (1, 0, 0)
    assert FF.shading_continuity(smooth, s, max_p99_deg=8.0)["ok"]
    assert not FF.shading_continuity(q, s, max_p99_deg=8.0)["ok"]
    with pytest.raises(ValueError):
        FF.shading_continuity(s[:10], s, max_p99_deg=8.0)


def _ellipse(rx=40, ry=10, h=64, w=96):
    yy, xx = np.mgrid[0:h, 0:w]
    return ((xx - w / 2) / rx) ** 2 + ((yy - h / 2) / ry) ** 2 <= 1


def test_contour_matching_oversized_and_ragged():
    src = _ellipse()
    same = FF.contour_comparison(_ellipse(), src)
    assert same["iou"] == 1.0 and same["area_ratio"] == 1.0
    big = FF.contour_comparison(_ellipse(44, 18), src)
    assert big["area_ratio"] > 1.4 and big["iou"] < 0.75
    rng = np.random.default_rng(0)
    ring = np.roll(src, 1, 0) | np.roll(src, -1, 0)
    ragged = src ^ ((rng.random(src.shape) < 0.5) & ring)
    assert FF.contour_comparison(ragged, src)["boundary_roughness"] > same["boundary_roughness"] + 0.05
    with pytest.raises(ValueError):
        FF.contour_comparison(src, src[:10])


def test_empty_source_mask_is_not_a_match():
    r = FF.contour_comparison(_ellipse(), np.zeros((64, 96), bool))
    assert r["iou"] == 0.0 and r["area_ratio"] == float("inf")


def test_draft_contract_is_refused_operationally_and_a_measured_one_loads(tmp_path):
    for p in (IDENTITY, V2):
        assert FF.load_contract(p)["status"] == "DRAFT_UNMEASURED"
        with pytest.raises(FF.ContractDraftRefused):
            FF.load_contract(p, operational=True)
    ok = tmp_path / "m.json"
    ok.write_text(json.dumps({"status": "MEASURED", "operational_use": "ALLOWED"}), encoding="utf-8")
    assert FF.load_contract(ok, operational=True)["status"] == "MEASURED"
    # a draft with a forged status but operational_use REFUSED is still refused
    f = tmp_path / "f.json"
    f.write_text(json.dumps({"status": "MEASURED", "operational_use": "REFUSED"}), encoding="utf-8")
    with pytest.raises(FF.ContractDraftRefused):
        FF.load_contract(f, operational=True)


def test_identity_contract_has_its_required_keys_and_lists_what_is_missing():
    c = json.loads(IDENTITY.read_text("utf-8"))
    for k in ("schema", "status", "operational_use", "source", "cameras", "views", "semantic_regions", "protected_silhouettes", "protected_regions",
              "allowed_functional_transition_zones", "material_texture_identities", "observed_notes", "missing_for_operational_use", "visual_review_required"):
        assert k in c, k
    assert c["source"]["sha256"] == "6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140"
    assert c["status"] == "DRAFT_UNMEASURED" and c["operational_use"] == "REFUSED" and c["visual_review_required"] is True
    assert c["views"] and all(v["captured"] is False for v in c["views"])
    assert c["missing_for_operational_use"]
    v2 = json.loads(V2.read_text("utf-8"))
    assert v2["status"] == "DRAFT_UNMEASURED" and v2["eye_mask_thresholds"] == {}
    assert set(v2["required_masks"]) == set(FF.REQUIRED_EYE_MASK_EVIDENCE)


def _evidence(**over):
    row = {"iou": 0.95, "area_ratio": 1.0, "boundary_roughness": 0.02}
    ev = {n: dict(row) for n in FF.REQUIRED_EYE_MASK_EVIDENCE}
    ev.update(over)
    return ev


def _frozen():
    return {"status": "MEASURED", "operational_use": "ALLOWED",
            "eye_mask_thresholds": {n: {"iou_min": 0.85, "area_ratio_min": 0.8, "area_ratio_max": 1.25, "boundary_roughness_max": 0.1} for n in FF.REQUIRED_EYE_MASK_EVIDENCE}}


def test_the_9f03d8ed_report_is_unmeasured_even_against_a_frozen_contract():
    sec = json.loads(REPORT.read_text("utf-8"))["eyes"]["right"]
    assert sec["status"] == "PASS"
    out = FF.eye_region_verdict(sec, _frozen())
    assert out["verdict"] == "UNMEASURED" and set(FF.REQUIRED_EYE_MASK_EVIDENCE) <= set(out["missing"]) and out["visual_review_required"] is True


def test_eye_region_verdict_controls():
    assert FF.eye_region_verdict({"mask_evidence": _evidence()}, _frozen())["verdict"] == "PASS"
    bad = _evidence(upper_band_mask={"iou": 0.5, "area_ratio": 1.9, "boundary_roughness": 0.4})
    out = FF.eye_region_verdict({"mask_evidence": bad}, _frozen())
    assert out["verdict"] == "FAIL" and out["failed"] == ["upper_band_mask"]
    one_missing = _evidence()
    del one_missing["blink100_mask"]
    out = FF.eye_region_verdict({"mask_evidence": one_missing}, _frozen())
    assert out["verdict"] == "UNMEASURED" and out["missing"] == ["blink100_mask"]
    # complete evidence but a DRAFT contract or no frozen thresholds is still never PASS
    assert FF.eye_region_verdict({"mask_evidence": _evidence()}, {"status": "DRAFT_UNMEASURED"})["verdict"] == "UNMEASURED"
    assert FF.eye_region_verdict({"mask_evidence": _evidence()}, {"status": "MEASURED"})["verdict"] == "UNMEASURED"
    assert FF.eye_region_verdict(None, _frozen())["verdict"] == "UNMEASURED"


def test_outside_transition_helpers_report_problems_and_accept_identical_data():
    rng = np.random.default_rng(5)
    pos = rng.normal(size=(100, 3))
    trans = np.zeros(100, bool)
    trans[:10] = True
    moved = pos.copy()
    moved[:10] += 5.0                                  # inside the transition: allowed
    assert FF.geometry_problems(moved, pos, trans) == []
    moved[50] += 1.0                                   # outside: refused
    assert FF.geometry_problems(moved, pos, trans)
    assert FF.geometry_problems(pos[:-1], pos, trans)
    n = _normals(100)
    assert FF.normals_problems(n, n, trans) == []
    q = np.round(n * 2) / 2
    q[np.linalg.norm(q, axis=1) == 0] = (1, 0, 0)
    assert FF.normals_problems(q, n, trans)
    uv = rng.random((100, 2))
    uv2 = uv.copy()
    uv2[3] += 0.5
    assert FF.uv_problems(uv2, uv, trans) == []
    uv2[60] += 0.5
    assert FF.uv_problems(uv2, uv, trans)
    mid = np.zeros(100, int)
    m2 = mid.copy()
    m2[5] = 2
    assert FF.material_problems(m2, mid, trans) == []
    m2[70] = 2
    assert FF.material_problems(m2, mid, trans)
    src = ["Relay_Body", "Relay_LeftEye", "Relay_RightEye"]
    assert FF.inventory_problems(src, src) == []
    assert any("Relay_LeftEye" in p for p in FF.inventory_problems(["Relay_Body", "Relay_RightEye"], src))
    assert any("duplicate" in p for p in FF.inventory_problems(src + ["Relay_Body"], src))
    assert any("unexpected" in p for p in FF.inventory_problems(src + ["Extra"], src))


# ------------------------------------------------------------------ mask-level eye checks (synthetic eye)

def _eye(thick_px=12, lower_dark=False, closed_taper=True, h=160, w=300):
    """White aperture ellipse, a dark band above its upper edge, optional black lower-lid outline; skin elsewhere."""
    yy, xx = np.mgrid[0:h, 0:w]
    ap = ((xx - w / 2) / 90.0) ** 2 + ((yy - 90) / 22.0) ** 2 <= 1
    rgb = np.full((h, w, 3), (200, 150, 120), float)
    rgb[ap] = (240, 240, 240)
    for c in np.flatnonzero(ap.any(0)):
        top = np.flatnonzero(ap[:, c])[0]
        rgb[max(top - thick_px, 0):top, c] = (10, 10, 10)
        if lower_dark:
            bot = np.flatnonzero(ap[:, c])[-1]
            rgb[bot + 4:bot + 12, c] = (10, 10, 10)
    closed = np.full((h, w, 3), (200, 150, 120), float)
    for c in np.flatnonzero(ap.any(0)):
        closed[88:94, c] = (10, 10, 10)
    return rgb, ap, closed


def test_upper_band_and_lower_lid_masks_distinguish_thick_band_and_black_outline():
    rgb, ap, closed = _eye()
    ub = LC.upper_band_mask(rgb, ap, 0.1, 0.5)
    assert ub.sum() > 0 and not (ub & ap).any()
    assert LC.lower_lid_mask(rgb, ap, 0.1, 0.5).sum() == 0
    rgb2, ap2, _ = _eye(lower_dark=True)
    assert LC.lower_lid_mask(rgb2, ap2, 0.1, 0.5).sum() > 0
    thin = LC.upper_band_mask(_eye(thick_px=4)[0], ap, 0.1, 0.5)
    cmp_ok = FF.contour_comparison(LC.upper_band_mask(_eye()[0], ap, 0.1, 0.5), ub)
    cmp_thin = FF.contour_comparison(thin, ub)
    assert cmp_ok["iou"] == 1.0 and cmp_thin["area_ratio"] < 0.5 and cmp_thin["iou"] < 0.5


def test_mask_set_and_evidence_refuse_to_invent_missing_masks():
    rgb, ap, closed = _eye()
    ms = LC.mask_set(rgb, ap, closed, 0.1, 0.5, "left")
    assert set(FF.REQUIRED_EYE_MASK_EVIDENCE) <= set(ms)
    assert ms["inner_canthus_mask"].sum() > 0 and not (ms["inner_canthus_mask"] & ms["outer_canthus_mask"]).any()
    ev = LC.mask_evidence(ms, ms)
    assert set(ev) == set(FF.REQUIRED_EYE_MASK_EVIDENCE) and all(r["iou"] == 1.0 for r in ev.values())
    partial = {k: v for k, v in ms.items() if k != "blink100_mask"}
    assert "blink100_mask" not in LC.mask_evidence(partial, ms)


def test_seam_profile_difference_flags_a_blunt_stripe():
    src = np.array([0.4, 1.0, 1.6, 1.8, 1.8, 1.8, 1.6, 1.0, 0.4, 0.2, 0.2], float)
    assert LC.seam_profile_difference(src, src)["max_abs_mm"] == 0.0
    blunt = np.full_like(src, 1.8)
    assert LC.seam_profile_difference(blunt, src)["max_abs_mm"] > 1.0
    with pytest.raises(ValueError):
        LC.seam_profile_difference(src[:3], src)



# =====================================================================================================================================================================
# GAP-5 measurement core (SYNTHETIC controls only; nothing here is Relay appearance evidence)
# =====================================================================================================================================================================
import hashlib  # noqa: E402
import shutil  # noqa: E402

from factory.qa import face_records as FR  # noqa: E402
from tests.unit.qa import fidelity_fixtures as X  # noqa: E402

PROD_CONTRACT = ROOT / "contracts/identity/visual/relay.json"


@pytest.fixture
def env(tmp_path):
    return X.build_env(tmp_path)


def _reader_problems(env, result, monkeypatch):
    """Run the EXISTING reader on a receipt built from the tool's evidence.  Operation-record binding is the registry's business and is stubbed; everything numeric is real."""
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v1"})
    monkeypatch.setattr(FR, "operation_record_problems", lambda *a, **k: (None, []))
    doc = {"schema": "face-fidelity-receipt/2", "product": "relay", "lineage": "relay-v1", "candidate": result["candidate"], "source": result["source"],
           "capture_manifest": result["capture_manifest"], "camera_set_sha256": result["camera_set_sha256"], "thresholds": result["thresholds"],
           "thresholds_sha256": result["thresholds_sha256"], "threshold_class": result["threshold_class"], "evidence": result["evidence"],
           "operation": {"stage": FR.FIDELITY_STAGE, "plan_id": "p", "writer_id": "w", "operation_id": "o"}, "operation_record": {"path": "x", "sha256": "0" * 64},
           "synthetic_control": False}
    p = env["root"] / "receipt.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return FR.fidelity_receipt_problems(env["root"], "relay", p)[2]


def _meas(result):
    return {c["name"]: c["measurements"] for c in result["evidence"]["cameras"]}


# ------------------------------------------------------------------ rasteriser units
def _tri_mesh(tri, mat=0):
    p = np.asarray(tri, float)
    return {"positions": p, "faces": np.arange(len(p)).reshape(-1, 3), "normals": np.tile([0.0, 0.0, 1.0], (len(p), 1)), "uv": None,
            "face_material": np.full(len(p) // 3, mat, np.int32), "material_names": ["m"], "node_names": []}


_ORTHO = {"name": "t", "projection": "orthographic", "position": [0, 0, 5], "target": [0, 0, 0], "up": [0, 1, 0], "ortho_scale": 8.0, "resolution": [32, 32], "length_scale": 1.0}


def test_rasteriser_covers_the_expected_area_and_nearest_fragment_wins():
    big = [(-3, -3, 0), (3, -3, 0), (0, 3, 0)]                                  # area 18 world units = 18 * (32/8)^2 = 288 px
    near = [(-1, -1, 1), (1, -1, 1), (0, 1, 1)]                                 # in front (closer to the camera at z=5), area 2 -> 32 px
    r = FF.rasterize(_tri_mesh(big + near), _ORTHO)
    cov = ~np.isnan(r["depth"])
    assert abs(int(cov.sum()) - 288) <= 20
    assert np.nanmin(r["depth"]) == pytest.approx(4.0) and np.nanmax(r["depth"]) == pytest.approx(5.0)
    assert (r["tri"][~np.isnan(r["depth"]) & (r["depth"] < 4.5)] == 1).all()


def test_rasteriser_is_independent_of_chunking_and_deterministic():
    p, f, n = X.uv_sphere(24, 48)
    mesh = {"positions": p, "faces": f, "normals": n, "uv": None, "face_material": np.zeros(len(f), np.int32), "material_names": ["m"], "node_names": []}
    cam = dict(_ORTHO, ortho_scale=2.4, resolution=[64, 64])
    a, b, c = FF.rasterize(mesh, cam), FF.rasterize(mesh, cam, budget=40), FF.rasterize(mesh, cam)
    for k in ("depth", "tri", "normal", "material"):
        assert np.array_equal(a[k], b[k], equal_nan=True) and np.array_equal(a[k], c[k], equal_nan=True)
    assert np.nanmin(a["depth"]) == pytest.approx(4.0, abs=0.01)                  # sphere front at z=1, camera at z=5


def test_perspective_depth_is_view_axis_distance_and_near_clipping_is_counted():
    persp = {"name": "p", "projection": "perspective", "fov_y_deg": 40.0, "near": 0.1, "position": [0, 0, 5], "target": [0, 0, 0], "up": [0, 1, 0], "resolution": [32, 32],
             "length_scale": 1.0}
    r = FF.rasterize(_tri_mesh([(-2, -2, 1), (2, -2, 1), (0, 2, 3)]), persp)
    assert r["clipped_triangles"] == 0 and np.nanmin(r["depth"]) >= 2.0 - 1e-6 and np.nanmax(r["depth"]) <= 4.0 + 1e-6
    assert FF.rasterize(_tri_mesh([(-2, -2, 6), (2, -2, 6), (0, 2, 3)]), persp)["clipped_triangles"] == 1


def test_capture_container_bytes_depend_only_on_content(tmp_path):
    arr = {"depth": np.arange(12, dtype=np.float32).reshape(3, 4), "material": np.arange(12, dtype=np.int32).reshape(3, 4)}
    s1 = FF.write_fcap(tmp_path / "a.fcap", arr, {"k": 1})
    s2 = FF.write_fcap(tmp_path / "b.fcap", dict(reversed(list(arr.items()))), {"k": 1})
    assert s1 == s2 and np.array_equal(FF.read_fcap(tmp_path / "a.fcap")[0]["depth"], arr["depth"])


# ------------------------------------------------------------------ the measurement: controls
def test_positive_control_candidate_equals_source_measures_zero_and_the_reader_passes_it(env, monkeypatch):
    r = X.measure(env)
    assert r["state"] == "MEASURED" and "ok" not in r and "passed" not in r
    for name, m in _meas(r).items():
        assert m["silhouette_mismatch"] == 0.0 and m["depth_p95_norm"] == 0.0 and m["material_mismatch"] == 0.0, name
        assert m["normal_p99_deg"] < 0.01, name
        assert all(isinstance(v, float) and not isinstance(v, bool) for v in m.values())
    assert r["evidence"]["normal_continuity"]["p99_deg"] == 0.0 and r["evidence"]["material_continuity"]["mismatch_fraction"] == 0.0
    assert _reader_problems(env, r, monkeypatch) == []


def test_must_fail__a_perturbed_candidate_measures_strictly_worse_and_the_existing_reader_rejects_it(env, tmp_path, monkeypatch):
    good = X.measure(env)
    bad_env = X.build_env(tmp_path / "bad", candidate=X.candidate_parts(flatten=0.9, swap_iris=True))
    bad = X.measure(bad_env)
    g, b = _meas(good), _meas(bad)
    for cam in g:
        for k in X.FF.VIEW_METRICS:
            assert b[cam][k] >= g[cam][k], (cam, k)
    assert all(b[c]["depth_p95_norm"] > g[c]["depth_p95_norm"] for c in g)
    # the swapped iris lies INSIDE the permitted transition mask, so (since the geometry / material population excludes the mask, exactly like the appearance population) it is not a
    # geometry or material violation by itself; the flattening and silhouette change outside the mask are
    assert all(b[c]["material_mismatch"] == 0.0 for c in g) and any(b[c]["silhouette_mismatch"] > 0 for c in g)
    assert _reader_problems(bad_env, bad, monkeypatch)
    probs = _reader_problems(bad_env, bad, monkeypatch)
    assert any("exceeds the frozen limit" in m and "depth_p95_norm" in m for m in probs)
    assert any("silhouette_mismatch" in m for m in probs)


def test_must_fail__a_bump_is_measured_not_explained_away(tmp_path, monkeypatch):
    e = X.build_env(tmp_path / "bump", candidate=X.candidate_parts(bump=0.15))
    r = X.measure(e)
    assert _reader_problems(e, r, monkeypatch)


def test_protruding_eyes_are_a_rim_gate_matter_not_a_skin_continuity_matter(tmp_path):
    """Continuity definition v2 compares SKIN to skin: eye spheres floating off the head cover ~1 percent of a view, which no 95th-percentile view key sees and which no skin pair touches.
    The exposed-cap / outward-orientation rim gates (factory.qa.face_rim_gates) own that failure; this records that the view keys alone do NOT claim it."""
    e = X.build_env(tmp_path / "eyes_out", candidate=X.candidate_parts(eyes=False))
    cams = X.measure(e)["evidence"]["cameras"]
    assert max(c["measurements"]["depth_p95_norm"] for c in cams) == 0.0 and max(c["measurements"]["silhouette_mismatch"] for c in cams) < 0.02


def test_determinism_same_inputs_give_identical_evidence_and_capture_bytes(env):
    a = X.measure(env)
    c1 = {p.name: p.read_bytes() for p in env["out"].glob("*.fcap")}
    b = X.measure(env)
    assert a["evidence_sha256"] == b["evidence_sha256"] and a["numbers_sha256"] == b["numbers_sha256"] and a["evidence"] == b["evidence"]
    assert c1 == {p.name: p.read_bytes() for p in env["out"].glob("*.fcap")}
    e2 = X.build_env(env["root"].parent / "second")                               # a different scratch repo, same content -> the same numbers
    assert X.measure(e2)["numbers_sha256"] == a["numbers_sha256"]


# ------------------------------------------------------------------ the measurement: honest refusals
def test_must_fail__the_draft_unmeasured_contract_is_refused(env):
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED"):
        X.measure(env, contract_path=PROD_CONTRACT)                              # the real, committed DRAFT_UNMEASURED contract
    e = X.build_env(env["root"].parent / "draft", operational=False)
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED"):
        X.measure(e)


def test_must_fail__the_reviewed_interface_is_refused_as_a_reference(env):
    with pytest.raises(FF.FidelityRefused, match="INTERFACE"):
        X.measure(env, source_path=env["root"] / "builds/_work/iface/interface.glb")
    doc = json.loads(env["contract"].read_text("utf-8"))
    doc["source"]["sha256"] = X.IFACE                                           # a contract that names the interface as its source
    env["contract"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="INTERFACE"):
        X.measure(env, source_path=env["root"] / "builds/_work/iface/interface.glb")
    with pytest.raises(FF.FidelityRefused, match="interface hash"):
        X.measure(env)                                                           # the real source file, but the contract's declared source is an interface hash


def test_must_fail__an_interface_cannot_be_the_candidate_either(env):
    with pytest.raises(FF.FidelityRefused, match="interface"):
        X.measure(env, candidate_path=env["root"] / "builds/_work/iface/interface.glb")


def test_must_fail__a_region_packet_candidate_is_refused(env):
    marker = {"schema": "region-packet/1", "packet_kind": "REGION_ONLY", "authored_sides": ["right"], "result_kind": "FOCUSED_DIAGNOSTIC_PASS", "certifiable": False}
    X.write_glb(env["candidate"], X.candidate_parts(), marker=marker)
    with pytest.raises(FF.FidelityRefused, match="region_packet"):
        X.measure(env)


@pytest.mark.parametrize("nodes", [("Relay_Body",), ("Relay_Body", "Relay_RightEye"), ("Relay_LeftEye", "Relay_RightEye")])
def test_must_fail__an_incomplete_face_inventory_is_refused(env, nodes):
    X.write_glb(env["candidate"], X.candidate_parts(nodes=nodes) if "Relay_Body" in nodes else X.candidate_parts(nodes=nodes)[1:])
    with pytest.raises(FF.FidelityRefused, match="not a complete face"):
        X.measure(env)


def test_must_fail__changed_frozen_thresholds_are_refused(env):
    doc = json.loads(env["contract"].read_text("utf-8"))
    doc["threshold_classes"]["source_copy_integrity"]["thresholds"]["matched_view_max"]["depth_p95_norm"] = 0.5     # loosened after the captures were frozen and before measuring
    env["contract"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="frozen"):
        X.measure(env)
    e = X.build_env(env["root"].parent / "unfrozen", freeze_thresholds=False)
    with pytest.raises(FF.FidelityRefused, match="never frozen|frozen"):
        X.measure(e)


def test_must_fail__changed_cameras_are_refused(env):
    man = json.loads(env["manifest"].read_text("utf-8"))
    man["cameras"][0]["ortho_scale"] = 2.0                                       # moved after the source captures were frozen
    env["manifest"].write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="camera set changed"):
        X.measure(env)
    e = X.build_env(env["root"].parent / "contract-cams")
    doc = json.loads(e["contract"].read_text("utf-8"))
    doc["cameras"]["definitions"][0]["ortho_scale"] = 3.0
    e["contract"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="camera definitions"):
        X.measure(e)
    e = X.build_env(env["root"].parent / "contract-names")
    doc = json.loads(e["contract"].read_text("utf-8"))
    doc["cameras"]["names"].append("eye_close_up_left")
    e["contract"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="does not cover"):
        X.measure(e)


def test_must_fail__a_missing_or_unbound_capture_manifest_is_refused(env):
    with pytest.raises(FF.FidelityRefused, match="manifest is missing"):
        X.measure(env, capture_manifest_path=env["root"] / "nope/manifest.json")
    man = json.loads(env["manifest"].read_text("utf-8"))
    man["source"]["sha256_end"] = "1" * 64
    env["manifest"].write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="not bound to the approved source"):
        X.measure(env)


def test_must_fail__an_incomplete_manifest_or_tampered_capture_is_refused(env, tmp_path):
    cap = env["manifest"].parent
    man = json.loads(env["manifest"].read_text("utf-8"))
    keep = dict(man)
    man["images"] = [i for i in man["images"] if i["camera"] != "profile_right"]
    env["manifest"].write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="no hash-bound source capture"):
        X.measure(env)
    man = dict(keep, masks=[m for m in keep["masks"] if m["camera"] != "front"])
    env["manifest"].write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="no transition mask"):
        X.measure(env)
    env["manifest"].write_text(json.dumps(keep), encoding="utf-8")
    (cap / "front.src.fcap").write_bytes((cap / "front.src.fcap").read_bytes() + b"x")
    with pytest.raises(FF.FidelityRefused, match="bytes changed"):
        X.measure(env)


def test_must_fail__changed_source_bytes_are_refused(env):
    env["source"].write_bytes(env["source"].read_bytes() + b"\0\0\0\0")
    with pytest.raises(FF.FidelityRefused, match="source bytes changed|not the source"):
        X.measure(env)


def test_must_fail__no_transition_boundary_pixels_means_continuity_is_unmeasured(tmp_path):
    e = X.build_env(tmp_path / "nomask", masks=True)
    cap = e["manifest"].parent
    man = json.loads(e["manifest"].read_text("utf-8"))
    for m in man["masks"]:                                                       # replace every mask with an empty one, properly hashed (the lane would have to lie to do this)
        m["sha256"] = FF.write_fcap(cap / m["file"], {"mask": np.zeros((X.RES, X.RES), np.uint8)}, {"role": "transition_mask", "camera": m["camera"]})
    e["manifest"].write_text(json.dumps(man), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="continuity UNMEASURED"):
        X.measure(e)


def test_must_fail__outputs_outside_the_repository_cannot_be_referenced(env, tmp_path):
    with pytest.raises(FF.FidelityRefused, match="not inside the repository root"):
        X.measure(env, out_dir=tmp_path.parent / "elsewhere-out")


def test_the_output_carries_no_verdict_boolean_anywhere(env):
    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                yield from walk(v)
        elif isinstance(o, list):
            for v in o:
                yield from walk(v)
        else:
            yield o
    r = X.measure(env)
    assert not [v for v in walk(r) if isinstance(v, bool)]
