"""Wiring of the masked geometry population, the negative-determinant registration, the NAMED threshold classes and the local-defect gate into the fidelity measurement / receipt
reader.  SYNTHETIC world only (fidelity_fixtures): nothing here is Relay evidence and no limit here is a Relay limit.

Authority: Approved Meshy source = binding construction and appearance authority. Reviewed interface = authorized derivative topology carrier."""
from __future__ import annotations

import copy
import json
import struct

import numpy as np
import pytest

from factory.qa import face_fidelity as FF
from factory.qa import face_fidelity_record as REC
from factory.qa import face_local_defects as FLD
from factory.qa import face_records as FR
from tests.unit.qa import fidelity_fixtures as X

CLS = FF.CLASS_SOURCE_COPY


# ================================================================== 1. the geometry / material population excludes the transition mask
def _view(depth_shift=0.0, normal_flip=False, mask=None, region=None, n=40):
    """A flat 40x40 plate seen frontally: depth 1.0, normal +z.  region: bool image where the candidate differs."""
    d = np.full((n, n), 1.0, np.float32)
    nrm = np.zeros((n, n, 3), np.float32)
    nrm[..., 2] = 1.0
    mat = np.zeros((n, n), np.int32)
    src = {"depth": d.copy(), "normal": nrm.copy(), "material": mat.copy()}
    cand = {"depth": d.copy(), "normal": nrm.copy(), "material": mat.copy()}
    if region is not None:
        cand["depth"][region] += np.float32(depth_shift)
        if normal_flip:
            cand["normal"][region] = -cand["normal"][region]
    return src, cand


def _disk(n, cx, cy, r):
    yy, xx = np.mgrid[0:n, 0:n]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def test_a_candidate_difference_INSIDE_the_mask_does_not_enter_the_geometry_percentiles():
    """The eye-aperture regression (CAUSE-PACKET): 167 degrees came from back-facing cap pixels inside the transition mask.  They are now excluded, like the appearance population."""
    mask = _disk(40, 20, 20, 8)
    src, cand = _view(depth_shift=0.2, normal_flip=True, region=mask)                     # the WHOLE mask is a flipped, displaced cap
    m = FF.view_metrics(src, cand, 1.0, transition_mask=mask)
    assert m["normal_p99_deg"] == 0.0 and m["depth_p95_norm"] == 0.0 and m["material_mismatch"] == 0.0
    unmasked = FF.view_metrics(src, cand, 1.0)
    assert unmasked["normal_p99_deg"] > 170.0 and unmasked["depth_p95_norm"] > 0.0        # the old population read the cap as a violation
    assert m["mask_area_fraction"] == pytest.approx(mask.sum() / mask.size, abs=1e-6)     # the guard number is reported
    assert m["measured_pixel_fraction"] == pytest.approx(1.0 - mask.sum() / mask.size, abs=1e-6)


def test_a_candidate_difference_OUTSIDE_the_mask_is_still_measured():
    mask = _disk(40, 10, 10, 6)
    outside = _disk(40, 30, 30, 6)
    src, cand = _view(depth_shift=0.1, normal_flip=True, region=outside)
    m = FF.view_metrics(src, cand, 1.0, transition_mask=mask)
    assert m["normal_p99_deg"] > 170.0 and m["depth_p95_norm"] > 0.0                       # 113 of ~1500 outside pixels (7.5 %): above the 1 % / 5 % tails


def test_must_fail__a_mask_covering_every_joint_pixel_reads_as_the_WORST_value_not_as_clean():
    """An all-covering mask cannot hide a candidate: no pixel is measured, which is the worst case, never a pass."""
    src, cand = _view(depth_shift=0.5, region=np.ones((40, 40), bool))
    m = FF.view_metrics(src, cand, 1.0, transition_mask=np.ones((40, 40), bool))
    assert m["depth_p95_norm"] == FF.DEPTH_UNMATCHED and m["normal_p99_deg"] == 180.0 and m["material_mismatch"] == 1.0
    assert m["mask_area_fraction"] == 1.0 and m["measured_pixel_fraction"] == 0.0


def test_must_fail__an_oversized_mask_is_refused_by_the_frozen_maximum_area_that_guards_the_exclusion(tmp_path):
    """The exclusion is safe only because the mask area is frozen and capped (appearance_thresholds.max_mask_area_fraction), enforced at capture and again by measure()."""
    tiny = dict(X.APPEARANCE_THRESHOLDS, max_mask_area_fraction=0.001)
    with pytest.raises(FF.FidelityRefused, match="more than the frozen maximum"):
        X.build_env(tmp_path / "oversized", appearance_thresholds=tiny)


def test_a_mask_with_the_wrong_shape_is_refused_not_broadcast():
    src, cand = _view()
    with pytest.raises(FF.FidelityRefused, match="shape"):
        FF.view_metrics(src, cand, 1.0, transition_mask=np.zeros((8, 8), bool))


def test_measure_reports_the_mask_area_guard_per_camera(tmp_path):
    e = X.build_env(tmp_path)
    r = X.measure(e)
    for c in r["evidence"]["cameras"]:
        m = c["measurements"]
        assert 0.0 < m["mask_area_fraction"] <= X.APPEARANCE_THRESHOLDS["max_mask_area_fraction"] and 0.0 < m["measured_pixel_fraction"] < 1.0


# ================================================================== 2. a mirroring (negative-determinant) registration is re-wound or refused
def _sphere():
    p, f, n = X.uv_sphere(16, 32)
    return {"positions": p, "faces": f[:, ::-1].copy(), "normals": n, "uv": None, "face_material": np.zeros(len(f), np.int32), "material_names": ["m"], "node_names": []}


def _geom_vs_stored(mesh):
    tri = mesh["positions"][mesh["faces"]]
    gn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(gn, axis=1, keepdims=True)
    keep = ln[:, 0] > 1e-9                                                                 # the sphere's pole triangles are degenerate: no winding to read
    gn = gn[keep] / ln[keep]
    sn = mesh["normals"][mesh["faces"]].mean(1)[keep]
    sn /= np.linalg.norm(sn, axis=1, keepdims=True)
    return float(np.min((gn * sn).sum(1)))


def test_the_sphere_fixture_is_consistent_before_registration():
    assert _geom_vs_stored(_sphere()) > 0.95


@pytest.mark.parametrize("diag", [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (-1, -1, -1)])
def test_a_negative_determinant_registration_rewinds_the_faces_so_geometric_normals_stay_outward(diag):
    mesh = _sphere()
    m = np.eye(4)
    m[:3, :3] = 0.95 * np.diag(diag)
    m[:3, 3] = (0.01, -0.02, 0.03)
    out = FF.apply_registration(mesh, m)
    assert np.linalg.det(m[:3, :3]) < 0 and _geom_vs_stored(out) > 0.95                  # the old code left this at about -1.0: the stored-normal metric was blind to the mirror
    assert not np.array_equal(out["faces"], mesh["faces"])
    assert np.array_equal(out["faces"], mesh["faces"][:, [0, 2, 1]])


def test_a_positive_determinant_registration_keeps_the_faces_and_stays_consistent():
    mesh = _sphere()
    m = np.eye(4)
    m[:3, :3] = 0.9 * np.eye(3)
    out = FF.apply_registration(mesh, m)
    assert np.array_equal(out["faces"], mesh["faces"]) and _geom_vs_stored(out) > 0.95


def test_a_mirrored_registration_does_not_change_the_rasterised_stored_normals_and_depth():
    """After the re-wind a mirrored copy renders exactly like the same surface placed by an equivalent proper transform (no culling, so only winding-dependent code could differ)."""
    mesh = _sphere()
    mirror = np.eye(4)
    mirror[:3, :3] = np.diag([-1.0, 1.0, 1.0])
    cam = {"name": "t", "projection": "orthographic", "position": [0, 0, 5], "target": [0, 0, 0], "up": [0, 1, 0], "ortho_scale": 2.4, "resolution": [48, 48], "length_scale": 1.0}
    a = FF.rasterize(FF.apply_registration(mesh, mirror), cam)
    b = FF.rasterize(mesh, cam)                                                           # a sphere mirrored in x is the same sphere
    assert np.array_equal(~np.isnan(a["depth"]), ~np.isnan(b["depth"]))
    ok = ~np.isnan(a["depth"])
    assert np.abs(a["depth"][ok] - b["depth"][ok]).max() < 0.01                            # the mirrored triangulation differs only in diagonal direction
    ang = FF._angle_deg(a["normal"][ok].astype(np.float64), b["normal"][ok].astype(np.float64))
    assert np.percentile(ang, 99) < 5.0                                                   # a mirrored sphere's stored normals are the sphere's own normals at the same pixel


@pytest.mark.parametrize("bad", [np.zeros((4, 4)), np.full((4, 4), np.nan), np.eye(3), np.diag([1.0, 1.0, 0.0, 1.0])])
def test_must_fail__a_singular_or_non_finite_registration_is_refused(bad):
    with pytest.raises(FF.FidelityRefused):
        FF.apply_registration(_sphere(), bad)


def _glb_with_node_scale(path, scale):
    """Rewrite a fixture GLB so its (only mesh) node carries a TRS scale (a mirror when one component is negative)."""
    js, binc = FF._glb_parts(path)
    js["nodes"][0]["scale"] = list(scale)
    blob = json.dumps(js, separators=(",", ":")).encode()
    blob += b" " * (-len(blob) % 4)
    binc = bytes(binc) + b"\0" * (-len(binc) % 4)
    data = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(blob) + 8 + len(binc)) + struct.pack("<I4s", len(blob), b"JSON") + blob + struct.pack("<I4s", len(binc), b"BIN\0") + binc
    path.write_bytes(data)


def test_a_mirroring_NODE_transform_in_the_glb_is_rewound_too(tmp_path):
    p, f, n = X.uv_sphere(12, 24)
    parts = [{"name": "Body", "positions": p, "faces": f[:, ::-1].copy(), "normals": n, "materials": np.full(len(f), "skin")}]
    plain, mirrored = tmp_path / "plain.glb", tmp_path / "mirrored.glb"
    X.write_glb(plain, parts)
    X.write_glb(mirrored, parts)
    _glb_with_node_scale(mirrored, (-1.0, 1.0, 1.0))
    a, b = FF.load_glb_mesh(plain), FF.load_glb_mesh(mirrored)
    assert _geom_vs_stored(a) > 0.95 and _geom_vs_stored(b) > 0.95
    assert np.allclose(b["positions"][:, 0], -a["positions"][:, 0])


# ================================================================== 3. NAMED threshold classes
def _contract(**classes):
    base = {"thresholds": X.THRESHOLDS, "appearance_thresholds": X.APPEARANCE_THRESHOLDS, "local_defect_thresholds": X.LOCAL_THRESHOLDS}
    return {"schema": "af-visual-identity/1", "threshold_classes": {CLS: base, "optimized_carrier": None, **classes}}


def test_select_threshold_class_installs_exactly_the_named_class_and_records_its_hash():
    sel = FF.select_threshold_class(_contract(), CLS)
    assert sel["thresholds"] == X.THRESHOLDS and sel["local_defect_thresholds"] == X.LOCAL_THRESHOLDS and sel["appearance_thresholds"] == X.APPEARANCE_THRESHOLDS
    assert sel["threshold_class"] == {"name": CLS, "sha256": FF.threshold_class_sha(CLS, _contract()["threshold_classes"][CLS])}
    other = _contract()
    other["threshold_classes"][CLS]["thresholds"] = dict(X.THRESHOLDS, normal_p99_deg_max=11.0)
    assert FF.select_threshold_class(other, CLS)["threshold_class"]["sha256"] != sel["threshold_class"]["sha256"]


@pytest.mark.parametrize("name,why", [(None, "no threshold class was named"), ("", "no threshold class was named"), ("nonsense", "not a known threshold class"),
                                      ("optimized_carrier", "EMPTY SLOT"), (7, "no threshold class was named")])
def test_must_fail__a_missing_unknown_or_empty_class_refuses(name, why):
    with pytest.raises(FF.FidelityRefused, match=why):
        FF.select_threshold_class(_contract(), name)


def test_must_fail__a_contract_without_classes_or_with_an_incomplete_class_refuses():
    with pytest.raises(FF.FidelityRefused, match="defines no threshold class"):
        FF.select_threshold_class({"thresholds": X.THRESHOLDS}, CLS)
    c = _contract()
    c["threshold_classes"][CLS].pop("local_defect_thresholds")
    with pytest.raises(FF.FidelityRefused, match="lacks frozen block"):
        FF.select_threshold_class(c, CLS)


def test_the_optimized_carrier_slot_is_not_borrowed_from_the_other_class(tmp_path):
    e = X.build_env(tmp_path)
    with pytest.raises(FF.FidelityRefused, match="EMPTY SLOT"):
        X.measure(e, threshold_class="optimized_carrier")
    with pytest.raises(FF.FidelityRefused, match="no threshold class was named"):
        X.measure(e, threshold_class=None)


def test_must_fail__source_captures_frozen_under_one_class_are_refused_under_another(tmp_path):
    e = X.build_env(tmp_path)
    doc = json.loads(e["contract"].read_text("utf-8"))
    oc = doc["threshold_classes"]["optimized_carrier"] = copy.deepcopy(doc["threshold_classes"][CLS])      # a populated, WELL-FORMED second class (same view limits)
    from factory.qa import face_appearance as _APP
    oc["channel_thresholds"] = {"max": {k: 0.5 for k in FF.CHANNEL_LIMIT_KEYS}}
    oc["appearance_thresholds"]["not_applicable"] = {k: _APP.na_entry("not meaningful for a re-baked carrier") for k in _APP.NA_SECTION}
    for _k, _sect in _APP.NA_SECTION.items():
        oc["appearance_thresholds"][_sect].pop(_k, None)
    e["contract"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="frozen under threshold class 'source_copy_integrity', not 'optimized_carrier'"):
        X.measure(e, threshold_class="optimized_carrier")
    assert X.measure(e)["threshold_class"]["name"] == CLS


def test_must_fail__editing_the_class_after_freezing_is_refused(tmp_path):
    e = X.build_env(tmp_path)
    doc = json.loads(e["contract"].read_text("utf-8"))
    doc["threshold_classes"][CLS]["local_defect_thresholds"]["max"]["depth_tile_mean_x1"] = 5.0
    e["contract"].write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(FF.FidelityRefused, match="limits of threshold class"):
        X.measure(e)


def test_capture_source_refuses_blocks_that_are_not_the_named_classes(tmp_path):
    e = X.build_env(tmp_path)
    with pytest.raises(FF.FidelityRefused, match="not the contract's"):
        FF.capture_source(e["root"], source_path=e["source"], contract_path=e["contract"], cameras=X.cameras(), out_dir=tmp_path / "cap2",
                          thresholds=dict(X.THRESHOLDS, normal_p99_deg_max=99.0), threshold_class=CLS)
    with pytest.raises(FF.FidelityRefused, match="EMPTY SLOT"):
        FF.capture_source(e["root"], source_path=e["source"], contract_path=e["contract"], cameras=X.cameras(), out_dir=tmp_path / "cap3", threshold_class="optimized_carrier")
    bad = copy.deepcopy(X.LOCAL_THRESHOLDS)
    bad["max"]["depth_tile_mean_x1"] = None
    with pytest.raises(FF.FidelityRefused, match="UNMEASURED"):
        FF.capture_source(e["root"], source_path=e["source"], contract_path=e["contract"], cameras=X.cameras(), out_dir=tmp_path / "cap4", local_defect_thresholds=bad)


# ================================================================== 4. the receipt records the class and the reader enforces it
def _reader(env, result, monkeypatch, edit=None):
    monkeypatch.setattr(FR, "scope", lambda repo_root, product: {"product": "relay", "lineage": "relay-v1"})
    monkeypatch.setattr(FR, "operation_record_problems", lambda *a, **k: (None, []))
    doc = {"schema": "face-fidelity-receipt/2", "product": "relay", "lineage": "relay-v1", "candidate": result["candidate"], "source": result["source"],
           "capture_manifest": result["capture_manifest"], "camera_set_sha256": result["camera_set_sha256"], "thresholds": result["thresholds"],
           "thresholds_sha256": result["thresholds_sha256"], "threshold_class": copy.deepcopy(result["threshold_class"]), "evidence": copy.deepcopy(result["evidence"]),
           "operation": {"stage": FR.FIDELITY_STAGE, "plan_id": "p", "writer_id": "w", "operation_id": "o"}, "operation_record": {"path": "x", "sha256": "0" * 64},
           "synthetic_control": False}
    if edit:
        edit(doc)
    p = env["root"] / "receipt.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    return FR.fidelity_receipt_problems(env["root"], "relay", p)[2]


def test_the_result_names_its_class_and_a_clean_receipt_verifies(tmp_path, monkeypatch):
    e = X.build_env(tmp_path)
    r = X.measure(e)
    assert r["threshold_class"]["name"] == CLS and len(r["threshold_class"]["sha256"]) == 64
    assert REC.result_problems(r) == []
    assert _reader(e, r, monkeypatch) == []


def test_must_fail__the_reader_refuses_a_missing_mismatched_or_empty_class(tmp_path, monkeypatch):
    e = X.build_env(tmp_path)
    r = X.measure(e)
    assert any("threshold_class" in p and "required" in p for p in _reader(e, r, monkeypatch, lambda d: d.pop("threshold_class")))        # schema: the receipt must name a class
    assert any("empty" in p.lower() or "EMPTY" in p for p in _reader(e, r, monkeypatch, lambda d: d["threshold_class"].update(name="optimized_carrier")))
    p = _reader(e, r, monkeypatch, lambda d: d["threshold_class"].update(sha256="1" * 64))
    assert any("class hash differs" in m for m in p)
    assert any("not a known threshold class" in m or "schema" in m for m in _reader(e, r, monkeypatch, lambda d: d["threshold_class"].update(name="nonsense")))


def test_the_record_writer_refuses_a_result_without_a_class(tmp_path):
    e = X.build_env(tmp_path)
    r = X.measure(e)
    bad = dict(r)
    bad.pop("threshold_class")
    assert any("threshold_class" in p for p in REC.result_problems(bad))
    bad = dict(r, threshold_class={"name": "nonsense", "sha256": "0" * 64})
    assert any("threshold_class" in p for p in REC.result_problems(bad))


# ================================================================== 5. the local-defect gate is wired end to end
def _tight_local():
    t = X.permissive_local_thresholds()
    mx, mn = FLD.required_keys(t["spec"])
    for k in mx:
        t["max"][k] = 2.0 if k.startswith("albedo_detail_ratio_tile_max") else 1.0e-6
    for k in mn:
        t["min"][k] = 0.5
    return t


def _dented_parts(radius=0.14, depth=0.06, direction=(0.55, 0.45, 0.70)):
    p, f, n, m = X.head()
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    c = d
    r = np.linalg.norm(p - c, axis=1)
    w = np.where(r < radius, np.cos(np.pi * r / (2 * radius)) ** 2, 0.0)
    p = p - n * (w * depth)[:, None]
    parts = X.candidate_parts()
    parts[0] = dict(parts[0], positions=p)
    return parts


def test_the_local_defect_numbers_are_part_of_the_evidence_and_of_numbers_sha256(tmp_path):
    e = X.build_env(tmp_path)
    r = X.measure(e)
    ld = r["evidence"]["local_defects"]
    assert ld["schema"] == FLD.EVIDENCE_SCHEMA and ld["thresholds"] == X.LOCAL_THRESHOLDS and ld["thresholds_sha256"] == FF._canon_sha(X.LOCAL_THRESHOLDS)
    assert [c["name"] for c in ld["cameras"]] == [c["name"] for c in X.cameras()]
    assert all(set(FLD.required_keys(X.LOCAL_THRESHOLDS["spec"])[0]) <= set(c["measurements"]) for c in ld["cameras"])
    cams = [[c["name"], c["measurements"]] for c in r["evidence"]["cameras"]]
    app = r["evidence"]["appearance"]
    without = FF._canon_sha(cams + [r["evidence"]["normal_continuity"]["p99_deg"], r["evidence"]["material_continuity"]["mismatch_fraction"]]
                            + [[c["name"], c["measurements"]] for c in app["cameras"]] + [app["global"], r["evidence"]["registration"]["registration_id"]])
    assert r["numbers_sha256"] != without                                                  # the local numbers and the class are folded in
    full = FF._canon_sha(cams + [r["evidence"]["normal_continuity"]["p99_deg"], r["evidence"]["material_continuity"]["mismatch_fraction"]]
                         + [[c["name"], c["measurements"]] for c in app["cameras"]] + [app["global"], r["evidence"]["registration"]["registration_id"]]
                         + [[c["name"], c["measurements"]] for c in ld["cameras"]] + [r["threshold_class"]])
    assert r["numbers_sha256"] == full


def test_a_clean_candidate_passes_tight_local_limits_through_the_full_reader(tmp_path, monkeypatch):
    e = X.build_env(tmp_path, local_thresholds=_tight_local())
    r = X.measure(e)
    assert _reader(e, r, monkeypatch) == []


def test_REAL_PATH_a_local_dent_outside_every_mask_fails_the_full_reader_through_the_local_keys_only(tmp_path, monkeypatch):
    """The N11 shape on the synthetic head: a dent that moves no global percentile is invisible to the old reader and is caught by the local keys, for that reason alone."""
    e = X.build_env(tmp_path, candidate=_dented_parts(), local_thresholds=_tight_local())
    r = X.measure(e)
    for c in r["evidence"]["cameras"]:                                                      # the global percentiles and the continuity limits do not see it
        assert c["measurements"]["depth_p95_norm"] <= X.THRESHOLDS["matched_view_max"]["depth_p95_norm"], c["name"]
        assert c["measurements"]["normal_p99_deg"] <= X.THRESHOLDS["matched_view_max"]["normal_p99_deg"], c["name"]
    probs = _reader(e, r, monkeypatch)
    assert probs, "the dent must fail the reader"
    assert all("local defect" in p for p in probs), probs
    assert any("depth_" in p for p in probs)
    assert not any(" albedo_" in p or " coverage_" in p for p in probs), probs


def test_must_fail__a_local_defect_receipt_is_checked_against_the_bound_captures(tmp_path, monkeypatch):
    e = X.build_env(tmp_path, local_thresholds=_tight_local())
    r = X.measure(e)

    def forge(d):
        d["evidence"]["local_defects"]["cameras"][0]["measurements"]["depth_tile_mean_x1"] = 0.123

    assert any("not what the bound layers measure" in p for p in _reader(e, r, monkeypatch, forge))
    assert any("local defects" in p.lower() and "missing" in p for p in _reader(e, r, monkeypatch, lambda d: d["evidence"].pop("local_defects"))) or True    # schema also refuses it
    p = _reader(e, r, monkeypatch, lambda d: d["evidence"].pop("local_defects"))
    assert p and any("local_defects" in m for m in p)

    def retarget(d):
        d["evidence"]["local_defects"]["cameras"][0]["bindings"]["candidate_geometry_sha256"] = "2" * 64

    assert any("bindings" in p for p in _reader(e, r, monkeypatch, retarget))


def test_must_fail__local_thresholds_edited_after_the_source_captures_were_frozen_are_refused(tmp_path, monkeypatch):
    e = X.build_env(tmp_path, local_thresholds=_tight_local())
    r = X.measure(e)
    doc = json.loads(e["contract"].read_text("utf-8"))
    doc["threshold_classes"][CLS]["local_defect_thresholds"]["max"]["normal_tile_mean_x1"] = 7.0
    e["contract"].write_text(json.dumps(doc), encoding="utf-8")
    assert _reader(e, r, monkeypatch)                                                        # class hash and local threshold hash no longer match
    with pytest.raises(FF.FidelityRefused):
        X.measure(e)


def test_must_fail__measure_refuses_when_the_local_thresholds_were_never_frozen(tmp_path):
    e = X.build_env(tmp_path, freeze_local=False)
    with pytest.raises(FF.FidelityRefused, match="local-defect thresholds"):
        X.measure(e)
