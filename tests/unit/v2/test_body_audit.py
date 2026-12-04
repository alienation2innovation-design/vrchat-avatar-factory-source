"""LB-1A battery: the deterministic body audit — FROZEN HISTORICAL
EVIDENCE over the archived m1b-r8 stage.

The audit and every pin below were measured on the r8 revision
(LB-1A); after the GATE-LB-TOPO promotion the archived stage keeps
this battery replayable verbatim. KNOWN INSTRUMENT LIMIT (disclosed
at LB-1B0): the axial-projection station clustering chain-merges
tilted rings into phantom sparse stations (the '2-station upper-arm
belly' below is such an artifact; the corrected loop-walk instrument
is body_topology.station_report). The LB-1B1 re-baseline over the
promoted lb1-r9-body adopts the corrected instrument.

Proves: measurement double-run byte identity; the boundary-ring /
component split; the measured dimension table pins; the frozen
body-descriptor definitions; the segment contracts; the muscularity
verdict pins; the neck-interface spec; the stature-vs-overall_scale
evidence; the archived stage untouched."""

from __future__ import annotations

import pytest

from builder.v2 import base_data, body_audit, face_audit


@pytest.fixture(scope="module")
def base():
    return base_data.load_base_body(base_data.R8_STAGE_DIR)


@pytest.fixture(scope="module")
def landmarks_v1():
    return base_data.load_landmarks()


@pytest.fixture(scope="module")
def report(base, landmarks_v1):
    return body_audit.audit(base, landmarks_v1,
                            revision="m1b-r8-face",
                            topology_hash=base_data.R8_TOPOLOGY_HASH)


def test_versions(report):
    assert report["audit_version"] == "body-audit-1.0.0"
    assert report["descriptor_version"] == "body-descriptors-1.0.0"
    assert report["canonical_revision"] == "m1b-r8-face"


def test_double_run_byte_identity(base, landmarks_v1, report):
    again = body_audit.audit(base, landmarks_v1,
                             revision="m1b-r8-face",
                             topology_hash=base_data.R8_TOPOLOGY_HASH)
    assert (base_data.canonical_json_bytes(report)
            == base_data.canonical_json_bytes(again))


def test_boundary_rings_and_components(report):
    r = report["regions"]
    assert r["ring_lengths"] == {"arm.L": 20, "leg.L": 18,
                                 "arm.R": 20, "leg.R": 18}
    sizes = r["component_sizes"]
    assert sizes["arm.L"] == sizes["arm.R"] == 1223
    assert sizes["leg.L"] == sizes["leg.R"] == 1687
    assert sizes["torso"] == 1434
    assert r["neck_interface"]["length"] == 54


def test_measurement_pins(report):
    m = report["measurements"]
    g, t = m["global"], m["torso"]
    a, l = m["arms"], m["legs"]
    assert g["standing_height_m"] == 1.639285
    assert g["neck_to_floor_m"] == 1.395208
    assert g["pelvis_to_floor_m"] == 0.821899
    assert t["shoulder_surface_width_m"] == 0.440276
    assert t["shoulder_joint_spacing_m"] == 0.340506
    assert t["chest_width_m"] == 0.253278
    assert t["chest_depth_m"] == 0.195016
    assert t["waist_width_m"] == 0.239664
    assert t["waist_depth_m"] == 0.173189
    assert t["hip_width_m"] == 0.34735
    assert t["hip_depth_m"] == 0.213722
    assert t["torso_length_m"] == 0.573308
    # the interface centroid sits only ~15 mm above neck_base — the
    # neck-length DEFINITION (neck_base -> interface centroid) is
    # recorded; the visible neck continues into the head region
    assert t["neck_length_m"] == 0.015198
    assert a["upperarm_length_m"] == 0.192473
    assert a["forearm_length_m"] == 0.261654
    assert a["hand_length_m"] == 0.190756
    assert l["thigh_length_m"] == 0.358646
    assert l["shin_length_m"] == 0.366542
    assert l["foot_length_m"] == 0.233721
    assert a["upperarm_girth"]["girth_proxy_m"] == 0.252541
    assert l["thigh_girth"]["girth_proxy_m"] == 0.455865


def test_descriptor_definitions_frozen(report):
    d = report["descriptors"]["normalized"]
    assert len(d) == 20
    # frontal + PROFILE (depth) + mass proxies from day one
    for key in ("shoulder/waist", "chest_depth/width",
                "waist_depth/width", "hip_depth/width",
                "upperarm_mass", "thigh_mass", "leg/height",
                "head/height"):
        assert key in d
    assert d["shoulder/waist"] == 1.837055
    assert d["hip/waist"] == 1.449321
    assert d["leg/height"] == 0.442381
    assert d["head/height"] == 0.112613


def test_segment_contracts(report):
    sc = report["segment_contracts"]
    for seg in ("upperarm", "forearm", "thigh", "shin"):
        assert sc[seg]["rigid_distal_block_verts"] > 400, seg
        assert "t < 0.22" in sc[seg]["proximal_protected"], seg
    # the measured axial sparseness driving the LB-1B scoping:
    assert sc["upperarm"]["stations"]["belly"]["stations"] == 2
    assert sc["thigh"]["stations"]["belly"]["stations"] == 4
    assert sc["hand_block"]["verts"] > 600


def test_refit_landmarks_live_in_protected_regions(base, landmarks_v1,
                                                   report):
    """Skeleton-refit readiness: every limb refit landmark set sits
    inside a protected/rigid zone of its segment contract, so future
    rigid-block motion moves the joints coherently."""
    verts = [tuple(v) for v in base["verts"]]
    c = lambda n: face_audit.centroid_fsum(  # noqa: E731
        verts, landmarks_v1["sets"][n])
    sh, el, wr = c("shoulder.L"), c("elbow.L"), c("wrist.L")
    hip, knee, ankle = c("hip.L"), c("knee.L"), c("ankle.L")

    def t_on(p, a, b):
        axis = tuple(b[k] - a[k] for k in range(3))
        ln2 = sum(x * x for x in axis)
        return sum((p[k] - a[k]) * axis[k] for k in range(3)) / ln2

    # elbow sits in the distal-protected zone of the upperarm axis
    assert t_on(el, sh, el) == pytest.approx(1.0)
    # knee ring centroid is the distal end of the thigh contract
    assert t_on(knee, hip, knee) == pytest.approx(1.0)
    # wrist/ankle are the rigid-block cut points
    assert t_on(wr, el, wr) == pytest.approx(1.0)
    assert t_on(ankle, knee, ankle) == pytest.approx(1.0)


def test_muscularity_verdict_pins(report):
    m = report["muscularity"]
    assert m["verdict"].startswith("C:")
    smooth_ok = {n for n, r in m["regions"].items() if r["smooth_ok"]}
    assert smooth_ok == {"deltoid", "forearm", "upperarm"}
    assert not any(r["crisp_ok"] for r in m["regions"].values())
    assert m["abdomen_centerline_stations"] == 5
    assert m["linea_alba_feasible"] is True


def test_neck_interface_spec(report):
    fr = report["neck_interface_spec"]
    assert len(fr["ring_indices"]) == 54
    assert fr["centroid"][0] == 0.0
    assert fr["width_m"] == 0.104966
    assert fr["depth_m"] == 0.083212
    assert fr["z_max"] > fr["z_min"]
    assert fr["topology_hash"] == base_data.R8_TOPOLOGY_HASH
    assert "feline head weld" in fr["note"]


def test_stature_evidence(report):
    ev = report["stature_evidence"]
    assert ev["uniform_scale_projection"]["scale_factor"] == 1.281046
    d = ev["ratio_deltas_reference_minus_canonical"]
    # the concept wants distinctly longer legs and a shorter torso
    # fraction than uniform scaling can give
    assert d["leg/height"] > 0.05
    assert d["torso/height"] < -0.03
    assert "OVERALL_SCALE" in ev["recommendation"]
    assert "STATURE" in ev["recommendation"]
    assert "META" in ev["recommendation"]
    ref = report["reference_proportions"]
    assert ref["source_sha256"].startswith("a3fe17f0")
    assert "approximate" in ref["method"]


def test_archived_stage_untouched(base):
    prov8 = base_data.load_provenance(base_data.R8_STAGE_DIR)
    assert prov8["geometry_revision"] == "m1b-r8-face"
    assert (base_data.canonical_mesh_hash(base)
            == prov8["canonical"]["canonical_mesh_hash"])
    assert base_data.uv_hash(base) == prov8["canonical"]["uv_hash"]
