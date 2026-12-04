"""M1B-S0 head-audit battery.

Synthetic-mesh cases prove the walkers/measures independently of the
canonical head; canonical pins freeze the values face-audit-1.0.0
measured (any change is a regression or an unauthorized head edit);
double-run byte identity enforces determinism; tampered-landmark cases
prove the STOP conditions.
"""

from __future__ import annotations

import json
import math

import pytest

from builder.v2 import base_data, face_audit, face_probes


@pytest.fixture(scope="module")
def base():
    return base_data.load_base_body()


@pytest.fixture(scope="module")
def landmarks():
    return base_data.load_landmarks()


@pytest.fixture(scope="module")
def report(base, landmarks):
    return face_audit.audit(base, landmarks)


@pytest.fixture(scope="module")
def probes(base, landmarks, report):
    return face_probes.run_probes(base, landmarks, report)


# ---------------------------------------------------------------------------
# Synthetic meshes: a quad tube (closed rings, open ends) and a
# creased sheet — the walkers may not simply learn the canonical head.
# ---------------------------------------------------------------------------


def quad_tube(n_u=8, n_v=5, radius=1.0, length=2.0):
    verts = []
    for j in range(n_v):
        z = length * j / (n_v - 1)
        for i in range(n_u):
            a = 2.0 * math.pi * i / n_u
            verts.append((radius * math.cos(a), radius * math.sin(a), z))
    faces = []
    for j in range(n_v - 1):
        for i in range(n_u):
            a = j * n_u + i
            b = j * n_u + (i + 1) % n_u
            faces.append((a, b, b + n_u, a + n_u))
    return verts, faces


def creased_sheet(n=5):
    """Two 90-degree planes meeting along the x-axis line y=z=0."""
    verts = []
    for j in range(3):
        for i in range(n):
            if j == 0:
                verts.append((float(i), -1.0, 0.0))
            elif j == 1:
                verts.append((float(i), 0.0, 0.0))
            else:
                verts.append((float(i), 0.0, 1.0))
    faces = []
    for i in range(n - 1):
        faces.append((i, i + 1, n + i + 1, n + i))
        faces.append((n + i, n + i + 1, 2 * n + i + 1, 2 * n + i))
    return verts, faces


def test_walk_edge_loop_closed_ring_on_tube():
    verts, faces = quad_tube()
    ve = face_audit.vertex_edge_map(faces)
    ef = face_audit.edge_faces(faces)
    ring, closed = face_audit.walk_edge_loop((8, 9), ve, ef)
    assert closed and len(ring) == 8
    assert ring[0] == min(ring)


def test_walk_edge_loop_open_axial_on_tube():
    verts, faces = quad_tube()
    ve = face_audit.vertex_edge_map(faces)
    ef = face_audit.edge_faces(faces)
    chain, closed = face_audit.walk_edge_loop((0, 8), ve, ef)
    assert not closed
    assert len(chain) == 5  # one vertex per ring, end to end


def test_offset_ring_advances_cleanly_on_tube():
    verts, faces = quad_tube()
    ef = face_audit.edge_faces(faces)
    ring0 = list(range(8))
    side = set(range(8, 40))
    nxt, clean = face_audit.offset_ring(ring0, side, ef, faces)
    assert clean and sorted(nxt) == list(range(8, 16))
    rings, table = face_audit.expand_rings(verts, ring0, side, ef, faces)
    assert len(rings) == 5 and len(table) == 4
    assert all(abs(r["mean_pitch_m"] - 0.5) < 1e-9 for r in table)


def test_order_cycle_and_closed_cycles():
    verts, faces = quad_tube()
    adj = face_audit.vertex_adjacency(faces)
    seq = face_audit.order_cycle(set(range(8)), adj)
    assert seq is not None and len(seq) == 8 and seq[0] == 0
    cycles = face_audit._closed_cycles(set(range(8)), adj)
    assert len(cycles) == 1 and len(cycles[0]) == 8
    assert face_audit.order_cycle({0, 1, 2, 9}, adj) is None


def test_sharp_edge_paths_find_the_crease():
    n = 5
    verts, faces = creased_sheet(n)
    comps = face_audit.sharp_edge_paths(verts, faces, 45.0)
    assert comps and len(comps[0]["verts"]) == n
    assert comps[0]["verts"] == list(range(n, 2 * n))
    assert not face_audit.sharp_edge_paths(verts, faces, 95.0)


def test_pole_census_on_tube():
    verts, faces = quad_tube()
    pc = face_audit.pole_census(faces)
    # interior verts valence 4, end-ring verts valence 2
    assert pc["histogram"] == {"2": 16, "4": 24}
    assert pc["high_poles"] == []


def test_probe_metrics_identity_is_clean():
    verts, faces = quad_tube()
    m = face_probes.probe_metrics(verts, [tuple(v) for v in verts],
                                  faces, list(range(len(faces))))
    assert m["max_stretch"] == 1.0
    assert m["structural_flips"] == 0 and m["corner_flips"] == 0


def test_smoothstep_bounds():
    assert face_probes._smoothstep(-1.0) == 0.0
    assert face_probes._smoothstep(2.0) == 1.0
    assert abs(face_probes._smoothstep(0.5) - 0.5) < 1e-12


# ---------------------------------------------------------------------------
# STOP conditions (tampered landmarks must refuse, never guess)
# ---------------------------------------------------------------------------


def test_neck_ring_stop_on_tampered_landmarks(base, landmarks):
    bad = {"asset": landmarks["asset"], "sets": dict(landmarks["sets"])}
    bad["sets"]["neck_base"] = landmarks["sets"]["wrist.L"]
    with pytest.raises(face_audit.AuditError):
        face_audit.neck_interface_ring(base, bad)


def test_eye_stop_on_tampered_landmarks(base, landmarks):
    head = face_audit.head_region(base, landmarks)
    bad = {"asset": landmarks["asset"], "sets": dict(landmarks["sets"])}
    bad["sets"]["eye_socket.L"] = landmarks["sets"]["head_top"]
    with pytest.raises(face_audit.AuditError):
        face_audit.eye_measurements(base, bad, head)


# ---------------------------------------------------------------------------
# Canonical pins — measured by face-audit-1.0.0 on m1a-r7-axilla and
# frozen. A diff here is a head-topology change or an audit regression.
# ---------------------------------------------------------------------------


def test_head_region_pins(report):
    # canonical is m1b-r8-face since the GATE-M1B-TOPO promotion:
    # +21 verts / +14 faces / +42 tris, all inside the mouth patch;
    # the 6 remaining head triangles are the ear roots (ratified).
    h = report["head"]
    assert h["neck_interface"]["length"] == 54
    assert h["neck_interface"]["z"] == 1.410406
    assert h["vert_count"] == 3591
    assert h["face_count"] == 3566
    assert h["triangle_count"] == 7126
    assert h["tri_face_count"] == 6


def test_eye_pins(report):
    for side in ("eye.L", "eye.R"):
        e = report["eyes"][side]
        assert len(e["socket_cap_ring"]) == 20
        assert e["aperture_ring_index"] == 10
        assert e["aperture_stations"] == 20
        assert e["aperture_width_m"] == 0.024212
        assert e["aperture_height_m"] == 0.011219
        assert e["socket_depth_m"] == 0.021823
        assert e["concentric_clean_rings_total"] == 10
        assert e["upper_lid_margin_stations"] == 9
    # exact mirror between the sides
    el, er = report["eyes"]["eye.L"], report["eyes"]["eye.R"]
    assert el["aperture_center"][0] == -er["aperture_center"][0]
    assert el["aperture_center"][1:] == er["aperture_center"][1:]


def test_mouth_pins(report):
    # r8: the corner rotations changed adjacent-face normals, so two
    # crease edges at each commissure fell out of the measured >=45deg
    # seam component (stations 21->19); the margin VERTEX positions
    # are byte-identical to r7 and the ratified station-density
    # standard still passes. The cavity gained the 14 new loop verts
    # that land inside the band.
    m = report["mouth"]
    assert m["mouth_width_m"] == 0.050996
    assert m["upper_margin"]["stations"] == 19
    assert m["lower_margin"]["stations"] == 15
    assert m["oral_cavity_vert_count"] == 171
    assert m["oral_cavity_depth_m"] == 0.086732
    # audit-1.2.0: the thickness sampling anchors to the measured
    # margin chains (off-corner) and excludes the roll CURL band
    # from both sheets. The 1.1.0 tip-anchored centerline window
    # slid off the inner wall under nose-length morphs, held a
    # single inner station, and its historical 3.516 mm figure was a
    # nose-area artifact; the corrected sheet-to-sheet minimum is
    # 4.463 mm (ratified >= 2 mm threshold unchanged).
    assert m["lip_thickness_center_m"] == 0.004463


def test_ear_pins(report):
    for side in ("ear.L", "ear.R"):
        e = report["ears"][side]
        assert e["attachment_ring_found"]
        assert e["attachment_ring_stats"]["length"] == 21
        assert e["ear_component_verts"] == 215
        assert e["high_poles"] == []


def test_standards_verdict_pins(report):
    # Since the GATE-M1B-TOPO promotion the canonical head passes ALL
    # 19 ratified Factory production standards (the three S0 defects —
    # mouth-zone triangles, commissure pole budget, roll slivers —
    # were repaired by the promoted m1b-r8-face chain).
    assert report["failed_standards"] == []
    d = report["derived"]
    assert d["mouth_zone_triangles"] == 0
    assert d["deform_zone_triangles"] == 0
    assert d["high_pole_count"] == 0
    assert d["corner_poles_8mm_max"] <= 2
    assert d["nasolabial_through_loops_min"] == 5
    assert d["perioral_closed_loops"] == 2
    assert d["lid_outer_stations_min"] >= 3
    # every standard row carries the PROPOSED label and its evidence
    for row in report["proposed_standards"]:
        assert row["label"] == face_audit.STANDARD_LABEL
        assert row["evidence"]
        assert row["measured"] is not None


def test_descriptor_pins(report):
    n = report["descriptors"]["normalized"]
    assert report["descriptors"]["version"] == face_audit.DESCRIPTOR_VERSION
    assert n["interocular/bizygomatic"] == 0.484558
    assert n["mouth_width/bigonial"] == 0.535549
    assert n["eye_aperture_h/w"] == 0.463365
    assert n["face_height/bizygomatic"] == 0.940658
    # descriptor vocabulary is frozen: exact key set
    assert sorted(n) == [
        "bigonial/bizygomatic", "bizygomatic/head_width",
        "brow_eye_separation/face_height", "chin_height/face_height",
        "cranium_w/cranium_d", "eye_aperture_h/w",
        "face_height/bizygomatic", "head_height/head_width",
        "interocular/bizygomatic", "mouth_width/bigonial",
        "nose_length/face_height", "nose_projection/head_depth",
        "nose_width/bizygomatic", "philtrum/face_height"]


def test_probe_pins(probes):
    # face-probes-1.1.0 (M1B-S1 instrument corrections, disclosed in
    # the r8 review pack): the pucker field contracts linearly (the
    # 1.0.0 constant-magnitude field had unbounded strain near the
    # mouth axis and flipped seam-center faces on any mesh), and the
    # jaw aperture closes lens-like at the commissures. Under the
    # corrected instruments the canonical baseline supports 10/15
    # viseme families; the remaining 5 are blocked by the corner
    # defect r8 repairs.
    conv = probes["probes"]["jaw_open_12"]
    deep = probes["probes"]["jaw_open_20"]
    assert conv["structural_flips"] == 0
    assert deep["structural_flips"] == 0
    assert conv["mean_separation_m"] > 0.008
    assert deep["mean_separation_m"] > conv["mean_separation_m"]
    assert probes["probes"]["pucker"]["structural_flips"] == 0
    v = probes["verdict"]
    assert v["lips_separate_cleanly"] is True
    assert v["open_mouth_reveals_interior"] is True
    assert v["mouth_bag_needed_in_r8"] is False
    # post-promotion: the corner defect is repaired
    assert v["corner_requad_needed_in_r8"] is False
    assert v["viseme_families_supported_now"] == 15
    assert v["viseme_families_blocked_only_by_corner_topology"] == 0
    frame = probes["mandible_frame"]
    assert frame["hinge_l"][0] == -frame["hinge_r"][0]
    assert frame["hinge_l"][1:] == frame["hinge_r"][1:]
    assert probes["version"] == face_probes.FACE_PROBES_VERSION


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_audit_double_run_byte_identity(base, landmarks, report):
    again = face_audit.audit(base, landmarks)
    a = base_data.canonical_json_bytes(report)
    b = base_data.canonical_json_bytes(again)
    assert a == b


def test_probes_double_run_byte_identity(base, landmarks, report, probes):
    again = face_probes.run_probes(base, landmarks, report)
    strip = {k: v for k, v in probes.items() if k != "_payloads"}
    strip2 = {k: v for k, v in again.items() if k != "_payloads"}
    assert (base_data.canonical_json_bytes(strip)
            == base_data.canonical_json_bytes(strip2))
    assert probes["_payloads"].keys() == again["_payloads"].keys()
    for k in probes["_payloads"]:
        assert probes["_payloads"][k] == again["_payloads"][k]


def test_report_is_json_serializable_and_stable(report):
    text = json.dumps(report, indent=1, sort_keys=True)
    assert json.loads(text)["audit_version"] == face_audit.FACE_AUDIT_VERSION


def test_audit_leaves_canonical_data_untouched(base, landmarks):
    before = base_data.canonical_mesh_hash(base)
    face_audit.audit(base, landmarks)
    assert base_data.canonical_mesh_hash(
        base_data.load_base_body()) == before
