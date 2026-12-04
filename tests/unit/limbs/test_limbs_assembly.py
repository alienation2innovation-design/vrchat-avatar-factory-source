"""Analytic controls for the assembly census.

The fixture is a limb whose every landmark is known by construction: a
tube along +Z with a garment band (a radius STEP and a MATERIAL change
on the same faces), a wrist waist, a palm flare, and two digit tubes
beyond a capped palm. The frame is supplied the way a driver supplies
it -- a rig head that sits 10 units DISTAL of the true wrist, so that
the rig head is seen to be a cue and not the answer.

Stations are walked from 2.5 in steps of 5 so no cut lands on a vertex
row (a cut on a row is keyed by vertices shared by faces on both sides,
and its composition would be a coin toss).
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from factory.limbs import assembly, sections
from limb_meshes import rotation_90_x, transform, tube

STEP = 5.0
START = 2.5
TOL = 5.0
RIDGE = 0.25

CUFF = (100.0, 160.0)      # garment band along z
WRIST = 200.0              # true waist
RIG_HAND_HEAD = 210.0      # the rig's Hand head, deliberately off the waist
SEAM = 205.0               # vertex-group boundary and the recorded seam
PALM_END = 240.0           # MCP row / the palm's cap
TIP = 300.0


def limb_profile(z, cuff_r=38.0, step=True):
    if step and CUFF[0] <= z <= CUFF[1]:
        return cuff_r, cuff_r
    if z <= 165.0:
        return 30.0, 30.0
    if z <= WRIST:
        r = 30.0 - 4.0 * (z - 165.0) / (WRIST - 165.0)
        return r, r
    r = 26.0 + 8.0 * (z - WRIST) / (PALM_END - WRIST)
    return r, r


def limb(cuff_r=38.0, step=True, digits=True, materials=True, groups=True):
    """(V, F, labels) of the analytic limb. Faces are labelled by the z of
    their centroid: material `garment` inside the band, else `skin`;
    group `LowerArm` proximal of SEAM, else `Hand`; object `arm` or
    `digit`."""
    V, F = tube(lambda z: limb_profile(z, cuff_r, step), PALM_END, n_around=64,
                n_along=48)
    parts = [(V, F, "arm")]
    if digits:
        for x in (-8.0, 8.0):
            dv, df = tube(lambda z: (5.0, 5.0), TIP - PALM_END, n_around=24, n_along=12)
            parts.append((dv + [x, 0.0, PALM_END], df, "digit"))
    verts, faces, objs = [], [], []
    off = 0
    for v, f, name in parts:
        verts.append(v)
        faces.append(f + off)
        objs += [name] * len(f)
        off += len(v)
    V = np.vstack(verts)
    F = np.vstack(faces)
    zc = V[F].mean(axis=1)[:, 2]
    labels = {"object": np.array(objs)}
    if materials:
        labels["material"] = np.where((zc >= CUFF[0]) & (zc <= CUFF[1]), "garment", "skin")
    if groups:
        labels["group"] = np.where(zc < SEAM, "LowerArm", "Hand")
    return V, F, labels


def frame_doc(R=None, t=(0.0, 0.0, 0.0), with_hand=True, with_seam=True,
              hand_source_wrist=True, known_band=None):
    R = np.eye(3) if R is None else np.asarray(R)
    t = np.asarray(t, dtype=np.float64)

    def P(p):
        return (R @ np.asarray(p, dtype=np.float64) + t).tolist()

    doc = {"schema": assembly.FRAME_SCHEMA, "side": "Left",
           "lower_arm_head": P([0, 0, 0]), "hand_head": P([0, 0, RIG_HAND_HEAD]),
           "flexion_hint": (R @ np.array([1.0, 0.0, 0.0])).tolist(),
           "fingertip": P([0, 0, TIP]),
           "provenance": {"hand_head": "test rig"}}
    if with_hand:
        doc["mcp_heads"] = {"Index": P([10, 0, PALM_END]), "Middle": P([3, 0, PALM_END]),
                            "Ring": P([-3, 0, PALM_END]), "Little": P([-10, 0, PALM_END])}
    if with_seam:
        doc["seam"] = {"origin": P([0, 0, SEAM]), "normal": (R @ np.array([0, 0, 1.0])).tolist(),
                       "provenance": "test connector"}
    if hand_source_wrist:
        doc["hand_source_wrist"] = P([0, 0, WRIST])
    if known_band:
        doc["known_bands"] = [{"name": "garment_band", "from_point": P([0, 0, known_band[0]]),
                               "to_point": P([0, 0, known_band[1]]),
                               "provenance": "test known band"}]
    return doc


ROLES = {"garment": ["garment"], "skin": ["skin"]}
SEAM_GROUPS = ("LowerArm", "Hand")


def run(V, F, labels, doc, roles=ROLES, seam_groups=SEAM_GROUPS, name="fixture"):
    af = assembly.frame_from_doc(doc)
    rows = assembly.walk(V, F, af, STEP, labels, start=START)
    return assembly.census_doc(af, rows, roles, STEP, TOL, RIDGE, "u", seam_groups,
                               {"name": name})


@pytest.fixture(scope="module")
def census():
    V, F, labels = limb()
    return run(V, F, labels, frame_doc())


# ---- plane_cut_faces -------------------------------------------------------

def test_plane_cut_faces_names_one_straddling_triangle_per_ring_edge():
    V, F, _ = limb(digits=False)
    rings, opens, cop, ring_faces, open_faces = sections.plane_cut_faces(
        V, F, [0, 0, 52.5], [0, 0, 1])
    assert len(rings) == 1 and not opens
    assert len(ring_faces[0]) == len(rings[0])
    d = V[:, 2] - 52.5
    for fi in ring_faces[0]:
        s = np.sign(d[F[fi]])
        assert s.max() > 0 and s.min() < 0, "a ring edge's triangle must straddle the plane"
    # the wrapper keeps its contract
    r2, o2, c2 = sections.plane_cut(V, F, [0, 0, 52.5], [0, 0, 1])
    assert len(r2) == 1 and c2 == cop


# ---- the walk ---------------------------------------------------------------

def test_walk_measures_the_analytic_profile_and_composition(census):
    rows = census["stations"]
    by = {r["station"]: r for r in rows}
    assert by[52.5]["envelope"]["eq_radius"] == pytest.approx(30.0, rel=0.01)
    assert by[127.5]["envelope"]["eq_radius"] == pytest.approx(38.0, rel=0.01)
    assert by[52.5]["composition"]["material"] == {"skin": {"by_crossings": 1.0, "by_length": 1.0}}
    assert by[127.5]["composition"]["material"] == {"garment": {"by_crossings": 1.0, "by_length": 1.0}}
    assert by[127.5]["composition"]["group"] == {"LowerArm": {"by_crossings": 1.0, "by_length": 1.0}}
    assert by[227.5]["composition"]["group"] == {"Hand": {"by_crossings": 1.0, "by_length": 1.0}}
    assert by[227.5]["segment"] == assembly.HAND
    assert by[52.5]["segment"] == assembly.FOREARM
    # digit stations: two rings, none enclosing, no envelope, all_rings counted
    d = by[262.5]
    assert d["envelope"] is None
    assert d["all_rings"]["count"] == 2
    assert d["section"]["status"] == sections.INVALID
    assert sections.NO_ENCLOSING_RING in d["section"]["reasons"]


def test_curvature_marks_the_step_as_signed_ridges(census):
    rid = census["channels"]["ridges"]
    plus = [r for r in rid if r["sign"] == "+"]
    minus = [r for r in rid if r["sign"] == "-"]
    assert any(abs(r["station"] - 97.5) <= STEP for r in plus)
    assert any(abs(r["station"] - 162.5) <= STEP for r in minus)


# ---- landmarks --------------------------------------------------------------

def test_cuff_borders_elected_from_material_and_ridge(census):
    lm = census["landmarks"]
    p, d = lm["cuff_proximal_border"], lm["cuff_distal_border"]
    assert p["status"] == assembly.ELECTED and d["status"] == assembly.ELECTED
    assert {c["cue"] for c in p["cues_agree"]} == {"material_boundary", "radius_ridge"}
    assert {c["cue"] for c in d["cues_agree"]} == {"material_boundary", "radius_ridge"}
    assert p["station"] == pytest.approx(CUFF[0], abs=TOL)
    assert d["station"] == pytest.approx(CUFF[1], abs=TOL)
    assert all(c["kind"] == assembly.MEASURED for c in p["cues_agree"])


def test_material_change_without_a_step_is_single_cue_not_elected():
    V, F, labels = limb(step=False)
    c = run(V, F, labels, frame_doc())
    for name in ("cuff_proximal_border", "cuff_distal_border"):
        lm = c["landmarks"][name]
        assert lm["status"] == assembly.SINGLE_CUE, lm
        assert lm["station"] is None
        assert [x["cue"] for x in lm["cues_agree"]] == ["material_boundary"]
        assert any(x["cue"] == "radius_ridge" for x in lm["cues_absent"])


def test_known_band_corroborates_but_a_declared_pair_never_elects():
    """Material and a known band agree; no ridge (flat cuff). Two cues
    agree, one measured -> ELECTED. Then with NO material labels only the
    known band remains -> SINGLE_CUE."""
    V, F, labels = limb(step=False)
    c = run(V, F, labels, frame_doc(known_band=CUFF))
    p = c["landmarks"]["cuff_proximal_border"]
    assert p["status"] == assembly.ELECTED
    assert {x["cue"] for x in p["cues_agree"]} == {"material_boundary", "known_band:garment_band"}
    V, F, labels = limb(step=False, materials=False)
    c = run(V, F, labels, frame_doc(known_band=CUFF), roles={"garment": [], "skin": []})
    p = c["landmarks"]["cuff_proximal_border"]
    assert p["status"] == assembly.SINGLE_CUE
    assert p["cues_agree"][0]["kind"] == assembly.DECLARED


def test_anatomical_wrist_is_the_skin_only_minimum_and_the_rig_head_disagrees(census):
    w = census["landmarks"]["anatomical_wrist"]
    assert w["status"] == assembly.ELECTED
    agree = {c["cue"] for c in w["cues_agree"]}
    assert "skin_only_minimum" in agree and "hand_source_wrist" in agree
    assert w["station"] == pytest.approx(WRIST, abs=TOL)
    assert [c["cue"] for c in w["cues_disagree"]] == ["rig_hand_head"]
    assert w["cues_disagree"][0]["station"] == RIG_HAND_HEAD


def test_a_window_edge_minimum_is_not_a_waist():
    """A limb that only TAPERS toward the palm cap has no waist: its
    smallest skin-only ring is the last one in the window. That is the
    window's edge, and it is reported absent with the reason -- never
    elected as a wrist (found: the shifted-mesh case once put the
    'minimum' exactly at the rig head because the rig head bounded the
    search)."""
    def taper(z):
        r = 30.0 - 10.0 * z / PALM_END
        return r, r
    V, F = tube(taper, PALM_END, n_around=64, n_along=48)
    zc = V[F].mean(axis=1)[:, 2]
    labels = {"material": np.where((zc >= CUFF[0]) & (zc <= CUFF[1]), "garment", "skin"),
              "object": np.array(["arm"] * len(F))}
    c = run(V, F, labels, frame_doc(with_hand=False, with_seam=False), seam_groups=None)
    w = c["landmarks"]["anatomical_wrist"]
    cue = next(x for x in w["cues_absent"] if x["cue"] == "skin_only_minimum")
    assert "window edge is not a waist" in cue["detail"]
    assert w["status"] != assembly.ELECTED


def test_rig_head_and_hand_source_agreeing_without_a_measurement_is_declared_only():
    V, F, labels = limb(materials=False)
    doc = frame_doc(hand_source_wrist=False)
    doc["hand_source_wrist"] = [0.0, 0.0, RIG_HAND_HEAD - 2.0]
    c = run(V, F, labels, doc, roles={"garment": [], "skin": []})
    w = c["landmarks"]["anatomical_wrist"]
    assert w["status"] == assembly.DECLARED_ONLY
    assert w["station"] is None


def test_hand_root_from_digit_split_and_mcp_row(census):
    h = census["landmarks"]["hand_root"]
    assert h["status"] == assembly.ELECTED
    agree = {c["cue"] for c in h["cues_agree"]}
    assert "digit_split" in agree and "mcp_row" in agree
    assert h["station"] == pytest.approx(PALM_END, abs=TOL)
    assert any(c["cue"] == "hand_frame_origin" for c in h["cues_disagree"])


def test_attachment_seam_from_group_boundary_and_recorded_loop(census):
    s = census["landmarks"]["attachment_seam"]
    assert s["status"] == assembly.ELECTED
    assert {c["cue"] for c in s["cues_agree"]} == {"group_boundary", "recorded_seam_loop"}
    assert s["station"] == pytest.approx(SEAM, abs=TOL)


def test_landmarks_never_elected_from_nothing():
    V, F, labels = limb(materials=False, groups=False, digits=False)
    doc = frame_doc(with_hand=False, with_seam=False, hand_source_wrist=False)
    c = run(V, F, labels, doc, roles={"garment": [], "skin": []}, seam_groups=None)
    for name, lm in c["landmarks"].items():
        assert lm["status"] != assembly.ELECTED, (name, lm)
    assert c["landmarks"]["attachment_seam"]["status"] == assembly.NO_CUE
    assert c["frame"]["notes"]["no_palm_frame"]


# ---- invariances --------------------------------------------------------------

def test_mesh_shifted_under_a_fixed_frame_moves_measured_cues_by_the_shift():
    """The mesh moves 10 distally; the FRAME (rig heads, MCP row, seam
    loop, hand-source wrist) does not. Landmarks elected from measured
    cues alone (the cuff borders) move by exactly the shift. Landmarks
    that lean on a declared cue must DISAGREE -- a hand that moved
    against its own rig frame is the defect this instrument exists to
    see, and every per-cue delta says which cue moved and which stayed."""
    shift = 20.0     # four steps: past the rig head's reach, so nothing declared can agree
    V, F, labels = limb()
    a = run(V, F, labels, frame_doc(), name="a")
    b = run(V + [0.0, 0.0, shift], F, labels, frame_doc(), name="b")
    cmp_ = assembly.compare(a, b)
    for name in ("cuff_proximal_border", "cuff_distal_border"):
        row = cmp_["landmarks"][name]
        assert row["comparable"], (name, row)
        assert row["delta"] == pytest.approx(shift, abs=1e-9), (name, row)
    for name in ("anatomical_wrist", "hand_root", "attachment_seam"):
        row = cmp_["landmarks"][name]
        assert not row["comparable"]
        assert row["b"]["status"] == assembly.DISAGREE, (name, row)
        for cname, cd in row["cue_deltas"].items():
            if cd["delta"] is None:
                continue
            expect = shift if cd["kind"] == assembly.MEASURED else 0.0
            assert cd["delta"] == pytest.approx(expect, abs=1e-9), (name, cname, cd)


def test_a_rig_head_can_corroborate_a_measured_wrist_but_is_reported_as_declared():
    """Shift the mesh so the true waist lands ON the rig head: the wrist
    is elected from the measured minimum plus the rig head, the moved
    hand-source wrist is listed as disagreeing, and nothing hides that
    the corroboration was declared."""
    V, F, labels = limb()
    b = run(V + [0.0, 0.0, RIG_HAND_HEAD - WRIST], F, labels, frame_doc(), name="b")
    w = b["landmarks"]["anatomical_wrist"]
    assert w["status"] == assembly.ELECTED
    kinds = {c["cue"]: c["kind"] for c in w["cues_agree"]}
    assert kinds == {"skin_only_minimum": assembly.MEASURED, "rig_hand_head": assembly.DECLARED}
    assert [c["cue"] for c in w["cues_disagree"]] == ["hand_source_wrist"]


def test_mesh_and_frame_shifted_together_is_a_rigid_copy():
    V, F, labels = limb()
    a = run(V, F, labels, frame_doc(), name="a")
    b = run(V + [0.0, 0.0, 10.0], F, labels, frame_doc(t=(0.0, 0.0, 10.0)), name="b")
    cmp_ = assembly.compare(a, b)
    for name in assembly.LANDMARKS:
        row = cmp_["landmarks"][name]
        assert row["comparable"] and row["delta"] == pytest.approx(0.0, abs=1e-9), (name, row)


def test_rigid_motion_of_mesh_and_frame_together_changes_nothing():
    V, F, labels = limb()
    R, t = rotation_90_x(), np.array([12.0, -7.0, 3.0])
    a = run(V, F, labels, frame_doc(), name="a")
    b = run(transform(V, R, t), F, labels, frame_doc(R, t), name="b")
    sa, ra, _ = assembly.profile(a["stations"])
    sb, rb, _ = assembly.profile(b["stations"])
    assert np.allclose(sa, sb)
    assert np.allclose(np.nan_to_num(ra), np.nan_to_num(rb), atol=1e-9)
    for name in assembly.LANDMARKS:
        assert a["landmarks"][name]["status"] == b["landmarks"][name]["status"]
        assert a["landmarks"][name]["station"] == b["landmarks"][name]["station"]
    cmp_ = assembly.compare(a, b)
    assert all(r["radius_delta"] in (None, 0.0) or abs(r["radius_delta"]) < 1e-9
               for r in cmp_["stations"])


# ---- nested rings -------------------------------------------------------------

def test_a_separate_cuff_shell_is_reported_as_the_envelope_and_invalid_as_a_section():
    V, F, labels = limb(step=False, digits=False)
    cv, cf = tube(lambda z: (40.0, 40.0), CUFF[1] - CUFF[0], n_around=48, n_along=6,
                  caps=False)
    cv = cv + [0.0, 0.0, CUFF[0]]
    V2 = np.vstack([V, cv])
    F2 = np.vstack([F, cf + len(V)])
    labels2 = {"object": np.concatenate([labels["object"], ["cuff"] * len(cf)]),
               "material": np.concatenate([np.array(["skin"] * len(F)), ["garment"] * len(cf)])}
    doc = frame_doc(with_hand=False, with_seam=False)
    af = assembly.frame_from_doc(doc)
    rows = assembly.walk(V2, F2, af, STEP, labels2, start=START)
    by = {r["station"]: r for r in rows}
    inside = by[127.5]
    assert inside["nested"] == 1
    assert inside["section"]["status"] == sections.INVALID
    assert sections.MULTIPLE_ENCLOSING_RINGS in inside["section"]["reasons"]
    assert inside["envelope"]["eq_radius"] == pytest.approx(40.0, rel=0.01)
    assert inside["composition"]["object"] == {"cuff": {"by_crossings": 1.0, "by_length": 1.0}}
    assert "OUTER" in inside["envelope_note"]
    assert by[52.5]["nested"] == 0 and by[52.5]["section"]["status"] == sections.VALID
    # a role may name an OBJECT (the separation contract's real component):
    # the shell's borders are then elected from the object boundary and
    # the radius ridge, with the one-slot body telling nothing by material
    body_only = {"object": labels2["object"],
                 "material": np.array(["one_slot"] * len(F2))}
    rows = assembly.walk(V2, F2, af, STEP, body_only, start=START)
    c = assembly.census_doc(af, rows, {"garment": ["cuff"], "skin": ["arm"]}, STEP, TOL,
                            RIDGE, "u", None, {"name": "shell"})
    for name in ("cuff_proximal_border", "cuff_distal_border"):
        lm = c["landmarks"][name]
        assert lm["status"] == assembly.ELECTED, lm
        assert {x["cue"] for x in lm["cues_agree"]} == {"material_boundary", "radius_ridge"}
    assert c["landmarks"]["cuff_proximal_border"]["station"] == pytest.approx(CUFF[0], abs=TOL)
    assert c["landmarks"]["cuff_distal_border"]["station"] == pytest.approx(CUFF[1], abs=TOL)


# ---- compare ------------------------------------------------------------------

def test_compare_classifies_stations_and_never_makes_garment_a_skin_target():
    V, F, labels = limb(cuff_r=38.0)
    a = run(V, F, labels, frame_doc(), name="reference")
    V2, F2, labels2 = limb(cuff_r=42.0)
    b = run(V2, F2, labels2, frame_doc(), name="subject")
    c = assembly.compare(a, b)
    assert c["schema"] == assembly.COMPARE_SCHEMA
    by = {r["station"]: r for r in c["stations"]}
    cuff = by[127.5]
    assert cuff["class"] == assembly.CUFF_GEOMETRY
    assert cuff["radius_delta"] == pytest.approx(4.0, abs=0.2)
    assert "NOT a skin target" in cuff["note"]
    assert by[52.5]["class"] == assembly.SKIN and by[52.5]["radius_delta"] == pytest.approx(0.0, abs=1e-9)
    assert by[262.5]["class"] == assembly.HAND_CLASS
    assert by[207.5]["class"] == assembly.SEAM
    assert by[182.5]["class"] == assembly.SKIN
    bands = c["bands"]
    assert bands[assembly.CUFF_GEOMETRY]["radius_delta_abs_max"] == pytest.approx(4.0, abs=0.2)
    # the only skin stations that move are the ramp faces AT the cuff
    # borders (skin-labelled faces whose far row is the cuff's); every
    # skin station a step away from a border is unchanged
    at = bands[assembly.SKIN]["radius_delta_abs_max_at"]
    assert min(abs(at - CUFF[0]), abs(at - CUFF[1])) <= STEP
    for st in (52.5, 82.5, 172.5, 182.5, 197.5):
        assert by[st]["class"] == assembly.SKIN and by[st]["radius_delta"] == pytest.approx(0.0, abs=1e-9)
    assert c["landmarks"]["anatomical_wrist"]["delta"] == pytest.approx(0.0, abs=1e-9)
    assert "cuff texture placement" in " ".join(c["not_measured_here"])


def test_compare_refuses_across_sides_and_units():
    V, F, labels = limb()
    a = run(V, F, labels, frame_doc())
    b = json.loads(json.dumps(a))
    b["side"] = "Right"
    with pytest.raises(assembly.AssemblyError, match="sides differ"):
        assembly.compare(a, b)
    b["side"] = "Left"
    b["units"] = "m"
    with pytest.raises(assembly.AssemblyError, match="units differ"):
        assembly.compare(a, b)


def test_compare_interpolates_an_offset_grid_and_says_so():
    V, F, labels = limb()
    a = run(V, F, labels, frame_doc(), name="a")
    af = assembly.frame_from_doc(frame_doc())
    rows = assembly.walk(V, F, af, STEP, labels, start=START + 1.0)
    b = assembly.census_doc(af, rows, ROLES, STEP, TOL, RIDGE, "u", SEAM_GROUPS, {"name": "b"})
    c = assembly.compare(a, b)
    by = {r["station"]: r for r in c["stations"]}
    assert by[52.5]["b_interpolated"] is False      # 53.5 is within half a step
    assert by[52.5]["radius_delta"] == pytest.approx(0.0, abs=1e-6)


# ---- the document and the figure ---------------------------------------------

def test_census_doc_round_trips_through_json_and_records_its_inputs(census):
    text = json.dumps(census)
    back = json.loads(text)
    assert back["schema"] == assembly.SCHEMA
    assert back["slot_roles"] == {"garment": ["garment"], "skin": ["skin"]}
    assert back["seam_groups"] == ["LowerArm", "Hand"]
    assert back["parameters"] == {"agree_tol": TOL, "ridge_slope": RIDGE}
    assert back["frame"]["declared"]["hand_head"]["station"] == RIG_HAND_HEAD
    assert len(back["curvature"]["d_radius_d_station"]) == len(back["stations"])
    assert back["stations"][0]["section"]["ring_xy"]      # ring kept for overlays


def test_profile_figure_draws_landmarks_and_nested_marks(census, tmp_path):
    out = tmp_path / "profile.png"
    layout = assembly.profile_figure(census, out)
    assert out.exists() and out.stat().st_size > 0
    drawn = {d["landmark"]: d for d in layout["landmarks_drawn"]}
    assert set(drawn) == set(assembly.LANDMARKS)
    assert drawn["cuff_proximal_border"]["status"] == assembly.ELECTED
    assert layout["stations"] == len(census["stations"])


# --- the colour channel (2026-09-28) ---------------------------------------

def test_a_colour_class_is_a_role_channel_for_a_single_material_source():
    """A generated master carries ONE material: the cuff is fused into the
    skin surface and shares its slot, so neither `material` nor `object`
    can see it. The colour channel can; a row without it reads None, not 0."""
    row = {"composition": {
        "material": {"Material_0": {"by_crossings": 1.0, "by_length": 1.0}},
        "object": {"Mesh_0": {"by_crossings": 1.0, "by_length": 1.0}},
        "colour": {"gold": {"by_crossings": 0.2, "by_length": 0.25},
                   "cloth_dark": {"by_crossings": 0.6, "by_length": 0.55},
                   "skin": {"by_crossings": 0.2, "by_length": 0.2}}}}
    garment = ("cloth_dark", "cloth_green", "gold")
    assert assembly.role_share(row, garment) == pytest.approx(0.8)
    assert assembly.role_share(row, ("skin",)) == pytest.approx(0.2)
    no_colour = {"composition": {"material": {"Material_0": {"by_crossings": 1.0,
                                                             "by_length": 1.0}}}}
    assert assembly.role_share(no_colour, garment) == 0.0
    assert assembly.role_share({"composition": None}, garment) is None
