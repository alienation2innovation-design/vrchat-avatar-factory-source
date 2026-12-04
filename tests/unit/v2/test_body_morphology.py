"""LB-1B1 battery: the deterministic body-proportion morphology
engine (body-morphology-1.0.0).

Core contracts: the frozen 18-field vocabulary; neutral byte identity
(vector 0 == canonical lb1-r9-body, byte for byte); determinism
(double-run byte identity); envelope validation errors (never
clamps); topology/UV byte identity for every morph; exact symmetry;
the HEAD-RIGID contract (head + interface ring receive exactly one
shared (0,0,dz)); protected-joint pitch invariance; commanded-vs-
measured field accuracy at the audit stations; the male-chest
breast_volume semantics (full resorb -> continuous wall, no
concavity, sternum stable, no flips); the stature META resolver
(reachable decomposition, UNREACHABLE error, no transverse fields,
no hidden uniform scaling); the fingertip-instrument robustness
correction (canonical weights byte-identical)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from builder.v2 import (
    base_data,
    body_audit,
    body_landmarks,
    body_morphology,
    skeleton_fit,
    symmetry,
    weights3,
)

DATA_DIR = base_data.PRODUCTION_BASE_DIR


@pytest.fixture(scope="module")
def canon():
    base = base_data.load_base_body()
    lm = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    body_doc = body_landmarks.load_body_landmarks()
    ctx = body_morphology.build_context(base, lm, body_doc, sym)
    return {"base": base, "lm": lm, "sym": sym, "doc": body_doc,
            "ctx": ctx}


def _morph(canon, params):
    return body_morphology.morph(
        canon["base"], canon["lm"], canon["doc"], canon["sym"],
        params, ctx=canon["ctx"])


# ---------------------------------------------------------------------------
# The frozen 18-field contract
# ---------------------------------------------------------------------------

FROZEN_18 = (
    "breast_volume", "chest_projection", "foot_scale",
    "forearm_length", "hand_scale", "hip_depth", "hip_width",
    "neck_length", "neck_thickness", "ribcage_depth",
    "ribcage_width", "shin_length", "shoulder_width",
    "thigh_length", "torso_length", "upperarm_length",
    "waist_depth", "waist_width",
)
FROZEN_LB1C_8 = (
    "abdomen_definition", "calf_mass", "deltoid_mass",
    "forearm_mass", "glute_mass", "pec_mass", "thigh_mass",
    "upperarm_mass",
)


def test_vocabulary_is_the_frozen_26_field_contract():
    assert body_morphology.STRUCTURAL_FIELDS == FROZEN_18
    assert body_morphology.MASS_FIELDS == FROZEN_LB1C_8
    assert body_morphology.PARAM_ORDER == tuple(
        sorted(FROZEN_18 + FROZEN_LB1C_8))
    assert len(body_morphology.PARAM_SPECS) == 26


def test_no_meta_fields_present():
    banned = {"muscularity", "stature", "overall_scale", "male_body",
              "chest_mass", "waist_definition"}
    assert not banned & set(body_morphology.PARAM_SPECS)


# body-morphology-1.0.0 output hashes, captured on the LB-1B1 commit
# (8009855) BEFORE the LB-1C expansion. 1.1.0 must reproduce these
# BYTE-identically for every vector that uses only the 18 structural
# fields. Any mismatch is a STOP.
V1_0_0_PINS = {
    "neutral": "76caaa93d10c4d8509a1335d4105d46e"
               "efd1e460756f3ece306d2344d2b28d92",
    "masculine_frame": "06a37778e77d32a524fa36682397a90e"
                       "8fa8eece96ab342d5f6b0f985ef02ba4",
    "stress_18": "62a5a3bfe6e27f16afd270d8e9a9e0e9"
                 "de4e6c8931142010d491d15bc0a7c04a",
    "stature_max": "2fced85ad66920b542544156fbd9d3e6"
                   "340a71c1bede3568fe9881477d5a7679",
    "breast_resorb": "b27f7e1b8c8998862b2359a6b82bce96"
                     "fa5fd541cf2cd14a65b41870e41a4d6a",
    "hip_narrow": "9ebe8744076259bdd2803cf6a9d3e706"
                  "2a4a23af2cdfc0b5b47d8daa5d65083b",
}


def test_structural_vectors_byte_compat_with_1_0_0(canon):
    vecs = {
        "neutral": {},
        "masculine_frame":
            body_morphology.QA_VECTORS["qa_masculine_frame"],
        "stress_18": body_morphology.STRESS_VECTOR_18,
        "stature_max": {f: 1.0
                        for f in body_morphology.STATURE_FIELDS},
        "breast_resorb": {"breast_volume": -1.0},
        "hip_narrow": {"hip_width": -1.0},
    }
    for name, vec in vecs.items():
        assert not set(vec) - set(body_morphology.STRUCTURAL_FIELDS)
        body, _ = _morph(canon, vec)
        assert (base_data.canonical_mesh_hash(body)
                == V1_0_0_PINS[name]), name


# ---------------------------------------------------------------------------
# LB-1C mass/definition fields
# ---------------------------------------------------------------------------


def test_mass_fields_never_touch_head_hands_feet_or_interface(canon):
    params = {f: 1.0 for f in body_morphology.MASS_FIELDS}
    body, report = _morph(canon, params)
    assert report["head_rigid_dz_m"] == 0.0
    rest = canon["ctx"]["verts"]
    for v in canon["ctx"]["head_rigid"]:
        assert tuple(body["verts"][v]) == rest[v]
    # wrist/ankle/knee/elbow joint rings byte-stable under masses
    for ring_name in ("knee.L", "elbow.L", "wrist.L", "ankle.L"):
        for v in canon["lm"]["sets"][ring_name]:
            assert tuple(body["verts"][v]) == rest[v], ring_name
    assert min(v[2] for v in body["verts"]) == 0.0


def test_mass_fields_command_measurable_girth(canon):
    rest = body_audit.measure(canon["base"], canon["lm"])
    for field, group, key in (
            ("upperarm_mass", "arms", "upperarm_girth"),
            ("forearm_mass", "arms", "forearm_girth"),
            ("thigh_mass", "legs", "thigh_girth"),
            ("calf_mass", "legs", "calf_girth")):
        body, _ = _morph(canon, {field: 1.0})
        got = body_audit.measure(body, canon["lm"])
        env = body_morphology.envelope_value(field, 1.0)
        d_r = (got[group][key]["mean_radius_m"]
               - rest[group][key]["mean_radius_m"])
        # radial offset with the inner-thigh reduction and belly
        # shaping delivers a large fraction of env at the girth
        # station
        assert d_r > 0.45 * env, (field, d_r, env)
        assert d_r < 1.15 * env, (field, d_r, env)


def test_pec_mass_projects_the_chest_wall(canon):
    body, _ = _morph(canon, {"breast_volume": -1.0, "pec_mass": 1.0})
    flat, _ = _morph(canon, {"breast_volume": -1.0})
    m1 = body_morphology.chest_metrics(canon["ctx"], body)
    m0 = body_morphology.chest_metrics(canon["ctx"], flat)
    # the pec plate adds forward carriage on the resorbed wall
    assert m1["apex_y_now"] < m0["apex_y_now"] - 0.005
    # and the sternal furrow survives (midline moves less than apex)
    assert (m0["sternum_y_mean"] - m1["sternum_y_mean"]
            < (m0["apex_y_now"] - m1["apex_y_now"]))


def test_glute_mass_leaves_the_crotch_alone(canon):
    body, _ = _morph(canon, {"glute_mass": 1.0, "thigh_mass": 1.0})
    battery = body_morphology.safety_battery(
        canon["base"], body, canon["lm"], canon["doc"], canon["sym"],
        canon["ctx"], with_weights=False, with_measure=False)
    names = {c["name"]: c for c in battery["checks"]}
    assert names["crotch_gap_preserved"]["ok"]
    rest = canon["ctx"]["verts"]
    # front-crotch centerline verts untouched by glutes
    moved_front_crotch = [
        v for v in range(len(rest))
        if rest[v][1] < -0.02 and 0.70 <= rest[v][2] <= 0.78
        and abs(rest[v][0]) < 0.03
        and tuple(body["verts"][v]) != rest[v]]
    assert moved_front_crotch == []


def test_abdomen_definition_signs(canon):
    lean, _ = _morph(canon, {"abdomen_definition": 1.0})
    soft, _ = _morph(canon, {"abdomen_definition": -1.0})
    rest = canon["ctx"]["verts"]
    # a mid-abdomen front vert: lean pulls in (+y), soft pushes out
    probe = [v for v in canon["ctx"]["roi"]["abdomen_definition"]
             if canon["ctx"]["roi"]["abdomen_definition"][v] >= 1.0]
    assert probe
    v = probe[0]
    assert lean["verts"][v][1] > rest[v][1]
    assert soft["verts"][v][1] < rest[v][1]


def test_muscularity_is_a_macro_not_a_field(canon):
    r = body_morphology.resolve_muscularity(0.75)
    assert set(r["params"]) == set(body_morphology.MASS_FIELDS)
    body, report = _morph(canon, r["params"])
    assert report["moved_verts"] > 500
    with pytest.raises(body_morphology.BodyMorphologyError):
        body_morphology.resolve_muscularity(1.5)
    with pytest.raises(body_morphology.BodyMorphologyError):
        body_morphology.resolve_muscularity(float("nan"))
    with pytest.raises(body_morphology.BodyMorphologyError):
        _morph(canon, {"muscularity": 0.5})


def test_mass_fields_do_not_flip_faces_at_bounds(canon):
    from builder.v2 import face_audit
    rest = canon["ctx"]["verts"]
    for params in ({f: 1.0 for f in body_morphology.MASS_FIELDS},
                   {f: -1.0 for f in body_morphology.MASS_FIELDS},
                   body_morphology.STRESS_VECTOR):
        body, _ = _morph(canon, params)
        verts = [tuple(v) for v in body["verts"]]
        moved = {v for v in range(len(verts)) if verts[v] != rest[v]}
        for f in canon["ctx"]["faces"]:
            if not (set(f) & moved):
                continue
            _, n0 = face_audit.mesh_checks.face_area_normal(rest, f)
            _, n1 = face_audit.mesh_checks.face_area_normal(verts, f)
            assert (n0[0] * n1[0] + n0[1] * n1[1]
                    + n0[2] * n1[2]) >= 0.0


# ---------------------------------------------------------------------------
# Neutral identity + determinism
# ---------------------------------------------------------------------------

def test_neutral_vector_reproduces_canonical_byte_identically(canon):
    body, report = _morph(canon, {})
    assert report["neutral"]
    assert (base_data.canonical_json_bytes(body)
            == base_data.canonical_json_bytes(canon["base"]))


def test_double_run_byte_identity(canon):
    vec = dict(body_morphology.QA_VECTORS["qa_masculine_frame"])
    b1, _ = _morph(canon, vec)
    ctx2 = body_morphology.build_context(
        canon["base"], canon["lm"], canon["doc"], canon["sym"])
    b2, _ = body_morphology.morph(
        canon["base"], canon["lm"], canon["doc"], canon["sym"], vec,
        ctx=ctx2)
    assert (base_data.canonical_json_bytes(b1)
            == base_data.canonical_json_bytes(b2))


def test_topology_and_uv_bytes_identical_for_morphs(canon):
    body, _ = _morph(canon, {"hip_width": -1.0, "shoulder_width": 1.0})
    assert body["faces"] is canon["base"]["faces"]
    assert body["uv"] is canon["base"]["uv"]


# ---------------------------------------------------------------------------
# Envelope validation: never a clamp
# ---------------------------------------------------------------------------

def test_out_of_envelope_is_error_not_clamp(canon):
    with pytest.raises(body_morphology.BodyMorphologyError) as e:
        _morph(canon, {"hip_width": 1.2})
    assert "outside [-1, 1]" in str(e.value)


def test_unknown_and_nonfinite_params_error(canon):
    with pytest.raises(body_morphology.BodyMorphologyError):
        _morph(canon, {"male_body": 1.0})
    with pytest.raises(body_morphology.BodyMorphologyError):
        _morph(canon, {"hip_width": float("nan")})
    with pytest.raises(body_morphology.BodyMorphologyError):
        _morph(canon, {"hip_width": True})


def test_every_violation_reported_at_once(canon):
    with pytest.raises(body_morphology.BodyMorphologyError) as e:
        _morph(canon, {"hip_width": 2.0, "waist_width": -3.0,
                       "bogus": 1.0})
    msg = str(e.value)
    assert "hip_width" in msg and "waist_width" in msg
    assert "bogus" in msg


# ---------------------------------------------------------------------------
# Exact symmetry + canonical battery on a strong compound
# ---------------------------------------------------------------------------

def test_stress_vector_passes_canonical_body_battery(canon):
    body, _ = _morph(canon, body_morphology.STRESS_VECTOR)
    checks = base_data.validate_base_body(body, canon["sym"])
    assert [c["name"] for c in checks if not c["ok"]] == []


# ---------------------------------------------------------------------------
# HEAD-RIGID + neck interface contract
# ---------------------------------------------------------------------------

def test_head_and_interface_receive_exactly_one_rigid_dz(canon):
    params = {"torso_length": 1.0, "neck_length": 1.0,
              "shoulder_width": 1.0, "ribcage_width": 1.0,
              "neck_thickness": 1.0, "breast_volume": -1.0}
    body, report = _morph(canon, params)
    dz = report["head_rigid_dz_m"]
    assert dz == pytest.approx(
        body_morphology.PARAM_SPECS["torso_length"]["envelope_m"][1]
        + body_morphology.PARAM_SPECS["neck_length"]["envelope_m"][1])
    rest = canon["ctx"]["verts"]
    for v in canon["ctx"]["head_rigid"]:
        assert body["verts"][v][0] == rest[v][0]
        assert body["verts"][v][1] == rest[v][1]
        assert round(body["verts"][v][2] - rest[v][2], 6) == dz


def test_derived_neck_interface_is_pure_rigid_offset(canon):
    body, _ = _morph(canon, {"torso_length": 1.0, "neck_length": -1.0})
    spec = body_morphology.derived_neck_interface(
        canon["doc"], body, canon["ctx"])
    frame = canon["doc"]["derived_frames"]["neck_interface"]
    dz = spec["rigid_offset"][2]
    assert spec["rigid_offset"][:2] == [0.0, 0.0]
    for i, v in enumerate(frame["ring_ordered"]):
        assert body["verts"][v][0] == frame["positions"][i][0]
        assert body["verts"][v][1] == frame["positions"][i][1]
        assert round(body["verts"][v][2], 6) == round(
            frame["positions"][i][2] + dz, 6)


def test_fields_other_than_verticals_never_move_the_head(canon):
    params = {n: 1.0 for n in body_morphology.PARAM_ORDER
              if n not in body_morphology.STATURE_FIELDS}
    body, report = _morph(canon, params)
    assert report["head_rigid_dz_m"] == 0.0
    rest = canon["ctx"]["verts"]
    for v in canon["ctx"]["head_rigid"]:
        assert tuple(body["verts"][v]) == rest[v]


def test_leg_lengths_lift_the_head_rigidly(canon):
    body, report = _morph(canon, {"thigh_length": 1.0,
                                  "shin_length": 1.0})
    dz = report["head_rigid_dz_m"]
    assert dz == pytest.approx(
        body_morphology.PARAM_SPECS["thigh_length"]["envelope_m"][1]
        + body_morphology.PARAM_SPECS["shin_length"]["envelope_m"][1])
    rest = canon["ctx"]["verts"]
    for v in canon["ctx"]["head_rigid"][:50]:
        assert round(body["verts"][v][2] - rest[v][2], 6) == dz


# ---------------------------------------------------------------------------
# Protected-joint pitch invariance (the segment-lengthen contract)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("params", [
    {"thigh_length": 1.0}, {"shin_length": 1.0},
    {"thigh_length": 1.0, "shin_length": 1.0, "torso_length": 1.0},
    {"upperarm_length": 1.0}, {"forearm_length": 1.0},
    {"upperarm_length": -1.0, "forearm_length": -1.0},
])
def test_protected_joint_rings_keep_their_pitch(canon, params):
    body, _ = _morph(canon, params)
    rest = canon["ctx"]["verts"]
    verts = body["verts"]
    for ring_name in ("knee.L", "knee.R", "elbow.L", "elbow.R",
                      "ankle.L", "ankle.R", "wrist.L", "wrist.R"):
        idx = canon["lm"]["sets"][ring_name]
        for i in range(len(idx)):
            a, b = idx[i], idx[(i + 1) % len(idx)]
            r0 = math.dist(rest[a], rest[b])
            r1 = math.dist(verts[a], verts[b])
            if r0 > 1e-9:
                assert abs(r1 / r0 - 1.0) < 0.005, ring_name


def test_length_fields_keep_feet_planted_no_regrounding(canon):
    body, _ = _morph(canon, {"thigh_length": 1.0, "shin_length": 1.0,
                             "torso_length": 1.0, "neck_length": 1.0})
    min_z = min(v[2] for v in body["verts"])
    assert min_z == 0.0


# ---------------------------------------------------------------------------
# Commanded-vs-measured accuracy at the audit stations
# ---------------------------------------------------------------------------

ACCURACY_CASES = [
    ("shoulder_width", "torso", "shoulder_surface_width_m"),
    ("ribcage_width", "torso", "ribcage_width_m"),
    ("ribcage_depth", "torso", "ribcage_depth_m"),
    ("waist_width", "torso", "waist_width_m"),
    ("waist_depth", "torso", "waist_depth_m"),
    ("hip_width", "torso", "hip_width_m"),
    ("hip_depth", "torso", "hip_depth_m"),
    ("torso_length", "torso", "torso_length_m"),
    ("upperarm_length", "arms", "upperarm_length_m"),
    ("forearm_length", "arms", "forearm_length_m"),
    ("thigh_length", "legs", "thigh_length_m"),
    ("shin_length", "legs", "shin_length_m"),
]


@pytest.mark.parametrize("field,group,key", ACCURACY_CASES)
def test_field_commands_its_audit_descriptor(canon, field, group,
                                             key):
    rest = body_audit.measure(canon["base"], canon["lm"])
    body, _ = _morph(canon, {field: 1.0})
    got = body_audit.measure(body, canon["lm"])
    delta = got[group][key] - rest[group][key]
    env = body_morphology.envelope_value(field, 1.0)
    assert delta == pytest.approx(env, abs=0.0008)


def test_hand_and_foot_scale_command_their_descriptors(canon):
    rest = body_audit.measure(canon["base"], canon["lm"])
    body, _ = _morph(canon, {"hand_scale": 1.0, "foot_scale": 1.0})
    got = body_audit.measure(body, canon["lm"])
    s_hand = body_morphology.envelope_value("hand_scale", 1.0)
    s_foot = body_morphology.envelope_value("foot_scale", 1.0)
    assert (got["arms"]["hand_length_m"]
            / rest["arms"]["hand_length_m"]
            == pytest.approx(1.0 + s_hand, abs=0.02))
    assert (got["legs"]["foot_length_m"]
            / rest["legs"]["foot_length_m"]
            == pytest.approx(1.0 + s_foot, abs=0.03))
    assert min(v[2] for v in body["verts"]) == 0.0


# ---------------------------------------------------------------------------
# breast_volume: the male-chest contract
# ---------------------------------------------------------------------------

def test_full_resorb_yields_continuous_wall_no_concavity(canon):
    body, _ = _morph(canon, {"breast_volume": -1.0})
    m = body_morphology.chest_metrics(canon["ctx"], body)
    rest_m = body_morphology.chest_metrics(
        canon["ctx"], {"verts": [list(v) for v in
                                 canon["ctx"]["verts"]]})
    # the mound genuinely resorbs (rest projection ~42 mm)
    assert rest_m["breast_projection_core_m"] > 0.030
    assert m["breast_projection_core_m"] < 0.004
    # no concavity: nothing sinks meaningfully BEHIND the wall
    assert m["cleavage_valley_m"] > -0.004
    # sternum does not collapse
    assert abs(m["sternum_y_mean"]
               - rest_m["sternum_y_mean"]) < 0.016


def test_positive_breast_volume_increases_projection(canon):
    body, _ = _morph(canon, {"breast_volume": 1.0})
    m = body_morphology.chest_metrics(canon["ctx"], body)
    rest_m = body_morphology.chest_metrics(
        canon["ctx"], {"verts": [list(v) for v in
                                 canon["ctx"]["verts"]]})
    assert (m["breast_projection_core_m"]
            > rest_m["breast_projection_core_m"] + 0.010)


def test_chest_fields_do_not_flip_faces(canon):
    from builder.v2 import face_audit
    rest = canon["ctx"]["verts"]
    for params in ({"breast_volume": -1.0}, {"breast_volume": 1.0},
                   {"breast_volume": -1.0, "chest_projection": 1.0,
                    "ribcage_width": 1.0, "shoulder_width": 1.0,
                    "waist_width": -1.0}):
        body, _ = _morph(canon, params)
        verts = [tuple(v) for v in body["verts"]]
        moved = {v for v in range(len(verts)) if verts[v] != rest[v]}
        for f in canon["ctx"]["faces"]:
            if not (set(f) & moved):
                continue
            _, n0 = face_audit.mesh_checks.face_area_normal(rest, f)
            _, n1 = face_audit.mesh_checks.face_area_normal(verts, f)
            assert (n0[0] * n1[0] + n0[1] * n1[1]
                    + n0[2] * n1[2]) >= 0.0


def test_chest_projection_moves_wall_and_mound_together(canon):
    body, _ = _morph(canon, {"chest_projection": 1.0})
    m = body_morphology.chest_metrics(canon["ctx"], body)
    rest_m = body_morphology.chest_metrics(
        canon["ctx"], {"verts": [list(v) for v in
                                 canon["ctx"]["verts"]]})
    # relative mound height barely changes: the plate carries both
    assert (abs(m["breast_projection_core_m"]
                - rest_m["breast_projection_core_m"]) < 0.006)
    # but the apex genuinely moved forward
    env = body_morphology.envelope_value("chest_projection", 1.0)
    assert (rest_m["apex_y_now"] - m["apex_y_now"]
            == pytest.approx(env, abs=0.004))


# ---------------------------------------------------------------------------
# Crotch / hip safety
# ---------------------------------------------------------------------------

def test_narrow_hips_preserve_the_crotch_gap(canon):
    body, _ = _morph(canon, {"hip_width": -1.0, "waist_width": -1.0,
                             "hip_depth": -1.0})
    battery = body_morphology.safety_battery(
        canon["base"], body, canon["lm"], canon["doc"], canon["sym"],
        canon["ctx"], with_weights=False, with_measure=False)
    names = {c["name"]: c for c in battery["checks"]}
    assert names["crotch_gap_preserved"]["ok"]
    assert names["protected_ring_pitch_invariance"]["ok"]


# ---------------------------------------------------------------------------
# Skeleton refit
# ---------------------------------------------------------------------------

def test_skeleton_refit_follows_the_morph(canon):
    fit0 = skeleton_fit.fit_skeleton(canon["base"], canon["lm"])
    body, _ = _morph(canon, {"shoulder_width": 1.0,
                             "thigh_length": 1.0})
    fit1 = skeleton_fit.fit_skeleton(body, canon["lm"])
    checks = skeleton_fit.validate_fit(body, fit1)
    assert [c["name"] for c in checks if not c["ok"]] == []
    sw = body_morphology.envelope_value("shoulder_width", 1.0)
    tl = body_morphology.envelope_value("thigh_length", 1.0)
    b0 = fit0["bones"]
    b1 = fit1["bones"]
    # shoulder joints move outward by the per-side half envelope
    assert (b1["UpperArm.L"]["head"][0] - b0["UpperArm.L"]["head"][0]
            == pytest.approx(sw / 2.0, abs=0.004))
    # hip joints ride up with thigh lengthening; knees stay
    assert (b1["UpperLeg.L"]["head"][2] - b0["UpperLeg.L"]["head"][2]
            == pytest.approx(tl, abs=0.002))
    assert (b1["LowerLeg.L"]["head"][2]
            == pytest.approx(b0["LowerLeg.L"]["head"][2], abs=0.002))
    # exact mirror survives
    assert b1["UpperArm.R"]["head"][0] == -b1["UpperArm.L"]["head"][0]


def test_joint_correspondence_wrists_ankles_neck(canon):
    body, _ = _morph(canon, {"forearm_length": 1.0,
                             "neck_length": 1.0})
    fit0 = skeleton_fit.fit_skeleton(canon["base"], canon["lm"])
    fit1 = skeleton_fit.fit_skeleton(body, canon["lm"])
    fa = body_morphology.envelope_value("forearm_length", 1.0)
    d = math.dist(fit1["bones"]["Hand.L"]["head"],
                  fit0["bones"]["Hand.L"]["head"])
    assert d == pytest.approx(fa, abs=0.004)
    nl = body_morphology.envelope_value("neck_length", 1.0)
    assert (fit1["bones"]["Head"]["head"][2]
            - fit0["bones"]["Head"]["head"][2]
            == pytest.approx(nl, abs=0.002))
    assert (fit1["bones"]["Foot.L"]["head"]
            == fit0["bones"]["Foot.L"]["head"])


# ---------------------------------------------------------------------------
# Weights: regeneration + the canonical byte-identity of the
# fingertip-instrument robustness correction
# ---------------------------------------------------------------------------

def test_canonical_weights_byte_identical_after_instrument_fix(canon):
    overrides = weights3.load_overrides()
    gen = weights3.generate(canon["base"], canon["lm"], canon["sym"],
                            overrides)
    committed = json.loads(
        (DATA_DIR / "weights.json").read_text(encoding="utf-8"))
    assert (base_data.canonical_json_bytes(gen["weights_doc"])
            == base_data.canonical_json_bytes(committed))


def test_fingertips_identical_with_and_without_landmarks(canon):
    verts = [tuple(v) for v in canon["base"]["verts"]]
    faces = [tuple(f) for f in canon["base"]["faces"]]
    adj = symmetry.vertex_adjacency(len(verts), faces)
    t0 = symmetry.find_fingertips(verts, adj)
    t1 = symmetry.find_fingertips(verts, adj, canon["lm"])
    assert t0 == t1
    # the frozen pins ARE what the landmark-free detector finds
    assert t0["left"] == symmetry.FROZEN_TIP_VERTS["left"]
    assert t0["right"] == symmetry.FROZEN_TIP_VERTS["right"]


def test_frozen_tips_stable_under_torso_morphs(canon):
    """The measured instrument failure: chest/shoulder morphs flipped
    the geodesic middle/ring tip to a neighboring vertex and shifted
    the digit weight masks. The landmark path must return the frozen
    pins on every morphed body."""
    verts = [tuple(v) for v in canon["base"]["verts"]]
    faces = [tuple(f) for f in canon["base"]["faces"]]
    adj = symmetry.vertex_adjacency(len(verts), faces)
    for params in ({"chest_projection": 0.5}, {"ribcage_width": 1.0},
                   {"shoulder_width": 1.0}, {"hand_scale": -1.0}):
        body, _ = _morph(canon, params)
        t = symmetry.find_fingertips(
            [tuple(v) for v in body["verts"]], adj, canon["lm"])
        assert t["left"] == symmetry.FROZEN_TIP_VERTS["left"]
        assert t["right"] == symmetry.FROZEN_TIP_VERTS["right"]


def test_posed_stretch_probes_under_ceiling_on_masculine(canon):
    body, _ = _morph(canon,
                     body_morphology.QA_VECTORS["qa_masculine_frame"])
    battery = body_morphology.safety_battery(
        canon["base"], body, canon["lm"], canon["doc"], canon["sym"],
        canon["ctx"], with_weights=True, with_measure=False)
    names = {c["name"]: c for c in battery["checks"]}
    assert names["posed_stretch_under_frozen_ceiling"]["ok"], \
        battery["pose_stretch"]
    assert set(battery["pose_stretch"]) == set(
        body_morphology.POSE_PROBES)


def test_weights_regenerate_green_on_stature_max(canon):
    body, _ = _morph(canon, {"torso_length": 1.0, "neck_length": 1.0,
                             "thigh_length": 1.0, "shin_length": 1.0})
    overrides = weights3.load_overrides()
    gen = weights3.generate(body, canon["lm"], canon["sym"],
                            overrides)
    checks = weights3.validate_weights(body, canon["sym"],
                                       gen["weights_doc"],
                                       canon["lm"])
    assert [c["name"] for c in checks if not c["ok"]] == []


# ---------------------------------------------------------------------------
# Stature META resolver
# ---------------------------------------------------------------------------

def test_stature_canonical_target_resolves_to_zero(canon):
    r = body_morphology.resolve_stature(
        body_morphology.CANONICAL_HEIGHT_M)
    assert all(abs(p) < 1e-9 for p in r["params"].values())


def test_stature_resolver_only_names_the_four_vertical_fields():
    r = body_morphology.resolve_stature(1.70)
    assert set(r["params"]) == set(body_morphology.STATURE_FIELDS)


def test_stature_reachable_target_generates_that_height(canon):
    r = body_morphology.resolve_stature(1.70)
    body, _ = _morph(canon, r["params"])
    got = max(v[2] for v in body["verts"])
    assert got == pytest.approx(1.70, abs=0.003)
    # NO hidden transverse scaling: widths untouched
    rest = body_audit.measure(canon["base"], canon["lm"])
    m = body_audit.measure(body, canon["lm"])
    assert (m["torso"]["hip_width_m"]
            == pytest.approx(rest["torso"]["hip_width_m"], abs=0.001))
    assert (m["torso"]["shoulder_surface_width_m"]
            == pytest.approx(rest["torso"]["shoulder_surface_width_m"],
                             abs=0.001))
    assert (m["arms"]["hand_length_m"]
            == pytest.approx(rest["arms"]["hand_length_m"],
                             abs=0.001))


def test_stature_shorter_target(canon):
    r = body_morphology.resolve_stature(1.58)
    body, _ = _morph(canon, r["params"])
    assert max(v[2] for v in body["verts"]) == pytest.approx(
        1.58, abs=0.003)


def test_stature_beeruz_2p1_is_reported_unreachable():
    with pytest.raises(body_morphology.BodyMorphologyError) as e:
        body_morphology.resolve_stature(2.1)
    msg = str(e.value)
    assert "UNREACHABLE" in msg
    assert "reachable range" in msg
    assert "overall_scale" in msg      # explicitly NOT used


def test_stature_leg_bias_is_validated():
    with pytest.raises(body_morphology.BodyMorphologyError):
        body_morphology.resolve_stature(1.70, leg_bias=1.5)


def test_stature_reach_matches_generated_extremes(canon):
    lo, hi = body_morphology.stature_reach()
    body, _ = _morph(canon, {f: 1.0
                             for f in body_morphology.STATURE_FIELDS})
    assert max(v[2] for v in body["verts"]) == pytest.approx(
        hi, abs=0.004)
    body, _ = _morph(canon, {f: -1.0
                             for f in body_morphology.STATURE_FIELDS})
    assert max(v[2] for v in body["verts"]) == pytest.approx(
        lo, abs=0.004)
