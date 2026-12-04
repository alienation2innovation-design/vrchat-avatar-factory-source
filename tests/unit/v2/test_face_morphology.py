"""M1B-S3 battery: the deterministic facial-morphology engine.

S3-A contracts (all preserved): neutral byte identity (vector 0 ==
canonical m1b-r8-face, byte for byte); determinism (double-run byte
identity); envelope validation errors (never clamps);
below-interface isolation; exact symmetry; topology/UV byte
identity; landmark + virtual-mandible recomputation; tamper STOP.

S3-B additions: the frozen face-morphology-1.0.0 BYTE-COMPATIBILITY
pins (any vector using only the six S3-A parameters must reproduce
the 1.0.0 geometry exactly); the full 28-field vocabulary; the
Rotate-about-axis proof (jaw_angle, reused by eye_slant); the
Normal-offset proof (cheek_fullness on smooth cheek skin, with the
anti-faceting gate); the deterministic risk-based interaction matrix
(79 vectors, all green); per-field sign-sanity; discovered-cliff
guard tests (field cliffs AND the measured subnasale interaction
cliff).
"""

from __future__ import annotations

import math

import pytest

from builder.v2 import (
    base_data,
    face_audit,
    face_landmarks,
    face_morphology,
    skeleton_fit,
)

# face-morphology-1.0.0 output hashes, captured on the S3-A commit
# (cd93691) BEFORE the S3-B expansion. 1.1.0 must reproduce these
# BYTE-identically for every vector that uses only the six S3-A
# parameters. Any mismatch is a STOP.
S3A_PINS = {
    "neutral": "86cc5e4810d27cb9260155f16c399e668ce3501707bb2c56df9ad4604bda29bd",
    "chin_projection_neg": "262a4b40ea0b436c921bb5d1ac549196c165da3b02a9bf9783e2d1ea367b3e8d",
    "chin_projection_pos": "ce3f3a8ae85b8935ab74a1e6f29f71e44b154f876c631ccb3da456a4a8b530f2",
    "head_height_neg": "23855cef000d1e89f6068052e3e18887c2a346cc00be5725577121f4077dd9cd",
    "head_height_pos": "f360906f2d69958d4901332b4098b81ee38f49dfebba18a5dbe1d1a0666ae36e",
    "head_width_neg": "fd42135a2cb80a4bfb7546f20943391e8ccd2e382ed3f010be3bb874500aea45",
    "head_width_pos": "b5be17706892a4760b4c60bcc8b7f4f8a00f54076fa83797063a6167f0f890e0",
    "jaw_width_neg": "ef92814a8db503d0196ae76fd041163c106e91cd9ec43db94b9f7dd97c050fbb",
    "jaw_width_pos": "106b38bb47020ae9c37059814b690dee0bd2e804db694ad3385a3ff8a1c9b63b",
    "lip_fullness_neg": "052a795478faa79a2e1fbbcb61bb400caf9e630389eba4bee601929afd6febd4",
    "lip_fullness_pos": "62c1fd3c80424f47e62082300fad988b96689e3ca3b434521f9395607d2b1b79",
    "nose_width_neg": "f744cc4d57fcb180c0c33166b17b3f93efc41458c9a74956fc07c3a3214fb900",
    "nose_width_pos": "9fbbe6bf5d0c923920e32398e139a31f3db7bd2b1190e1c5659b42c31f4e9248",
    "stress": "1c909553ed59bb7736de42c5242ac7dc63f28755d8eb424e40ddf61d057d8582",
}

S3B_FIELDS = (
    "head_depth", "cranium_shape", "face_length",
    "jaw_angle", "chin_width", "chin_length",
    "cheekbone_width", "cheekbone_projection", "cheek_fullness",
    "brow_height", "brow_depth",
    "eye_spacing", "eye_height", "eye_slant",
    "nose_length", "nose_projection", "bridge_height",
    "mouth_width", "lip_balance", "mouth_height", "philtrum_length",
    "neck_transition",
)
S3A_FIELDS = ("head_width", "head_height", "jaw_width",
              "chin_projection", "lip_fullness", "nose_width")


@pytest.fixture(scope="module")
def base():
    return base_data.load_base_body()


@pytest.fixture(scope="module")
def landmarks_v1():
    return base_data.load_landmarks()


@pytest.fixture(scope="module")
def sym():
    return base_data.load_symmetry_map()


@pytest.fixture(scope="module")
def face_doc():
    return face_landmarks.load_face_landmarks()


@pytest.fixture(scope="module")
def ctx(base, landmarks_v1, face_doc, sym):
    return face_morphology.build_context(base, landmarks_v1, face_doc,
                                         sym)


@pytest.fixture(scope="module")
def sweep(base, landmarks_v1, face_doc, sym, ctx):
    return face_morphology.run_sweep(base, landmarks_v1, face_doc, sym,
                                     ctx=ctx)


# ---------------------------------------------------------------------------
# Spec table / vocabulary
# ---------------------------------------------------------------------------


def test_version():
    assert face_morphology.FACE_MORPHOLOGY_VERSION == "face-morphology-1.1.0"
    assert face_audit.FACE_AUDIT_VERSION == "face-audit-1.2.0"


def test_spec_table_is_the_approved_28():
    assert sorted(face_morphology.PARAM_ORDER) == sorted(
        S3A_FIELDS + S3B_FIELDS)
    assert len(face_morphology.PARAM_ORDER) == 28
    assert "eye_size" not in face_morphology.PARAM_SPECS
    for name, spec in face_morphology.PARAM_SPECS.items():
        lo, hi = (spec["envelope_m"] if "envelope_m" in spec
                  else spec["envelope_deg"])
        assert lo < 0.0 < hi, name
        assert math.isfinite(lo) and math.isfinite(hi)
        assert "units" in spec and "anchor" in spec


def test_s3a_six_envelopes_unchanged():
    S = face_morphology.PARAM_SPECS
    assert S["head_width"]["envelope_m"] == (-0.008, 0.008)
    assert S["head_height"]["envelope_m"] == (-0.008, 0.010)
    assert S["jaw_width"]["envelope_m"] == (-0.0035, 0.0035)
    assert S["chin_projection"]["envelope_m"] == (-0.004, 0.006)
    assert S["lip_fullness"]["envelope_m"] == (-0.0012, 0.0025)
    assert S["nose_width"]["envelope_m"] == (-0.005, 0.005)


# ---------------------------------------------------------------------------
# 1.0.0 byte compatibility (STOP gate)
# ---------------------------------------------------------------------------


def test_s3a_vectors_byte_identical_to_1_0_0(landmarks_v1):
    """The frozen S3-A/S3-B contract: the engine over the r8 substrate
    (now the ARCHIVED m1b-r8 stage + its archived face landmarks) must
    reproduce the 1.0.0 output hashes byte-identically — any engine
    drift is a STOP. (The hashes cover the full r8-substrate mesh, so
    the test replays the archived stage; the same face displacements
    apply unchanged on the promoted lb1-r9-body, whose neutral
    identity and battery run in the canonical fixtures.)"""
    base8 = base_data.load_base_body(base_data.R8_STAGE_DIR)
    sym8 = base_data.load_symmetry_map(base_data.R8_STAGE_DIR)
    face_doc8 = face_landmarks.load_face_landmarks(
        base_data.R8_STAGE_DIR)
    ctx8 = face_morphology.build_context(base8, landmarks_v1,
                                         face_doc8, sym8)
    vectors = face_morphology.sweep_vectors()
    for name in face_morphology.S3A_VECTOR_NAMES:
        body, _ = face_morphology.morph(
            base8, landmarks_v1, face_doc8, sym8, vectors[name],
            ctx=ctx8)
        assert (base_data.canonical_mesh_hash(body)
                == S3A_PINS[name]), name


# ---------------------------------------------------------------------------
# Neutral identity + determinism
# ---------------------------------------------------------------------------


def test_neutral_vector_is_byte_identical_to_canonical(
        base, landmarks_v1, face_doc, sym, ctx):
    body, report = face_morphology.morph(
        base, landmarks_v1, face_doc, sym, {}, ctx=ctx)
    assert report["neutral"] is True
    assert report["moved_verts"] == 0
    assert (base_data.canonical_json_bytes(body)
            == base_data.canonical_json_bytes(base))


def test_neutral_fit_hash_equals_provenance_pin(
        base, landmarks_v1, face_doc, sym, ctx):
    body, _ = face_morphology.morph(
        base, landmarks_v1, face_doc, sym, {}, ctx=ctx)
    prov = base_data.load_provenance()
    fit = skeleton_fit.fit_skeleton(body, landmarks_v1)
    assert skeleton_fit.fit_hash(fit) == prov["skeleton_fit"]["fit_hash"]


def test_double_run_byte_identity_with_fresh_context(
        base, landmarks_v1, face_doc, sym, ctx):
    params = face_morphology.S3B_STRESS_VECTOR
    body1, _ = face_morphology.morph(
        base, landmarks_v1, face_doc, sym, params, ctx=ctx)
    body2, _ = face_morphology.morph(
        base, landmarks_v1, face_doc, sym, params)  # fresh context
    assert (base_data.canonical_json_bytes(body1)
            == base_data.canonical_json_bytes(body2))


# ---------------------------------------------------------------------------
# Envelope validation (errors, never clamps)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [
    {"jaw_width": 1.2},
    {"nose_width": -1.01},
    {"lip_fullness": float("nan")},
    {"head_width": float("inf")},
    {"chin_projection": "0.5"},
    {"head_height": True},
    {"jaw_angle": 1.5},
    {"eye_slant": -2.0},
    {"cheek_fullness": 1.0001},
    {"neck_transition": -1.5},
    {"eye_size": 0.5},          # S4-deferred: unknown here by design
    {"no_such_param": 1.0},
])
def test_out_of_envelope_is_an_error_not_a_clamp(
        base, landmarks_v1, face_doc, sym, ctx, bad):
    with pytest.raises(face_morphology.MorphologyError):
        face_morphology.morph(base, landmarks_v1, face_doc, sym, bad,
                              ctx=ctx)


def test_all_violations_reported_at_once():
    with pytest.raises(face_morphology.MorphologyError) as e:
        face_morphology.validate_params(
            {"jaw_width": 2.0, "jaw_angle": -3.0, "bogus": 1.0})
    msg = str(e.value)
    assert "jaw_width" in msg and "jaw_angle" in msg and "bogus" in msg


def test_envelope_bounds_are_inclusive():
    full = face_morphology.validate_params(
        {name: 1.0 for name in face_morphology.PARAM_ORDER})
    assert all(v == 1.0 for v in full.values())
    full = face_morphology.validate_params(
        {name: -1.0 for name in face_morphology.PARAM_ORDER})
    assert all(v == -1.0 for v in full.values())


def test_envelope_mapping_is_piecewise_linear():
    lo, hi = face_morphology.PARAM_SPECS["chin_projection"]["envelope_m"]
    assert face_morphology.envelope_value("chin_projection", 1.0) == hi
    assert face_morphology.envelope_value("chin_projection", -1.0) == lo
    assert face_morphology.envelope_value("chin_projection", 0.0) == 0.0
    dlo, dhi = face_morphology.PARAM_SPECS["jaw_angle"]["envelope_deg"]
    assert face_morphology.envelope_value("jaw_angle", 1.0) == dhi
    assert face_morphology.envelope_value("jaw_angle", -1.0) == dlo


# ---------------------------------------------------------------------------
# The interaction matrix (neutral + 56 singles + 20 groups + 2 stress)
# ---------------------------------------------------------------------------


def test_sweep_covers_the_pinned_matrix(sweep):
    names = set(sweep)
    assert "neutral" in names and "stress" in names
    assert "s3b_stress" in names
    for p in face_morphology.PARAM_ORDER:
        assert f"{p}_neg" in names and f"{p}_pos" in names
    for g in face_morphology.GROUP_VECTORS:
        assert g in names
    assert len(names) == 1 + 2 * 28 + len(
        face_morphology.GROUP_VECTORS) + 2
    assert len(face_morphology.GROUP_VECTORS) == 20


def test_sweep_all_vectors_pass_the_full_battery(sweep):
    failing = {name: entry["failed"] for name, entry in sweep.items()
               if not entry["ok"]}
    assert failing == {}


def test_sweep_neutral_confirms_byte_identity(sweep):
    assert sweep["neutral"]["byte_identical_to_canonical"] is True


def test_s3b_stress_moves_real_geometry(sweep):
    r = sweep["s3b_stress"]["report"]
    assert r["moved_verts"] > 3000
    assert r["max_displacement_m"] > 0.010


# ---------------------------------------------------------------------------
# Isolation / symmetry / identity contracts (direct, on the s3b stress)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def stress_body(base, landmarks_v1, face_doc, sym, ctx):
    body, _ = face_morphology.morph(
        base, landmarks_v1, face_doc, sym,
        face_morphology.S3B_STRESS_VECTOR, ctx=ctx)
    return body


def test_below_interface_bytes_identical(base, stress_body, ctx):
    domain = ctx["domain_set"]
    for v in range(len(base["verts"])):
        if v not in domain:
            assert stress_body["verts"][v] == base["verts"][v]


def test_ring_itself_never_moves(base, stress_body, ctx):
    for v in ctx["ring"]:
        assert stress_body["verts"][v] == base["verts"][v]


def test_v1_neck_base_verts_never_move(base, stress_body,
                                       landmarks_v1):
    # the frozen skelfit Neck/UpperChest joints derive from these
    for v in landmarks_v1["sets"]["neck_base"]:
        assert stress_body["verts"][v] == base["verts"][v]


def test_exact_symmetry_and_canonical_battery(stress_body, sym):
    checks = base_data.validate_base_body(stress_body, sym)
    assert [c["name"] for c in checks if not c["ok"]] == []


def test_topology_and_uv_bytes_identical(base, stress_body):
    assert (base_data.canonical_json_bytes(stress_body["faces"])
            == base_data.canonical_json_bytes(base["faces"]))
    assert (base_data.canonical_json_bytes(stress_body["uv"])
            == base_data.canonical_json_bytes(base["uv"]))


def test_canonical_base_object_not_mutated(base):
    prov = base_data.load_provenance()
    assert (base_data.canonical_mesh_hash(base)
            == prov["canonical"]["canonical_mesh_hash"])


# ---------------------------------------------------------------------------
# Landmark / virtual-mandible recomputation
# ---------------------------------------------------------------------------


def test_mandible_frame_recomputes_and_stays_exact(face_doc,
                                                   stress_body):
    fr = face_morphology.recompute_frames(face_doc, stress_body)
    assert fr["exactly_mirrored"] is True
    assert fr["non_degenerate"] is True
    assert fr["axis_plus_x"] is True
    assert fr["mandible_frame"]["mandible_center"][0] == 0.0
    assert fr["mandible_frame"]["hinge_l"][0] > 0.0


def test_jaw_fields_widen_the_hinge_span(sweep):
    rest = sweep["neutral"]["frames"]["span_m"]
    assert (sweep["jaw_width_pos"]["frames"]["span_m"] >= rest
            >= sweep["jaw_width_neg"]["frames"]["span_m"])
    # jaw_angle rotates ABOUT the hinge: the frame must stay put
    assert abs(sweep["jaw_angle_pos"]["frames"]["span_m"] - rest) < 0.002


def test_neutral_frame_matches_committed_artifact(face_doc, base):
    fr = face_morphology.recompute_frames(face_doc, base)
    committed = face_doc["mandible_frame"]
    assert fr["mandible_frame"]["hinge_l"] == committed["hinge_l"]
    assert fr["mandible_frame"]["hinge_r"] == committed["hinge_r"]


# ---------------------------------------------------------------------------
# Primitive proofs
# ---------------------------------------------------------------------------


def test_rotate_proof_jaw_angle(sweep):
    """The Rotate primitive: jaw_angle at both bounds passes the FULL
    battery (corners/chains identical, cavity, mandible frame, neck,
    audit green — all inside the battery) and swings the gonial arc
    in the commanded direction."""
    assert sweep["jaw_angle_pos"]["ok"] and sweep["jaw_angle_neg"]["ok"]
    rest = sweep["neutral"]["descriptors"]["raw"]["bigonial_width_m"]
    assert (sweep["jaw_angle_pos"]["descriptors"]["raw"]
            ["bigonial_width_m"] > rest
            > sweep["jaw_angle_neg"]["descriptors"]["raw"]
            ["bigonial_width_m"])


def test_rotate_reuse_eye_slant(sweep, base, landmarks_v1, face_doc,
                                sym, ctx):
    """eye_slant reuses the proven Rotate helper on the rigid socket
    assembly: battery green at both bounds, and the canthal tilt
    moves the outer corner against the inner corner as commanded."""
    assert sweep["eye_slant_pos"]["ok"] and sweep["eye_slant_neg"]["ok"]
    body, _ = face_morphology.morph(
        base, landmarks_v1, face_doc, sym, {"eye_slant": 1.0}, ctx=ctx)
    sets = face_doc["sets"]
    outer = sets["eye_outer_corner.L"][0]
    inner = sets["eye_inner_corner.L"][0]
    tilt0 = (base["verts"][outer][2] - base["verts"][inner][2])
    tilt1 = (body["verts"][outer][2] - body["verts"][inner][2])
    assert tilt1 > tilt0


def test_normal_offset_proof_cheek_fullness(sweep):
    """The Normal-offset primitive on smooth cheek skin: battery green
    at both bounds INCLUDING the anti-faceting gate over the cheek
    core (smooth-rest edges bounded), symmetry exact (in the
    canonical battery), and the cheek surface moves along its
    normals."""
    for vec in ("cheek_fullness_pos", "cheek_fullness_neg"):
        entry = sweep[vec]
        assert entry["ok"], entry["failed"]
        gate = [c for c in entry["checks"]
                if c["name"] == "cheek_dihedral_change_bounded"]
        assert gate and gate[0]["ok"]
        assert gate[0]["actual"] <= face_morphology.DIHEDRAL_CHANGE_MAX_DEG


def test_cheek_fullness_moves_along_normals(base, landmarks_v1,
                                            face_doc, sym, ctx):
    body, _ = face_morphology.morph(
        base, landmarks_v1, face_doc, sym, {"cheek_fullness": 1.0},
        ctx=ctx)
    core = [v for v, w in ctx["roi"]["cheek_fullness"].items()
            if w >= 0.9]
    # +fullness pushes the cheek outward: the mean y of the core
    # moves forward (-y) because cheek normals face front-lateral
    y0 = math.fsum(base["verts"][v][1] for v in core) / len(core)
    y1 = math.fsum(body["verts"][v][1] for v in core) / len(core)
    assert y1 < y0


# ---------------------------------------------------------------------------
# Descriptor sign-sanity
# ---------------------------------------------------------------------------


def _raw(sweep, vec, key):
    return sweep[vec]["descriptors"]["raw"][key]


@pytest.mark.parametrize("field,key", [
    ("head_width", "head_width_m"),
    ("head_depth", "head_depth_m"),
    ("head_height", "head_height_m"),
    ("cranium_shape", "cranium_depth_m"),
    ("face_length", "face_height_m"),
    ("jaw_width", "bigonial_width_m"),
    ("chin_length", "chin_height_m"),
    ("cheekbone_width", "bizygomatic_width_m"),
    ("eye_spacing", "interocular_m"),
    ("nose_width", "nose_width_m"),
    ("nose_length", "nose_length_m"),
    ("nose_projection", "nose_projection_m"),
    ("mouth_width", "mouth_width_m"),
])
def test_descriptor_sign_sanity(sweep, field, key):
    assert (_raw(sweep, f"{field}_pos", key)
            > _raw(sweep, "neutral", key)
            > _raw(sweep, f"{field}_neg", key))


def test_mouth_height_moves_the_philtrum_descriptor(sweep):
    # + raises the mouth toward the nose: philtrum proxy shrinks
    assert (_raw(sweep, "mouth_height_pos", "philtrum_length_m")
            < _raw(sweep, "neutral", "philtrum_length_m")
            < _raw(sweep, "mouth_height_neg", "philtrum_length_m"))


def test_chin_projection_moves_the_menton_forward(sweep):
    assert (sweep["chin_projection_pos"]["menton_y"]
            < sweep["neutral"]["menton_y"]
            < sweep["chin_projection_neg"]["menton_y"])


def test_lip_fullness_moves_the_margins_forward(sweep):
    assert (sweep["lip_fullness_pos"]["seam_y"]
            < sweep["neutral"]["seam_y"]
            < sweep["lip_fullness_neg"]["seam_y"])


def test_geometric_sign_sanity(base, landmarks_v1, face_doc, sym, ctx):
    """Fields whose identity effect the frozen frontal descriptor
    vector cannot see (profile/local): direct geometric checks."""
    sets = face_doc["sets"]
    rest = ctx["verts"]

    def morphed(params):
        body, _ = face_morphology.morph(base, landmarks_v1, face_doc,
                                        sym, params, ctx=ctx)
        return [tuple(v) for v in body["verts"]]

    def mean(vv, idx, axis):
        return math.fsum(vv[v][axis] for v in idx) / len(idx)

    brow = sets["brow_mid.L"]
    assert (mean(morphed({"brow_height": 1.0}), brow, 2)
            > mean(rest, brow, 2)
            > mean(morphed({"brow_height": -1.0}), brow, 2))
    assert (mean(morphed({"brow_depth": 1.0}), brow, 1)
            < mean(rest, brow, 1))          # + = forward = -y
    cbone = sets["cheekbone.L"]
    assert (mean(morphed({"cheekbone_projection": 1.0}), cbone, 1)
            < mean(rest, cbone, 1))
    lids = sets["eyelid_upper.L"] + sets["eyelid_lower.L"]
    assert (mean(morphed({"eye_height": 1.0}), lids, 2)
            > mean(rest, lids, 2))
    bridge = sets["nose_bridge"]
    assert (mean(morphed({"bridge_height": 1.0}), bridge, 1)
            < mean(rest, bridge, 1))
    chin_core = [v for v, w in ctx["roi"]["chin_width"].items()
                 if w >= 0.9]
    assert (max(morphed({"chin_width": 1.0})[v][0] for v in chin_core)
            > max(rest[v][0] for v in chin_core))
    up = sets["lip_upper_center"]
    lo = sets["lip_lower_center"]
    vv = morphed({"lip_balance": 1.0})
    assert ((mean(vv, up, 1) - mean(vv, lo, 1))
            < (mean(rest, up, 1) - mean(rest, lo, 1)))
    phil = sets["philtrum"]
    assert (max(morphed({"philtrum_length": 1.0})[v][2] for v in phil)
            > max(rest[v][2] for v in phil))
    neck = [v for v, w in ctx["roi"]["neck_transition"].items()
            if w >= 0.5]
    assert neck, "neck ROI unexpectedly empty"
    assert (max(morphed({"neck_transition": 1.0})[v][0] for v in neck)
            > max(rest[v][0] for v in neck))


# ---------------------------------------------------------------------------
# Guard tests at the discovered cliffs
# ---------------------------------------------------------------------------


def _battery_beyond_envelope(base, landmarks_v1, face_doc, sym, ctx,
                             raw):
    verts = face_morphology._compose(ctx, raw)
    body = dict(base)
    body["verts"] = verts
    try:
        result = face_morphology.safety_battery(
            base, body, landmarks_v1, face_doc, sym, ctx,
            active_fields=set(raw))
    except Exception:
        return False  # the instruments refuse the geometry: gated
    return result["ok"]


def test_lip_fullness_cliff_is_outside_the_envelope(
        base, landmarks_v1, face_doc, sym, ctx):
    """The DISCOVERED lip cliff: -3 mm flips faces (the roll band
    crushes against the static bag). The -1.2 mm envelope sits 2.5x
    inside it."""
    assert _battery_beyond_envelope(
        base, landmarks_v1, face_doc, sym, ctx,
        {"lip_fullness": -0.003}) is False


def test_nose_width_cliff_is_outside_the_envelope(
        base, landmarks_v1, face_doc, sym, ctx):
    """The DISCOVERED nose cliff: -24 mm of nose width destabilizes
    the nostril aperture membership."""
    ratio = -0.024 / ctx["rest_nose_width"]
    assert _battery_beyond_envelope(
        base, landmarks_v1, face_doc, sym, ctx,
        {"nose_width": ratio}) is False


def test_cheek_fullness_positive_cliff(
        base, landmarks_v1, face_doc, sym, ctx):
    """The DISCOVERED cheek cliff: at +3 mm the steepening nasolabial
    fold crosses the 45-degree detector and merges into the measured
    seam component. The +2 mm envelope sits inside it."""
    assert _battery_beyond_envelope(
        base, landmarks_v1, face_doc, sym, ctx,
        {"cheek_fullness": 0.003}) is False


def test_cheek_fullness_negative_cliff(
        base, landmarks_v1, face_doc, sym, ctx):
    """The DISCOVERED gaunt cliff: at -2 mm the compression pulls
    extra poles inside the ratified 8 mm commissure budget ball. The
    -1.5 mm envelope sits inside it."""
    assert _battery_beyond_envelope(
        base, landmarks_v1, face_doc, sym, ctx,
        {"cheek_fullness": -0.002}) is False


def test_subnasale_interaction_cliff_is_detected(
        base, landmarks_v1, face_doc, sym, ctx):
    """The MEASURED interaction cliff: the full 28-field stack with
    mouth_height at its UPPER bound (mouth up + nose long/projected +
    philtrum compressed + face_length) flips micro-faces at the
    subnasale crossroads. The authored S3B stress vector runs
    mouth_height at its lower bound instead; this guard proves the
    battery detects the cliff combination."""
    params = dict(face_morphology.S3B_STRESS_VECTOR,
                  mouth_height=1.0)
    body, _ = face_morphology.morph(base, landmarks_v1, face_doc, sym,
                                    params, ctx=ctx)
    result = face_morphology.safety_battery(
        base, body, landmarks_v1, face_doc, sym, ctx,
        active_fields={n for n, p in params.items() if p != 0.0})
    assert result["ok"] is False
    assert "no_face_flips_vs_rest" in [
        c["name"] for c in result["checks"] if not c["ok"]]


# ---------------------------------------------------------------------------
# Tamper STOP
# ---------------------------------------------------------------------------


def test_tampered_base_is_refused(base, landmarks_v1, face_doc, sym):
    tampered = dict(base)
    tampered["verts"] = [list(v) for v in base["verts"]]
    tampered["verts"][0][0] += 0.001
    with pytest.raises(face_morphology.MorphologyError):
        face_morphology.build_context(tampered, landmarks_v1, face_doc,
                                      sym)
