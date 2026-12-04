"""AF-R2 — `kairo-head-1.0.0`.

The contracts this head must not be allowed to break silently: the
exact weld to the frozen 54-vertex neck interface, closed-manifold
topology, EXACT bilateral symmetry everywhere the crown is not,
determinism, and the crown's asymmetry as a MEASURED departure rather
than a tolerance.

Two things here are deliberately unusual and both exist because this
repo has been burned:

  - THE ELLIPSOID CONTROL. `test_the_lofted_surface_is_not_a_slab`
    builds a second head from ellipsoid cross-sections and proves the
    measurement rejects it. `feline-head-1.0.0` and `1.1.0` both
    passed their suites and were both rejected at the visual gate for
    being smooth slabs. A test that has never failed has never been
    tested.
  - THE ZERO RUNG. At `crown_asymmetry == 0` the entire head,
    including the crown, is bit-for-bit bilaterally symmetric. That is
    what makes the crown's departure measurable: any asymmetry this
    head has is the crown's, and nothing else contributes.
"""

from __future__ import annotations

import math

import pytest

from builder.v2 import (
    base_data,
    body_landmarks,
    kairo_anatomy as ka,
    kairo_head as kh,
    mesh_checks,
)


@pytest.fixture(scope="module")
def interface():
    """The FROZEN canonical neck-interface frame.

    Read straight from the tracked body-landmark document rather than
    morphed out of another avatar's approved body vector: the ring and
    its traversal are the contract this head welds to, and Kairo must
    not inherit Lord Beeruz's body selection to be built.
    """
    doc = body_landmarks.load_body_landmarks()
    return doc["derived_frames"]["neck_interface"]


@pytest.fixture(scope="module")
def head(interface):
    return kh.build_head(interface)


# ---------------------------------------------------------------------
# Versions and provenance
# ---------------------------------------------------------------------

def test_versions_and_milestone(head):
    assert kh.KAIRO_HEAD_VERSION == "kairo-head-1.0.0"
    assert kh.MILESTONE == "AF-R2"
    assert head["version"] == kh.KAIRO_HEAD_VERSION
    assert head["anatomy"] == ka.ANATOMY_VERSION
    assert head["reference_generation"] == "kairo-ref-f282bfcbb5d452b9"


def test_the_module_is_free_of_blender_and_randomness():
    """Pure deterministic math is a contract, not a habit."""
    import inspect
    source = inspect.getsource(kh) + inspect.getsource(ka)
    for banned in ("import bpy", "import random", "bmesh",
                   "time.time", "uuid"):
        assert banned not in source, banned


# ---------------------------------------------------------------------
# The weld contract
# ---------------------------------------------------------------------

def test_head_base_row_is_the_interface_ring(head, interface):
    """Row 0 of the lattice IS the frozen interface ring, in the frozen
    traversal — the weld is exact BY CONSTRUCTION, not by tolerance."""
    slots = head["interface_slots"]
    assert len(slots) == kh.MERIDIANS == 54
    for k, index in enumerate(slots):
        expected = interface["positions"][kh.k_to_j(k)]
        assert head["verts"][index] == tuple(expected), k


def test_head_boundary_is_only_the_weld_ring(head):
    boundary = mesh_checks.boundary_edges(head["faces"])
    assert len(boundary) == kh.MERIDIANS
    assert ({v for edge in boundary for v in edge}
            == set(head["interface_slots"]))


def test_the_head_refuses_a_wrong_width_interface(interface):
    broken = dict(interface)
    broken["ring_ordered"] = list(interface["ring_ordered"])[:-1]
    with pytest.raises(kh.KairoHeadError):
        kh.build_head(broken)


def test_the_meridian_map_round_trips():
    for k in range(kh.MERIDIANS):
        assert kh.meridian_k(kh.k_to_j(k)) == k
        assert kh.station_t(k) == kh.station_t(kh.mirror_k(k))
    assert kh.station_t(0) == 0.0
    assert kh.station_t(kh.HALF) == 1.0


# ---------------------------------------------------------------------
# Topology
# ---------------------------------------------------------------------

def test_the_head_passes_the_mesh_battery(head):
    checks = {c["name"]: c for c in mesh_checks.validate_body_mesh(
        head["verts"], head["faces"], expected_boundary_edges=54)}
    for name in ("single_connected_component", "declared_boundary_edges",
                 "manifold_edges", "consistent_winding",
                 "no_duplicate_vertices", "no_zero_area_faces",
                 "positive_signed_volume"):
        assert checks[name]["ok"], (name, checks[name])


def test_dihedral_stays_at_or_below_the_canonical_body(head):
    """The 85-degree bound is M0 fixture lineage and the CANONICAL
    BODY ITSELF exceeds it, at oral-cavity and nostril folds. The
    standard `test_feline_head.py` established is therefore "at or
    below the body you are built on", and Kairo is held to that same
    standard rather than to a new one invented for this lane.

    A thin ear shell legitimately folds to nearly 180 degrees at its
    edge; so does the canonical body's own mouth.
    """
    base = base_data.load_base_body()
    canonical = mesh_checks.max_dihedral_deg(base["verts"],
                                             base["faces"])
    assert canonical > mesh_checks.MAX_DIHEDRAL_DEG   # the known state
    measured = mesh_checks.max_dihedral_deg(head["verts"],
                                            head["faces"])
    assert measured <= canonical, (measured, canonical)


def test_no_sliver_faces(head):
    """A regression guard. Lofting the crown spurs on the rim's own
    raw angles clustered adjacent ring vertices and produced 3.4e-9
    m^2 triangles at the tips; respacing the angles by rank fixed it.
    """
    assert mesh_checks.min_face_area(head["verts"],
                                     head["faces"]) > 1.0e-8


# ---------------------------------------------------------------------
# SYMMETRY — exact everywhere except the crown
# ---------------------------------------------------------------------

def test_the_head_lattice_mirrors_are_exact(head):
    """The authored +x half and its mirror agree EXACTLY, meridian by
    meridian, on every lattice row. Not within a tolerance: `k > HALF`
    is written as the negation of `k <= HALF`."""
    for row in head["grid_rows"]:
        for k in range(1, kh.HALF):
            left, right = row[k], row[kh.mirror_k(k)]
            if left is None or right is None:
                continue
            lx, ly, lz = head["verts"][left]
            rx, ry, rz = head["verts"][right]
            assert (rx, ry, rz) == (-lx, ly, lz), k


def test_everything_except_the_crown_is_exactly_symmetric(head):
    """Skull, eyes, mouth and ears: every off-centre vertex has an
    exact mirror partner."""
    assert kh.symmetry_violations(head) == []


def test_the_centreline_is_exactly_on_the_axis(head):
    centreline = [v for v in head["verts"] if v[0] == 0.0]
    assert len(centreline) > 0


def test_the_crown_is_the_only_asymmetry(head):
    """Including the crown, the head IS asymmetric — and that is the
    character, not a defect. This pins that the crown is the sole
    source: excluding it, symmetry is exact."""
    with_crown = kh.symmetry_violations(head, include_crown=True)
    without = kh.symmetry_violations(head)
    assert without == []
    assert len(with_crown) > 0
    crown = {i for i, r in enumerate(head["regions"])
             if r in kh.CROWN_REGIONS}
    assert set(with_crown) <= crown


def test_the_smug_mouth_did_not_become_a_permanent_asymmetry(head):
    """The canon asks for "a faint smug set". If that had been
    authored as one raised corner it would show up here as a
    non-crown asymmetry — and no blendshape could ever undo it."""
    lip = {i for i, r in enumerate(head["regions"])
           if r in (kh.REGION_LIP, kh.REGION_ORAL)}
    assert lip
    assert not (set(kh.symmetry_violations(head, include_crown=True))
                & lip)
    left = head["metadata"]["mouth"]["corner_left"]
    right = head["metadata"]["mouth"]["corner_right"]
    assert left[0] == pytest.approx(-right[0], abs=1e-9)
    assert left[2] == pytest.approx(right[2], abs=1e-9)


# ---------------------------------------------------------------------
# THE ELLIPSOID CONTROL — a test that would fail on a slab
# ---------------------------------------------------------------------

def _lofted_midline(interface, params=None):
    """(z, y) up the BUILT surface's front centreline.

    Read off `build_rows` rather than off the finished vertex list
    because the mouth patch removes the midline vertices it spans.
    This is still the real lofted surface: it is what the lattice is
    built from, and it is where the interpolation and easing could
    have smoothed the authored planes away.
    """
    rows, labels = kh.build_rows(interface, {**kh.PARAMS,
                                             **(params or {})})
    return [(row[0][2], row[0][1]) for row in rows]


def _reversals(profile, z_floor):
    signs = []
    trimmed = [pt for pt in profile if pt[0] >= z_floor]
    for i in range(len(trimmed) - 1):
        delta = trimmed[i + 1][1] - trimmed[i][1]
        if abs(delta) < 1e-9:
            continue
        signs.append(1 if delta > 0 else -1)
    return sum(1 for i in range(len(signs) - 1)
               if signs[i] != signs[i + 1])


def test_the_lofted_surface_is_not_a_slab(interface, monkeypatch):
    """THE TEST THAT COST TWO REJECTED HEADS.

    It is not enough for the CONTRACT to contain planes — the loft
    could interpolate them away. This measures the surface the builder
    actually produces, and then rebuilds the same head from ELLIPSOID
    cross-sections and shows the measurement rejects it.

    The control is not a strawman: it is generated by
    `test_kairo_anatomy.ellipsoid_sections()`, which keeps every
    level's exact authored max half-width and Kairo's exact overall
    depth, and smooths away only the anatomy.
    """
    from test_kairo_anatomy import ellipsoid_sections

    floor = ka.LEVELS["chin"]
    kairo = _reversals(_lofted_midline(interface), floor)

    monkeypatch.setattr(ka, "SECTIONS", ellipsoid_sections())
    slab = _reversals(_lofted_midline(interface), floor)

    assert kairo >= 5, kairo
    assert slab <= 1, slab
    assert kairo >= slab + 4, (kairo, slab)


def test_the_built_brow_cheek_and_chin_survive_the_loft(interface):
    """Named planes, measured on the lofted surface rather than in the
    table. Piecewise-linear station interpolation is what keeps an
    authored plane a plane; an easing that rounded it away would show
    up here."""
    rows, labels = kh.build_rows(interface, dict(kh.PARAMS))
    by_label = {}
    for row, label in zip(rows, labels):
        by_label.setdefault(label, row)

    # the glabella stands forward of the nasion: a real brow ridge
    assert by_label["brow"][0][1] < by_label["nasion"][0][1] - 0.003
    # the nose tip stands forward of the subnasal below it
    assert (by_label["nose_tip"][0][1]
            < by_label["subnasal"][0][1] - 0.015)
    # the chin stands forward of the jaw angle below it
    assert (by_label["chin"][0][1]
            < by_label["jaw_angle"][0][1] - 0.004)
    # the medial orbit is a HOLLOW on the built surface
    eye = by_label["eye"]
    bridge, canthus, orbital = eye[2], eye[4], eye[7]
    span = orbital[0] - bridge[0]
    frac = (canthus[0] - bridge[0]) / span
    chord = bridge[1] + (orbital[1] - bridge[1]) * frac
    assert canthus[1] > chord + 0.002, (canthus[1], chord)


# ---------------------------------------------------------------------
# THE CROWN — GD-K-4 as a ladder, not an answer
# ---------------------------------------------------------------------

def test_zero_asymmetry_is_a_bit_for_bit_mirror(interface):
    """The zero rung. Everything else about the crown's measurability
    rests on this being EXACT."""
    head = kh.build_head(interface, {"crown_asymmetry": 0.0})
    assert kh.symmetry_violations(head, include_crown=True) == []
    assert head["metadata"]["crown"]["tip_divergence_mm"] == 0.0


def test_the_crown_departs_by_a_measured_amount_not_a_tolerance(head):
    crown = kh.crown_report(head)
    assert crown["tip_divergence_mm"] > 5.0
    assert crown["asymmetry"] == ka.CROWN_ASYMMETRY_DEFAULT
    for spur in crown["per_spur"]:
        assert spur["tip_divergence_mm"] > 0.0
        assert spur["length_ratio_dominant_over_recessive"] > 1.0


def test_the_dominant_side_is_the_characters_right(head):
    """-x is the character's right. The growths on that side must
    actually be the longer ones, or the sign convention is wrong in
    a way no render would make obvious."""
    crown = kh.crown_report(head)
    assert crown["dominant_side"] == "character_right"
    assert crown["dominant_side_x_sign"] == -1.0
    for left, right in zip(crown["spurs"]["L"], crown["spurs"]["R"]):
        assert right["length_m"] > left["length_m"], left["name"]
        assert right["tip_point"][0] < 0.0
        assert left["tip_point"][0] > 0.0


def test_the_crown_sits_above_the_hairline(head):
    """"Seated behind and above the hairline" — every crown vertex is
    above the forehead level, in head-local z."""
    origin_z = head["verts"][head["interface_slots"][0]][2]
    doc = body_landmarks.load_body_landmarks()
    weld_z = doc["derived_frames"]["neck_interface"]["centroid"][2]
    crown_z = [head["verts"][i][2] - weld_z
               for i, r in enumerate(head["regions"])
               if r in kh.CROWN_REGIONS]
    assert crown_z
    assert min(crown_z) > ka.LEVELS["forehead"] - 0.01
    assert origin_z == pytest.approx(weld_z, abs=0.05)


def test_the_ladder_is_distinct_and_monotonically_ordered(interface):
    """What a render lane consumes: five candidates that are genuinely
    different and genuinely ordered, so the pictures Gary is shown
    span subtle to pronounced in a defensible sequence."""
    builds = kh.crown_ladder_builds(interface)
    assert len(builds) == len(ka.CROWN_LADDER)

    divergences = [b["tip_divergence_mm"] for b in builds]
    assert divergences == sorted(divergences)
    assert len(set(divergences)) == len(divergences)
    for i in range(len(divergences) - 1):
        # meaningfully different, not just different in the 9th place
        assert divergences[i + 1] - divergences[i] > 1.0

    # every rung is a genuinely different mesh
    fingerprints = {tuple(b["head"]["verts"]) for b in builds}
    assert len(fingerprints) == len(builds)


def test_every_rung_of_the_ladder_is_a_valid_mesh(interface):
    """A candidate that cannot be built is not a candidate. The
    pronounced end is where surgery is most likely to fold."""
    for build in kh.crown_ladder_builds(interface):
        head = build["head"]
        checks = {c["name"]: c for c in mesh_checks.validate_body_mesh(
            head["verts"], head["faces"], expected_boundary_edges=54)}
        for name in ("single_connected_component", "manifold_edges",
                     "consistent_winding", "no_duplicate_vertices",
                     "declared_boundary_edges",
                     "positive_signed_volume"):
            assert checks[name]["ok"], (build["id"], name)
        assert kh.symmetry_violations(head) == [], build["id"]


def test_the_ladder_changes_shape_without_changing_topology(interface):
    """The rungs are directly comparable pictures: same vertex count,
    same faces, only positions move. A ladder whose topology jumped
    between rungs would be comparing different models."""
    builds = kh.crown_ladder_builds(interface)
    first = builds[0]["head"]
    for build in builds[1:]:
        assert build["head"]["faces"] == first["faces"], build["id"]
        assert (len(build["head"]["verts"])
                == len(first["verts"])), build["id"]


def test_this_lane_did_not_answer_gd_k_4(head):
    """The lane converts a blocked decision into a picture. Anything
    that reads as an answer is a boundary violation."""
    crown = kh.crown_report(head)
    assert crown["decision"] == "GD-K-4"
    assert crown["decided"] is False
    assert "OPEN" in crown["decision_status"]
    assert kh.CROWN_ASYMMETRY_DECIDED is False
    assert len(crown["ladder"]) >= 3


def test_an_out_of_range_crown_magnitude_is_refused(interface):
    for bad in (-0.5, 1.5):
        with pytest.raises(ValueError):
            kh.build_head(interface, {"crown_asymmetry": bad})


# ---------------------------------------------------------------------
# Features the later lanes consume
# ---------------------------------------------------------------------

def test_the_eyes_have_real_lid_rings_over_a_real_socket(head):
    for side in ("L", "R"):
        eye = head["metadata"]["eyes"][side]
        assert len(eye["lid_rings"]) == ka.EYE["lid_rings"]
        assert eye["aperture_vertex_count"] > 8
        assert len(eye["socket_rings"]) == 2
        assert eye["socket_depth_m"] > 0.0
        # the lids are CONCENTRIC LOOPS, so every ring is the same
        # width as the aperture — that is what lets them blink
        for ring in eye["lid_rings"]:
            assert len(ring) == eye["aperture_vertex_count"]


def test_the_eyes_slant_outward_and_upward(head):
    """A sharp masculine eye, not a slit and not a soft feline
    almond: the outer canthus sits above the inner one."""
    for side in ("L", "R"):
        eye = head["metadata"]["eyes"][side]
        assert eye["slant_deg"] == ka.EYE["slant_deg"]
        assert eye["outer_canthus"][2] > eye["inner_canthus"][2]
        assert abs(eye["outer_canthus"][0]) > abs(
            eye["inner_canthus"][0])


def test_the_mouth_is_a_real_closed_oral_cavity(head):
    mouth = head["metadata"]["mouth"]
    assert len(mouth["lip_rings"]) == ka.MOUTH["lip_rings"]
    assert len(mouth["cavity_rings"]) == 2
    assert mouth["cavity_depth_m"] > 0.0
    assert isinstance(mouth["cavity_back"], int)


def test_the_ears_are_long_pointed_and_swept_back(head):
    for side in ("L", "R"):
        ear = head["metadata"]["ears"][side]
        assert ear["length_m"] > 0.06
        assert ear["sweep_over_rise"] > 1.0
        assert len(ear["pierce_anchor_vertices"]) == 3
        # swept BACK: the tip is behind the base (forward is -y)
        assert ear["tip_point"][1] > ear["base_centre"][1]
        # and above it
        assert ear["tip_point"][2] > ear["base_centre"][2]


def test_the_ear_drop_side_is_left_open(head):
    """Only one ear carries a chain drop in the sheets and which ear
    is ambiguity K2-A7. Both ears carry anchors so either answer is
    buildable without re-authoring."""
    for side in ("L", "R"):
        ear = head["metadata"]["ears"][side]
        assert "K2-A7" in ear["ear_drop"]
        assert ear["pierce_anchor_vertices"]


def test_semantic_regions_cover_the_head(head):
    assert len(head["regions"]) == len(head["verts"])
    present = set(head["regions"])
    for required in (kh.REGION_JAW, kh.REGION_CHIN, kh.REGION_NOSE,
                     kh.REGION_CHEEK, kh.REGION_BROW, kh.REGION_LIP,
                     kh.REGION_ORAL, kh.REGION_EYE_LID,
                     kh.REGION_EYE_RIM, kh.REGION_EYE_SOCKET,
                     kh.REGION_EAR_OUTER, kh.REGION_CROWN,
                     kh.REGION_CRANIUM, kh.REGION_INTERFACE):
        assert required in present, required
    # the interface ring is tagged as the interface and nothing else is
    assert ({i for i, r in enumerate(head["regions"])
             if r == kh.REGION_INTERFACE}
            == set(head["interface_slots"]))


def test_nothing_here_authors_bones_materials_or_uvs(head):
    for banned in ("bones", "weights", "materials", "uvs",
                   "blendshapes", "eyeballs"):
        assert banned not in head, banned
    assert "not_authored_here" in kh.report(head)


# ---------------------------------------------------------------------
# Determinism and refusals
# ---------------------------------------------------------------------

def test_the_head_is_a_pure_function_of_its_inputs(interface):
    first = kh.build_head(interface)
    second = kh.build_head(interface)
    assert first["verts"] == second["verts"]
    assert first["faces"] == second["faces"]
    assert first["regions"] == second["regions"]


def test_an_unknown_parameter_is_refused(interface):
    with pytest.raises(kh.KairoHeadError):
        kh.build_head(interface, {"void_swagger": 1.0})


def test_every_declared_parameter_actually_does_something(interface):
    """No dead knobs. `feline_head2` ships two group files that are
    present and empty rather than inventing parameters to fill them;
    the same honesty is enforced here by proving each knob moves the
    mesh."""
    base = kh.build_head(interface)["verts"]
    for knob in kh.PARAMS:
        value = 0.30 if knob == "crown_asymmetry" else 1.12
        moved = kh.build_head(interface, {knob: value})["verts"]
        assert moved != base, knob


def test_the_report_is_serialisable(head):
    import json
    json.dumps(kh.report(head))
