"""AF-R2 / G-ID -- `gator-head-1.0.0`, the built mesh.

The contracts this head is not allowed to break silently: the weld to
the body's frozen neck interface, exact bilateral symmetry,
closed-manifold topology, determinism, region coverage -- and the one
that cost two FELINE heads their visual gate.

THE SLAB TEST

`feline-head-1.0.0` and `1.1.0` were rejected because every slice was
an ellipse with radial bumps added, and no test in the suite could
tell the difference. So this suite builds a SECOND head from the same
lattice, the same levels and the same forward reach, changing only
the snout wall into the ellipse through the same endpoints --
`gator_head.elliptical_snout_sections()` -- and requires the real
head to beat it by a stated margin AND requires the control to FAIL
the bands the real head passes.

A suite a smooth slab can pass is the failure mode. This one measures
the slab and reports the number.

NOBODY HAS SEEN THIS HEAD. Everything here is a host-side
measurement. None of it is a claim about how it looks.
"""

from __future__ import annotations

import json
import re

import pytest

from builder.v2 import (
    base_data,
    body_landmarks,
    body_morphology,
    body_presets,
    gator_anatomy as ga,
    gator_head as gh,
    mesh_checks,
)


@pytest.fixture(scope="module")
def interface():
    base = base_data.load_base_body()
    landmarks = base_data.load_landmarks()
    sym = base_data.load_symmetry_map()
    doc = body_landmarks.load_body_landmarks()
    ctx = body_morphology.build_context(base, landmarks, doc, sym)
    body, _report = body_morphology.morph(
        base, landmarks, doc, sym,
        body_presets.resolve_approved_body(), ctx=ctx)
    return body_morphology.derived_neck_interface(doc, body, ctx)


@pytest.fixture(scope="module")
def head(interface):
    return gh.build_head(interface)


@pytest.fixture(scope="module")
def slab(interface):
    """The counterfactual: the same head with an ELLIPTICAL snout
    wall. The architecture that was rejected twice."""
    return gh.build_head(interface,
                         sections=gh.elliptical_snout_sections())


# ---------------------------------------------------------------------
# Helpers -- measurement, not construction
# ---------------------------------------------------------------------

def _origin(interface):
    return interface["centroid"][1], interface["centroid"][2]


def _local(head, interface, exclude=("oral_cavity", "eye_socket")):
    oy, oz = _origin(interface)
    return [(x, y - oy, z - oz)
            for (x, y, z), region in zip(head["verts"],
                                         head["regions"])
            if region not in exclude]


def _level_row(head, level):
    """The lattice row AT a named level, keyed by meridian.

    Read from `grid_rows` rather than by slabbing on y, so there is no
    sampling noise: these ARE the authored section's vertices.
    """
    index = head["row_labels"].index(level)
    row = head["grid_rows"][index]
    return {k: head["verts"][i]
            for k, i in enumerate(row) if i is not None}


def _wall(head, interface, level):
    """(y, half-width) along the left snout wall at one level."""
    oy, _oz = _origin(interface)
    return {k: (v[1] - oy, v[0])
            for k, v in _level_row(head, level).items()
            if 0 < k < gh.HALF}


def _section_at_y(head, interface, y0, tol=0.006):
    points = [p for p in _local(head, interface)
              if abs(p[1] - y0) <= tol]
    if len(points) < 4:
        return None
    width = 2.0 * max(abs(p[0]) for p in points)
    height = max(p[2] for p in points) - min(p[2] for p in points)
    return width, height


# ---------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------

def test_versions(head):
    assert gh.GATOR_HEAD_VERSION == "gator-head-1.0.0"
    assert gh.MILESTONE == "AF-R2"
    assert head["version"] == gh.GATOR_HEAD_VERSION
    assert head["anatomy"] == ga.ANATOMY_VERSION


def test_a_real_head_is_not_flagged_as_the_control(head, slab):
    """A counterfactual head must never be mistaken for the real one
    downstream, so it says so in its own payload."""
    assert head["elliptical_control"] is False
    assert slab["elliptical_control"] is True


# ---------------------------------------------------------------------
# THE WELD -- row 0 IS the frozen interface ring
# ---------------------------------------------------------------------

def test_the_base_row_is_the_interface_ring(head, interface):
    """Not "close to" the ring. The weld is exact by construction, so
    every one of the 54 vertices must compare equal."""
    slots = head["interface_slots"]
    assert len(slots) == gh.MERIDIANS == 54
    for k, index in enumerate(slots):
        expected = tuple(interface["positions"][gh.k_to_j(k)])
        assert head["verts"][index] == expected, k


def test_the_only_open_boundary_is_the_weld(head):
    """A head open anywhere else is a hole, not a neck."""
    boundary = mesh_checks.boundary_edges(head["faces"])
    assert len(boundary) == gh.MERIDIANS
    ring = head["interface_slots"]
    expected = {frozenset((ring[k], ring[(k + 1) % gh.MERIDIANS]))
                for k in range(gh.MERIDIANS)}
    assert {frozenset(e) for e in boundary} == expected


def test_the_ring_width_is_a_mesh_count_not_a_bone_count(head):
    """54 here is the frozen neck-interface RING. The frozen core
    skeleton is 48 bones. Conflating them has cost this repository
    time more than once, so it is pinned in a test."""
    assert gh.MERIDIANS == 54
    assert len(head["interface_slots"]) == 54


def test_a_wrong_width_interface_is_refused(interface):
    broken = dict(interface)
    broken["ring_ordered"] = list(interface["ring_ordered"])[:-1]
    with pytest.raises(gh.GatorHeadError) as excinfo:
        gh.build_head(broken)
    assert "53" in str(excinfo.value)


# ---------------------------------------------------------------------
# SYMMETRY -- structural, not hoped for
# ---------------------------------------------------------------------

def test_every_vertex_has_an_exact_mirror(head):
    """Authored on +x and the centreline only; -x is written as the
    exact mirror. This includes the SURGERY: the right orbit is the
    mirror of the left, not an independent evaluation of the same
    trigonometry, because `atan2` and `cos` give no guarantee that
    two mirrored evaluations agree to the last bit."""
    present = set(head["verts"])
    missing = [v for v in head["verts"]
               if (-v[0] if v[0] != 0.0 else 0.0, v[1], v[2])
               not in present]
    assert missing == [], missing[:5]


def test_no_vertex_carries_negative_zero(head):
    """-0.0 == 0.0 compares True but reprs differently and breaks an
    exact-position mirror lookup. It is excluded at the source."""
    for v in head["verts"]:
        for c in v:
            assert not (c == 0.0 and str(c).startswith("-")), v


def test_the_two_orbits_are_exact_mirrors(head):
    left = head["metadata"]["eyes"]["L"]
    right = head["metadata"]["eyes"]["R"]
    assert left["side"] == "L" and right["side"] == "R"
    for key in ("rim_centre", "outer_canthus", "inner_canthus",
                "socket_axis"):
        lx, ly, lz = left[key]
        assert right[key] == [(-lx if lx != 0.0 else 0.0), ly, lz], key
    assert left["boss_proud_m"] == right["boss_proud_m"]
    assert (len(left["aperture_rim"])
            == len(right["aperture_rim"]))


def test_the_midline_features_sit_on_the_midline(head):
    """The mouth and the narial pad span the front centreline, so they
    are their own mirror -- but only if their rim centroid is exactly
    on the axis."""
    assert head["metadata"]["mouth"]["corner_left"][0] == -(
        head["metadata"]["mouth"]["corner_right"][0])
    assert head["metadata"]["naris"]["pad_centre"][0] == 0.0


# ---------------------------------------------------------------------
# TOPOLOGY
# ---------------------------------------------------------------------

def test_the_mesh_is_manifold_and_consistently_wound(head):
    assert mesh_checks.non_manifold_edges(head["faces"]) == []
    assert mesh_checks.inconsistent_winding_edges(head["faces"]) == []


def test_the_head_is_one_connected_piece(head):
    assert mesh_checks.connected_components(
        len(head["verts"]), head["faces"]) == 1


def test_no_duplicate_vertices(head):
    assert mesh_checks.duplicate_vertex_pairs(head["verts"]) == []


def test_no_degenerate_faces(head):
    for face in head["faces"]:
        assert len(set(face)) == len(face), face
    assert mesh_checks.min_face_area(head["verts"],
                                     head["faces"]) > 0.0


def test_the_surface_encloses_a_positive_volume(head):
    """Winding points outward. A negative volume means the whole head
    is inside out and would render as a hole."""
    assert mesh_checks.signed_volume(head["verts"],
                                     head["faces"]) > 0.0


def test_every_vertex_is_used_by_a_face(head):
    used = {v for face in head["faces"] for v in face}
    assert used == set(range(len(head["verts"])))


# ---------------------------------------------------------------------
# REGIONS
# ---------------------------------------------------------------------

def test_every_vertex_carries_a_known_region(head):
    assert len(head["regions"]) == len(head["verts"])
    unknown = sorted(set(head["regions"]) - set(gh.REGIONS))
    assert unknown == []


def test_every_declared_region_is_actually_used(head):
    """A region nobody carries is a tag that lies about the anatomy
    downstream weighting can address."""
    unused = sorted(set(gh.REGIONS) - set(head["regions"]))
    assert unused == []


def test_the_interface_row_is_the_only_interface_region(head):
    tagged = [i for i, r in enumerate(head["regions"])
              if r == gh.REGION_INTERFACE]
    assert sorted(tagged) == sorted(head["interface_slots"])


def test_the_snout_regions_are_forward_of_the_snout_base(head,
                                                         interface):
    """A vertex tagged `rostrum` behind the orbit would send snout
    weighting to the cheek."""
    oy, _oz = _origin(interface)
    base_y = ga.ROSTRUM["base_y"]
    for (x, y, z), region in zip(head["verts"], head["regions"]):
        if region in (gh.REGION_ROSTRUM, gh.REGION_ROSTRUM_DORSUM,
                      gh.REGION_NARIS_PAD, gh.REGION_NARIS):
            assert y - oy <= base_y + 1e-6, (region, y - oy)


# ---------------------------------------------------------------------
# DETERMINISM
# ---------------------------------------------------------------------

def test_two_builds_are_bit_identical(interface, head):
    again = gh.build_head(interface)
    assert again["verts"] == head["verts"]
    assert again["faces"] == head["faces"]
    assert again["regions"] == head["regions"]
    assert json.dumps(again["metadata"], sort_keys=True) == json.dumps(
        head["metadata"], sort_keys=True)


# =====================================================================
# THE SLAB TESTS -- what a smooth ellipsoid head would fail
# =====================================================================

def test_the_control_head_is_a_real_alternative(slab, head):
    """The comparison is only worth anything if the counterfactual
    actually builds the same head a different way. Same lattice, same
    row count, same topology -- one difference."""
    assert len(slab["verts"]) == len(head["verts"])
    assert len(slab["faces"]) == len(head["faces"])
    assert slab["row_labels"] == head["row_labels"]
    assert slab["verts"] != head["verts"]


def test_the_authored_snout_wall_beats_an_elliptical_one(
        head, slab, interface):
    """THE HEADLINE TEST.

    Across the forward third of the rostrum -- where an ellipse has
    almost collapsed to a point and a squared gator rostrum has not --
    the authored half-width must beat the elliptical one by at least
    1.35x at every meridian.
    """
    tip = ga.ROSTRUM["tip_y"]
    forward = tip + 0.30 * ga.rostrum_length()
    authored = _wall(head, interface, "maxilla")
    control = _wall(slab, interface, "maxilla")

    ratios = {}
    for k, (y, half_w) in authored.items():
        if y > forward or k not in control:
            continue
        cy, control_w = control[k]
        assert abs(cy - y) < 1e-9, (
            "the control moved the wall in y; only its width may "
            "differ")
        if control_w < 1e-6:
            continue
        ratios[k] = half_w / control_w

    assert len(ratios) >= 3, (
        f"only {len(ratios)} meridians sampled the forward rostrum; "
        f"the test is not measuring the snout")
    assert min(ratios.values()) >= 1.35, {
        k: round(v, 3) for k, v in sorted(ratios.items())}


def test_an_elliptical_snout_fails_the_parallelism_band(
        head, slab, interface):
    """The band must EXCLUDE the rejected architecture.

    A target a smooth slab also passes is decorative. This asserts
    both directions: the authored wall is inside the band, and the
    elliptical wall measured identically is outside it.
    """
    tip = ga.ROSTRUM["tip_y"]
    length = ga.rostrum_length()
    lo_y, hi_y = tip + 0.20 * length, tip + 0.75 * length
    band_lo, band_hi = ga.TARGETS["rostrum_wall_parallelism"]

    def parallelism(built):
        wall = _wall(built, interface, "maxilla")
        widths = [w for _k, (y, w) in wall.items()
                  if lo_y <= y <= hi_y and w > 1e-6]
        assert len(widths) >= 3, len(widths)
        return min(widths) / max(widths)

    authored = parallelism(head)
    control = parallelism(slab)
    assert band_lo <= authored <= band_hi, authored
    assert control < band_lo, (
        f"an elliptical snout scores {control:.4f}, inside the band "
        f"{band_lo}..{band_hi}. The band admits the architecture it "
        f"was written to exclude.")


def test_the_snout_wall_is_a_wall_at_every_snout_level(head,
                                                       interface):
    """Not just at the maxillary shelf. The tooth row and the dorsum
    carry the same near-parallel construction, or the snout is a box
    in one slice and a taper in the others."""
    tip = ga.ROSTRUM["tip_y"]
    length = ga.rostrum_length()
    lo_y, hi_y = tip + 0.25 * length, tip + 0.70 * length
    for level in ("maxilla", "rostrum"):
        widths = [w for _k, (y, w) in _wall(head, interface,
                                            level).items()
                  if lo_y <= y <= hi_y and w > 1e-6]
        assert len(widths) >= 3, (level, len(widths))
        assert min(widths) / max(widths) >= 0.80, (level, widths)


def test_the_rostrum_is_dorsoventrally_flattened(head, interface):
    """The brief calls the snout "laterally-flattened", which is the
    wrong axis: that means narrow and tall. GumboGator2.png shows a
    broad, low snout with the nares on a flat dorsum, so across the
    forward part of the rostrum the built cross-section must be wider
    than it is deep.

    Scope and instrument, stated rather than tuned:

      - The forward 40% of the rostrum is measured, not the whole of
        it. A gator's snout is flattest at the tip and DEEPENS toward
        the jaw joint, so the ratio approaches 1 at the snout base by
        anatomy rather than by defect.
      - The section is a y-slab of the built mesh at a fixed
        tolerance. That tolerance is part of the instrument: the
        lattice has no vertex ring at an arbitrary y, so a narrower
        slab samples fewer vertices and reads noisier.
    """
    tip = min(p[1] for p in _local(head, interface))
    length = ga.rostrum_length()
    lo, hi = ga.TARGETS["rostrum_width_over_height"]
    assert lo > 1.0, (
        "the band must exclude a laterally-flattened snout, or the "
        "brief's error passes silently")

    measured = {}
    for frac in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
        section = _section_at_y(head, interface, tip + frac * length,
                                tol=0.006)
        assert section is not None, frac
        width, height = section
        measured[round(frac, 2)] = round(width / height, 3)
    assert min(measured.values()) >= lo, measured
    assert max(measured.values()) <= hi, measured


def test_over_half_the_built_skull_is_snout(head, interface):
    """Measured on the mesh, not read back out of the contract."""
    points = _local(head, interface)
    ys = [p[1] for p in points]
    tip, occiput = min(ys), max(ys)
    length = occiput - tip
    rostrum = ga.ROSTRUM["base_y"] - tip
    lo, hi = ga.TARGETS["rostrum_length_over_skull"]
    assert lo <= rostrum / length <= hi, rostrum / length
    assert rostrum / length > 0.5


def test_the_built_skull_is_long_and_low(head, interface):
    points = _local(head, interface)
    length = max(p[1] for p in points) - min(p[1] for p in points)
    # jaw ventral edge to the crown, NOT down to the weld on the neck
    height = (max(p[2] for p in points) - ga.LEVELS["gular"])
    lo, hi = ga.TARGETS["skull_length_over_height"]
    assert lo <= length / height <= hi, length / height


def test_the_dorsal_ramp_is_a_surface_not_a_crease(head):
    """184 mm of forward reach is given up between `rostrum` and
    `orbital`. Under-sample that span and the snout's top becomes one
    band of quads -- a crease. It carries the most rows in the head."""
    labels = head["row_labels"]
    ramp = [i for i, name in enumerate(labels)
            if name == "rostrum->orbital"]
    assert len(ramp) >= 4, labels
    assert len(ramp) == max(
        len([i for i, n in enumerate(labels) if n == key])
        for key in set(labels) if "->" in key)


# ---------------------------------------------------------------------
# THE MOUTH
# ---------------------------------------------------------------------

def test_the_mouth_is_a_slot_running_most_of_the_skull(head,
                                                       interface):
    points = _local(head, interface)
    length = max(p[1] for p in points) - min(p[1] for p in points)
    jawline = head["metadata"]["mouth"]["jawline_length_m"]
    lo, hi = ga.TARGETS["jawline_over_skull_length"]
    assert lo <= jawline / length <= hi, jawline / length


def test_the_lip_loops_split_upper_from_lower(head):
    """The jaw split. A later jaw bone weights against this division,
    and it is the reason the lip loops exist in 1.0.0 at all."""
    mouth = head["metadata"]["mouth"]
    assert mouth["upper_lip_vertices"] > 0
    assert mouth["lower_lip_vertices"] > 0
    total = mouth["upper_lip_vertices"] + mouth["lower_lip_vertices"]
    assert total == sum(len(r) for r in mouth["lip_rings"])
    # neither side may be a token handful
    assert min(mouth["upper_lip_vertices"],
               mouth["lower_lip_vertices"]) >= 0.25 * total


def test_the_oral_cavity_is_closed_and_still_a_slot(head, interface):
    """An isotropic shrink toward the rim centroid would pull a 190 mm
    mouth into a marble. The cavity is shrunk anisotropically, so it
    must still be markedly longer than it is wide."""
    oy, _oz = _origin(interface)
    rings = head["metadata"]["mouth"]["cavity_rings"]
    assert rings
    for ring in rings:
        points = [head["verts"][i] for i in ring]
        span_y = max(p[1] for p in points) - min(p[1] for p in points)
        span_x = max(p[0] for p in points) - min(p[0] for p in points)
        assert span_y > span_x, (span_y, span_x)


def test_the_cavity_lies_inside_the_head(head, interface):
    """A cavity that pokes out through the snout is a hole with extra
    steps."""
    oy, _oz = _origin(interface)
    skin_front = min(p[1] for p in _local(head, interface))
    for i in head["metadata"]["mouth"]["cavity_rings"][-1]:
        assert head["verts"][i][1] - oy > skin_front


def test_no_teeth_are_claimed(head):
    assert "NONE" in head["metadata"]["mouth"]["teeth"]


def test_no_jaw_articulation_is_claimed(head):
    """This module creates no bones at all. A downstream lane must not
    read the lip loops as a rigged jaw."""
    note = head["metadata"]["mouth"]["jaw_substrate"]
    assert "no bones" in note.lower()
    assert "structural only" in note.lower()


# ---------------------------------------------------------------------
# THE ORBITS
# ---------------------------------------------------------------------

def test_there_are_exactly_two_orbits(head):
    assert set(head["metadata"]["eyes"]) == {"L", "R"}


def test_the_orbital_boss_stands_proud_of_the_skull(head):
    """A gator's orbit sits ON TOP of the skull table. The lattice
    cannot express two dorsal bosses with a valley between them as
    cross-sections -- one closed loop at one z has no way to be absent
    in the middle -- so the boss is built by the orbital surgery, and
    the lift it produces is measured here."""
    lo, hi = ga.TARGETS["orbital_boss_proud_mm"]
    for side in ("L", "R"):
        proud = head["metadata"]["eyes"][side]["boss_proud_m"] * 1000.0
        assert lo <= proud <= hi, (side, proud)


def test_the_gaze_looks_up_and_forward(head):
    """Not a cat's front-facing socket, and not backwards.

    `feline_head2` reports `gaze_frame.forward` as the NEGATED socket
    axis. The socket rings are pushed along -axis, into the head, so
    the axis already points out and the negation aims the gaze back
    into the skull. Copying that sign here produced a gator staring
    backwards and down; this test is why it did not survive.
    """
    for side, expect_x in (("L", 1.0), ("R", -1.0)):
        fx, fy, fz = head["metadata"]["eyes"][side]["gaze_frame"][
            "forward"]
        assert fy < 0.0, f"{side}: the character faces -y, got {fy}"
        assert fz > 0.0, (
            f"{side}: a gator watches the surface from below it, "
            f"got {fz}")
        assert fx * expect_x > 0.0, (
            f"{side}: the orbit looks outward, got {fx}")
        assert abs(fz) >= 0.8 * abs(fy), (
            f"{side}: the up component must rival the forward one, "
            f"got up={fz} forward={fy}")


def test_the_eye_sits_just_behind_the_snout_base(head, interface):
    oy, _oz = _origin(interface)
    points = _local(head, interface)
    tip = min(p[1] for p in points)
    length = max(p[1] for p in points) - tip
    lo, hi = ga.TARGETS["eye_along_skull_from_tip"]
    for side in ("L", "R"):
        y = head["metadata"]["eyes"][side]["rim_centre"][1] - oy
        assert lo <= (y - tip) / length <= hi, (side, (y - tip) / length)


def test_the_orbits_carry_lid_loops_that_could_blink(head):
    for side in ("L", "R"):
        eye = head["metadata"]["eyes"][side]
        assert len(eye["lid_rings"]) == ga.EYE["lid_rings"]
        for ring in eye["lid_rings"]:
            assert len(ring) == len(eye["aperture_rim"])


def test_no_eyeball_is_created(head):
    """1.0.0 reserves the volume and creates nothing in it."""
    for side in ("L", "R"):
        eye = head["metadata"]["eyes"][side]
        assert eye["reserved_eye_radius_m"] > 0.0
        assert "no eye geometry" in eye["consumer"]


# ---------------------------------------------------------------------
# THE NARIAL PAD
# ---------------------------------------------------------------------

def test_the_nares_are_a_symmetric_pair_at_the_tip(head, interface):
    oy, _oz = _origin(interface)
    naris = head["metadata"]["naris"]
    assert len(naris["naris_vertices"]) == 2
    a, b = (head["verts"][i] for i in naris["naris_vertices"])
    assert a[0] == -b[0] and a[1] == b[1] and a[2] == b[2]
    assert a[0] != 0.0
    # An alligator's narial disc sits at the tip, slightly back of the
    # absolute point. The band is the forward quarter of the rostrum;
    # a three-row cut band put it at 0.42 and was narrowed to two.
    tip = min(p[1] for p in _local(head, interface))
    for point in (a, b):
        assert point[1] - oy <= tip + 0.25 * ga.rostrum_length()


def test_the_narial_pad_is_raised(head):
    assert head["metadata"]["naris"]["pad_lift_m"] > 0.0
    assert head["metadata"]["naris"]["naris_depth_m"] > 0.0


def test_the_naris_resolution_limit_is_stated_not_hidden(head):
    """Two displaced crest vertices are not modelled nostril tubes.
    The head says so rather than letting a reviewer assume otherwise."""
    note = head["metadata"]["naris"]["resolution_note"]
    assert "54" in note and "not available" in note


# ---------------------------------------------------------------------
# PARAMETERS
# ---------------------------------------------------------------------

def test_every_knob_defaults_to_one(head):
    assert set(gh.PARAMS) == set(gh.PARAM_ORDER)
    assert all(v == 1.0 for v in gh.PARAMS.values())
    assert head["params"] == gh.PARAMS


def test_every_knob_is_owned(head):
    assert set(gh.PARAM_OWNER) == set(gh.PARAM_ORDER)
    for knob in gh.SHARED_PARAMS:
        assert gh.PARAM_OWNER[knob] == "common"


def test_an_unknown_knob_is_refused(interface):
    with pytest.raises(gh.GatorHeadError) as excinfo:
        gh.build_head(interface, {"snout_length": 2.0})
    assert "snout_length" in str(excinfo.value)


def test_the_rostral_knobs_move_the_snout_and_nothing_else(interface,
                                                           head):
    """`rostrum_reach` must not be a whole-head scale wearing a
    snout's name: the occiput may not move when the snout grows."""
    longer = gh.build_head(interface, {"rostrum_reach": 1.15})
    oy, _oz = _origin(interface)
    before = _local(head, interface)
    after = _local(longer, interface)
    assert min(p[1] for p in after) < min(p[1] for p in before) - 0.01
    assert abs(max(p[1] for p in after)
               - max(p[1] for p in before)) < 1e-6


def test_the_shelf_knob_changes_the_overhang_not_the_head_width(
        interface, head):
    thin = gh.build_head(interface, {"shelf_gain": 0.4})
    wide_before = max(abs(p[0]) for p in _local(head, interface))
    wide_after = max(abs(p[0]) for p in _local(thin, interface))
    assert abs(wide_after - wide_before) < 1e-6
    assert thin["verts"] != head["verts"]


def test_a_knobbed_build_is_still_symmetric_and_manifold(interface):
    built = gh.build_head(interface, {"rostrum_reach": 1.12,
                                      "rostrum_breadth": 0.9,
                                      "boss_gain": 1.3,
                                      "eye_gain": 0.9})
    present = set(built["verts"])
    assert [v for v in built["verts"]
            if (-v[0] if v[0] != 0.0 else 0.0, v[1], v[2])
            not in present] == []
    assert mesh_checks.non_manifold_edges(built["faces"]) == []
    assert mesh_checks.inconsistent_winding_edges(built["faces"]) == []


# ---------------------------------------------------------------------
# NO COLOUR, NO BONES, NO UVs
# ---------------------------------------------------------------------

def test_the_head_asserts_no_colour(head):
    """`briefs/gumbo-gator.md`: no hex value or swatch is stated
    anywhere in the Gumbo references, so the colour authority is a
    picture. A hex invented here would become canon by accident."""
    blob = json.dumps({k: v for k, v in head.items()
                       if k not in ("verts", "faces")}, default=str)
    assert re.findall(r"#[0-9a-fA-F]{6}\b", blob) == []
    # The head's own metadata says "no colour" about itself. That
    # denial is stripped before the scan so it cannot trip the scan
    # that enforces it; every other mention is a real assertion.
    lowered = blob.lower().replace("no colour", "").replace(
        "no color", "")
    for word in ("colour", "color", "rgb", "material", "albedo",
                 "texture", "shader", "hex"):
        assert word not in lowered, word


def test_the_head_creates_no_bones_and_no_uvs(head):
    assert "bones" not in head
    assert "uvs" not in head
    assert "weights" not in head
    blob = json.dumps(head["metadata"], default=str).lower()
    assert "bone" not in blob or "no bones" in blob


def test_the_module_never_imports_bpy():
    """Pure deterministic math. This runs host-side, outside Blender,
    and must keep doing so."""
    import inspect
    source = inspect.getsource(gh)
    # Match CODE, not prose: the module docstring says "no `bpy`, no
    # randomness, no I/O", and a bare substring scan would flag the
    # very sentence that promises the property.
    code = [line for line in source.splitlines()
            if not line.lstrip().startswith("#")]
    joined = "\n".join(code)
    for forbidden in ("import bpy", "bpy.", "import random",
                      "random.", "open(", "urllib", "requests."):
        assert forbidden not in joined, forbidden
    assert gh.ga.__name__.endswith("gator_anatomy")
