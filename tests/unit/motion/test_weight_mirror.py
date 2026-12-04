"""Z7 -- the bilateral weight mirror, and the controls that make it usable.

The instrument's whole claim is that it can tell an asymmetric WEIGHT
FIELD from an asymmetric SURFACE. A test file for it that only checked
mismatch counts would be testing the half that was never in doubt.

So the controls here are, in the order the brief names them:

    known-good      a perfectly mirrored field reports zero
    known-bad       a one-sided error, built by construction, FIRES
    the residual    a mesh asymmetric in SHAPE and symmetric in WEIGHTS
                    is NOT reported as a weight mismatch

plus four this promotion added, each because promoting Z4's code
unchanged would have been wrong in a way nothing would have caught:

    the false green the naming would have caused on a `.L`/`.R` rig
    the bound cannot be tuned toward green, swept rather than argued
    the record the fact consumer actually reads, read by it
    equivalence with the Z4 originals on Z4's own bone set

NO BLENDER. `z6-shoulder-board` holds the capacity-1 lease. Where a
correspondence is needed, these tests supply one by brute force through
the module's real `mirror_position` and `interpolate_weights`; only the
BVH lookup is substituted, and that substitution is the designed seam --
`mirror_report` takes samples precisely so the verdict can be proved
without a Blender.
"""
from __future__ import annotations

import math
import sys

import pytest

from blender_scripts.authoring.motion import clavicle_weights as z4
from blender_scripts.authoring.motion import weight_mirror as wm
from factory.motion import rigweights


# =====================================================================
# A synthetic subject. Two side rails of a strip, mirrored in x.
# =====================================================================

BONES = ("LeftArm", "RightArm")
RUNGS = 9
HALF_WIDTH = 100.0
RUNG_SPACING = 20.0


def _strip(right_half_width=HALF_WIDTH):
    """A ladder: a left rail at -x and a right rail at +x.

    `right_half_width` is what makes the SHAPE asymmetric while leaving
    every other property alone, so the residual control changes exactly
    one thing.

    Returns `(positions, faces, edges)`.
    """
    positions = []
    for rung in range(RUNGS):
        y = rung * RUNG_SPACING
        positions.append((-HALF_WIDTH, y, 0.0))
        positions.append((right_half_width, y, 0.0))
    faces = [[2 * r, 2 * r + 1, 2 * r + 3, 2 * r + 2]
             for r in range(RUNGS - 1)]
    edges = []
    for r in range(RUNGS):
        edges.append((2 * r, 2 * r + 1))
        if r + 1 < RUNGS:
            edges.append((2 * r, 2 * r + 2))
            edges.append((2 * r + 1, 2 * r + 3))
    return positions, faces, edges


def _symmetric_weights(positions):
    """A weight field that depends on Y ALONE, so it is symmetric in x
    by construction whatever the shape does.

    The near bone is whichever side the vertex is on; the weight itself
    is the same function of y on both sides. That is what "symmetric in
    weights" has to mean on a shape that is not symmetric: the same rule,
    evaluated at the corresponding place.
    """
    out = []
    for x, y, _z in positions:
        share = 0.2 + 0.8 * (y / ((RUNGS - 1) * RUNG_SPACING))
        bone = "LeftArm" if x < 0 else "RightArm"
        out.append({bone: share})
    return out


def _nearest_on_faces(target, positions, faces):
    """Nearest point on the mesh to `target`, by brute force.

    Stands in for `BVHTree.find_nearest` ONLY. Returns
    `(hit, face_index, distance)`. Sampling each face's corners and its
    centre is enough resolution for a nine-rung ladder and keeps the
    control readable; the arithmetic under test is the module's, not
    this.
    """
    best = None
    for index, face in enumerate(faces):
        candidates = [positions[c] for c in face]
        centre = tuple(sum(positions[c][axis] for c in face) / len(face)
                       for axis in range(3))
        candidates.append(centre)
        for point in candidates:
            distance = wm._distance(point, target)
            if best is None or distance < best[2]:
                best = (point, index, distance)
    return best


def _samples(positions, faces, weights, support=wm.support_min()):
    """Every supported vertex, paired with its mirror correspondence.

    Uses the module's own `mirror_position` and `interpolate_weights`,
    so the only thing this helper contributes is the nearest-hit search.
    """
    out = []
    for i, row in enumerate(weights):
        if not any(row.get(b, 0.0) >= support for b in BONES):
            continue
        target = wm.mirror_position(positions[i])
        hit, face_index, distance = _nearest_on_faces(target, positions,
                                                      faces)
        out.append({
            "index": i,
            "position_mm": positions[i],
            "here": row,
            "there": wm.interpolate_weights(faces[face_index], hit,
                                            positions, weights),
            "residual_mm": distance,
        })
    return out


def _run(positions, faces, weights, bound):
    return wm.mirror_report(_samples(positions, faces, weights), BONES,
                            residual_bound_mm=bound)


BROKEN = 2 * (RUNGS // 2) + 1


def _one_sided_error(weights):
    """One rung of the RIGHT rail carries the LEFT bone's weight.

    A real one-sided skinning error, built by construction. It is
    deliberately not a drop to zero: an unsupported vertex leaves the
    sample set entirely, and then the good and bad runs would differ in
    how many samples they took as well as in their verdict, which would
    weaken every attribution argument below. This keeps the sample set,
    the geometry and the correspondence identical and changes one weight.
    """
    weights = [dict(row) for row in weights]
    weights[BROKEN] = {"LeftArm": weights[BROKEN]["RightArm"]}
    return weights


# =====================================================================
# CONTROL 1 -- KNOWN GOOD. A perfectly mirrored field reports zero.
# =====================================================================


def test_a_perfectly_mirrored_field_reports_zero_mismatches():
    positions, faces, _edges = _strip()
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1.0)

    assert report["verdict"] == wm.PASS
    assert report["mismatches"] == 0
    assert report["attributable_mismatches"] == 0
    assert report["unseen_samples"] == 0
    assert report["samples"] == 2 * RUNGS


def test_the_known_good_control_has_an_exact_correspondence():
    """The control is only a control if its correspondence really is
    exact. A "zero mismatches" from a probe that never found the
    opposite side would look identical."""
    positions, faces, _edges = _strip()
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1.0)

    assert report["correspondence_residual"]["max_mm"] == 0.0


# =====================================================================
# CONTROL 2 -- KNOWN BAD, BUILT BY CONSTRUCTION, AND IT MUST FIRE.
# =====================================================================


def test_a_one_sided_error_is_caught():
    """Built by construction rather than found, so what the instrument is
    supposed to notice is known before it runs."""
    positions, faces, _edges = _strip()
    weights = _one_sided_error(_symmetric_weights(positions))

    report = _run(positions, faces, weights, bound=1.0)

    assert report["verdict"] == wm.FAIL
    assert report["mismatches"] > 0
    assert report["attributable_mismatches"] == report["mismatches"]


def test_the_known_bad_control_names_the_bone_and_the_vertex():
    """A count alone cannot be acted on."""
    positions, faces, _edges = _strip()
    weights = _one_sided_error(_symmetric_weights(positions))

    report = _run(positions, faces, weights, bound=1.0)
    rows = report["vertices"]

    assert rows, "a FAIL verdict carried no offending vertex"
    named = {entry["bone"] for row in rows for entry in row["bones"]}
    assert named & set(BONES)
    assert any(row["vertex"] == BROKEN for row in rows), (
        "the vertex actually broken was not among those named")


def test_the_known_bad_control_also_names_the_mirror_partner():
    """Both ends of a broken pair are evidence, and the instrument sees
    the fault from either side."""
    positions, faces, _edges = _strip()
    weights = _one_sided_error(_symmetric_weights(positions))

    report = _run(positions, faces, weights, bound=1.0)
    named = {row["vertex"] for row in report["vertices"]}

    assert {BROKEN, BROKEN - 1} <= named


def test_the_known_bad_control_is_the_only_difference_from_the_good_one():
    """Same geometry, same sample set, same correspondence, one weight
    changed. So the verdict flip is attributable to the weight field and
    to nothing else -- which is the entire claim of the instrument."""
    positions, faces, _edges = _strip()
    good = _symmetric_weights(positions)
    bad = _one_sided_error(good)

    clean = _run(positions, faces, good, bound=1.0)
    broken = _run(positions, faces, bad, bound=1.0)

    assert clean["correspondence_residual"] == broken[
        "correspondence_residual"]
    assert clean["samples"] == broken["samples"]
    assert clean["verdict"] == wm.PASS
    assert broken["verdict"] == wm.FAIL


# =====================================================================
# CONTROL 3 -- THE RESIDUAL. The one worth proving.
# =====================================================================
#
# A mesh genuinely asymmetric in SHAPE but symmetric in WEIGHTS must not
# be reported as a weight mismatch. Z4 measured its own residual at p99
# 10.63 mm and max 26.13 mm on the shipped master, so this is not a
# hypothetical failure mode -- it is the one the instrument would
# actually have committed.

ASYMMETRIC_HALF_WIDTH = 130.0


def test_a_shape_asymmetric_subject_is_not_convicted_of_a_weight_fault():
    """The right rail is 30 mm wider. The weight rule is untouched."""
    positions, faces, _edges = _strip(ASYMMETRIC_HALF_WIDTH)
    weights = _symmetric_weights(positions)

    generous = _run(positions, faces, weights, bound=1000.0)

    assert generous["mismatches"] == 0
    assert generous["verdict"] != wm.FAIL
    assert generous["correspondence_residual"]["max_mm"] > 0.0


def test_the_shape_asymmetry_really_does_reach_the_probe():
    """Otherwise the control above passes for the wrong reason."""
    positions, faces, _edges = _strip(ASYMMETRIC_HALF_WIDTH)
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1000.0)

    assert report["correspondence_residual"]["max_mm"] == pytest.approx(
        ASYMMETRIC_HALF_WIDTH - HALF_WIDTH, abs=1e-6)


def test_an_unseen_correspondence_is_unproven_and_never_a_pass():
    """With a bound the subject's asymmetry exceeds, the honest answer is
    that the instrument could not see those samples."""
    positions, faces, _edges = _strip(ASYMMETRIC_HALF_WIDTH)
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1.0)

    assert report["verdict"] == wm.UNPROVEN
    assert report["unseen_samples"] > 0
    assert report["attributable_mismatches"] == 0


def test_unproven_does_not_report_an_integer_zero():
    """The trap this closes: an absence of evidence read downstream as
    evidence of symmetry. `mismatches` is an int only when the verdict is
    decidable."""
    positions, faces, _edges = _strip(ASYMMETRIC_HALF_WIDTH)
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1.0)

    assert report["verdict"] == wm.UNPROVEN
    assert report["mismatches"] is None


# =====================================================================
# THE BOUND CANNOT BE TUNED TOWARD GREEN. Swept, not argued.
# =====================================================================


def test_no_bound_turns_a_one_sided_error_into_a_pass():
    """The property that makes the residual guard safe to have at all.

    If some bound could hide a real defect, the guard would be a way of
    tuning the instrument, which is exactly what a lane may never do.
    """
    positions, faces, _edges = _strip(ASYMMETRIC_HALF_WIDTH)
    weights = _one_sided_error(_symmetric_weights(positions))

    seen = set()
    for step in range(0, 401):
        bound = step * 1.0
        verdict = _run(positions, faces, weights, bound=bound)["verdict"]
        seen.add(verdict)
        assert verdict != wm.PASS, (
            "bound %.1f mm produced a PASS on a field with a known "
            "one-sided error" % bound)
    assert wm.FAIL in seen, "the sweep never reached the FAIL regime"
    assert wm.UNPROVEN in seen, "the sweep never reached the UNPROVEN regime"


def test_an_infinite_bound_is_the_unguarded_comparison():
    """The guard's limit case is Z4's original semantics, so the guard
    only ever subtracts confidence and never adds it."""
    positions, faces, _edges = _strip(ASYMMETRIC_HALF_WIDTH)
    weights = _symmetric_weights(positions)

    unguarded = _run(positions, faces, weights, bound=math.inf)

    assert unguarded["unseen_samples"] == 0
    assert unguarded["verdict"] == wm.PASS


# =====================================================================
# NO VERDICT WITHOUT A RESIDUAL, AND NO BOUND WITHOUT A MEASUREMENT.
# =====================================================================


def test_the_bound_has_no_default_and_cannot_be_omitted():
    with pytest.raises(TypeError):
        wm.mirror_report([], BONES)


def test_an_explicit_none_bound_is_refused_with_a_reason():
    with pytest.raises(wm.WeightMirrorError, match="measured from"):
        wm.mirror_report([], BONES, residual_bound_mm=None)


def test_a_negative_bound_is_refused():
    with pytest.raises(wm.WeightMirrorError, match="non-negative"):
        wm.mirror_report([], BONES, residual_bound_mm=-1.0)


def test_every_verdict_carries_the_five_residual_fields():
    """`rigweights.assemble_mirror` refuses a residual missing any of
    them, and it is right to: a residual without its tail says nothing
    about the worst correspondence, which is the one that matters."""
    positions, faces, _edges = _strip()
    for bound in (0.0, 1.0, math.inf):
        report = _run(positions, faces, _symmetric_weights(positions),
                      bound=bound)
        residual = report["correspondence_residual"]
        for field in rigweights.RESIDUAL_FIELDS:
            assert residual.get(field) is not None, (
                "%s absent at bound %r" % (field, bound))


def test_the_bound_is_measured_from_the_subject_mesh():
    positions, _faces, edges = _strip()

    assert wm.median_edge_length_mm(edges, positions) == pytest.approx(
        RUNG_SPACING)


def test_a_mesh_with_no_edges_yields_no_bound_rather_than_a_default():
    with pytest.raises(wm.WeightMirrorError,
                       match="no correspondence bound can be measured"):
        wm.median_edge_length_mm([], [])


# =====================================================================
# THE FALSE GREEN THE PROMOTION FOUND. Z4's naming on a `.L`/`.R` rig.
# =====================================================================

SUFFIX_BONES = ("Shoulder.L", "Shoulder.R")


def test_z4s_renaming_maps_a_suffix_named_bone_to_itself():
    """Not a criticism of Z4 -- its subject has no such bone. It is the
    reason this function could not be promoted unchanged."""
    for bone in SUFFIX_BONES:
        assert z4.mirror_name(bone) == bone
        assert wm.mirror_name_prefix(bone) == bone


def test_the_prefix_renaming_on_a_suffix_rig_is_a_silent_false_green():
    """A grossly one-sided field, judged under the wrong convention,
    reports a confident zero. This is what would have shipped."""
    here = {"Shoulder.L": 1.0, "Shoulder.R": 0.0}
    there = {"Shoulder.L": 1.0, "Shoulder.R": 0.0}
    wrong = {b: wm.mirror_name_prefix(b) for b in SUFFIX_BONES}

    assert wm.support_mismatches(here, there, SUFFIX_BONES, wrong) == []
    assert wm.worst_difference(here, there, SUFFIX_BONES, wrong)[
        "worst"] == 0.0


def test_the_detected_convention_catches_what_the_wrong_one_missed():
    here = {"Shoulder.L": 1.0, "Shoulder.R": 0.0}
    there = {"Shoulder.L": 1.0, "Shoulder.R": 0.0}
    mapping, convention = wm.mirror_map(SUFFIX_BONES)

    assert convention == "suffix"
    assert wm.support_mismatches(here, there, SUFFIX_BONES, mapping)


def test_the_frozen_48_bone_core_is_suffix_named():
    """Ground truth is `builder/v2/skeleton2.py`. If this ever fails, the
    naming detection is aimed at a rig that no longer exists."""
    # `blender_scripts` is not an installed package -- it runs inside
    # Blender -- so tests reach the frozen core the way
    # `tests/unit/v2/conftest.py` and `test_bone_budget_recount.py` do.
    scripts = str(wm.REPO_ROOT / "blender_scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from builder.v2 import skeleton2

    names = list(skeleton2.BONE_NAMES_V2)
    sided = [n for n in names if n.endswith(wm.SUFFIX_PAIR)]

    assert sided, "no `.L`/`.R` bone found in the frozen core"
    assert wm.detect_convention(names) == "suffix"


def test_the_zyvrax_limb_bone_set_is_prefix_named():
    from blender_scripts.authoring.motion import region_contract as rc

    assert wm.detect_convention(rc.limb_bones()) == "prefix"


# =====================================================================
# REFUSALS. A rig this instrument cannot read is not one it may judge.
# =====================================================================


def test_a_mixed_convention_bone_set_is_refused():
    with pytest.raises(wm.WeightMirrorError, match="mixes both"):
        wm.mirror_map(["LeftArm", "RightArm", "Shoulder.L", "Shoulder.R"])


def test_a_bone_set_with_no_sided_bone_is_refused():
    with pytest.raises(wm.WeightMirrorError, match="nothing to mirror"):
        wm.mirror_map(["Hips", "Spine", "Chest"])


def test_an_empty_bone_set_is_refused():
    with pytest.raises(wm.WeightMirrorError, match="empty bone set"):
        wm.mirror_map([])


def test_a_sided_bone_without_its_partner_is_refused():
    """`there.get(missing, 0.0)` returns zero, which reads as a
    fabricated mismatch or a fabricated agreement. Both are lies."""
    with pytest.raises(wm.WeightMirrorError, match="no partner"):
        wm.mirror_map(["LeftArm", "RightArm", "LeftHand"])


def test_a_midline_bone_maps_to_itself_and_is_not_flagged():
    """A midline bone must support a point and its mirror equally, so
    self-mapping is correct and must not be mistaken for the trap."""
    mapping, convention = wm.mirror_map(["LeftArm", "RightArm", "Hips"])

    assert convention == "prefix"
    assert mapping["Hips"] == "Hips"


# =====================================================================
# THE RECORD THE FACT CONSUMER ACTUALLY READS, READ BY IT.
# =====================================================================


def test_a_decided_record_is_readable_by_assemble_mirror():
    positions, faces, _edges = _strip()
    weights = _symmetric_weights(positions)
    weights = _one_sided_error(weights)
    report = _run(positions, faces, weights, bound=1.0)

    value, carried = rigweights.assemble_mirror(report)

    assert not rigweights.is_unmeasurable(value)
    assert value == report["mismatches"]
    assert carried["mirror_support_threshold"] == wm.support_min()
    assert carried["mirror_plane"] == wm.MIRROR_PLANE


def test_a_clean_record_assembles_to_zero():
    positions, faces, _edges = _strip()
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1.0)

    value, carried = rigweights.assemble_mirror(report)

    assert value == 0
    assert carried["mirror_correspondence_residual"]["max_mm"] == 0.0


def test_an_unproven_record_refuses_at_the_consumer_rather_than_passing():
    """The whole point of not emitting an integer under UNPROVEN."""
    positions, faces, _edges = _strip(ASYMMETRIC_HALF_WIDTH)
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1.0)

    value, _carried = rigweights.assemble_mirror(report)

    assert rigweights.is_unmeasurable(value)
    assert value != 0


def test_the_z4_record_shape_is_read_by_the_same_consumer():
    """THE FINDING THIS TEST RECORDED IS CLOSED. Kept, inverted.

    Z7 wrote this as `test_the_z4_record_shape_is_unreadable_by_the_
    same_consumer` and asserted `UNREADABLE`, so that the finding could
    not quietly stop being true: Z4's `_mirror_job` nests its count
    under `weight_mirror_support_matched.mismatches` and
    `assemble_mirror` read a flat `mismatches`. The only producer of a
    record in the repository and the only consumer of one had never
    been run against each other. It failed CLOSED, so nothing was ever
    falsely certified -- but a pipe that has never carried anything is
    not a pipe.

    `z8-findings-cleanup` closed it: `rigweights.MIRROR_SHAPES`
    declares BOTH shapes, canonical (`af-weight-mirror/1`, this
    module's) first, and carries which one a number came from. This
    test now asserts the connection rather than the gap, which is the
    only honest way to retire a test that recorded a defect -- deleting
    it would leave nothing asserting the pipe works.

    The full wiring, including the shape disagreement and the
    undeclared-shape refusals, is
    `tests/unit/motion/test_rigweights_wiring.py`.
    """
    z4_shaped = {
        "correspondence_residual": {"samples": 1, "median_mm": 0.979,
                                    "p90_mm": 3.13, "p99_mm": 10.63,
                                    "max_mm": 26.13},
        "weight_mirror_support_matched": {"mismatches": 2},
    }

    value, carried = rigweights.assemble_mirror(z4_shaped)

    assert not rigweights.is_unmeasurable(value)
    assert value == 2
    assert carried["mirror_record_shape"] == z4.SCHEMA
    assert carried["mirror_record_is_canonical"] is False
    # And this module's shape is still the canonical one.
    assert rigweights.CANONICAL_MIRROR_SHAPE == wm.SCHEMA


# =====================================================================
# EQUIVALENCE WITH Z4. This is a promotion, not a rewrite.
# =====================================================================

Z4_BONES = ("LeftShoulder", "RightShoulder")


def _z4_fields():
    return [
        ({"LeftShoulder": 1.0}, {"RightShoulder": 1.0}),
        ({"LeftShoulder": 1.0}, {"RightShoulder": 0.0}),
        ({"LeftShoulder": 0.5, "RightShoulder": 0.001},
         {"RightShoulder": 0.5, "LeftShoulder": 0.001}),
        ({}, {}),
        ({"LeftShoulder": 0.0015}, {"RightShoulder": 0.0014}),
    ]


def test_support_mismatches_agrees_with_z4_on_z4s_bone_set():
    mapping, _convention = wm.mirror_map(Z4_BONES)
    for here, there in _z4_fields():
        assert wm.support_mismatches(here, there, Z4_BONES, mapping) == \
            z4.mirror_support_mismatches(here, there, Z4_BONES)


def test_worst_difference_agrees_with_z4_on_z4s_bone_set():
    mapping, _convention = wm.mirror_map(Z4_BONES)
    for here, there in _z4_fields():
        assert wm.worst_difference(here, there, Z4_BONES, mapping) == \
            z4.mirror_worst(here, there, Z4_BONES)


def test_quantiles_agrees_with_z4():
    for values in ([], [1.0], [0.979, 3.13, 10.63, 26.13],
                   [float(v) for v in range(100)]):
        assert wm.quantiles(values) == z4.quantiles(values)


def test_the_support_threshold_agrees_with_the_value_z4_copied():
    """Z4 hardcoded `CLEAN_LIMIT = 0.0015` with a comment naming
    `g2_weights.py:38`. This module reads that file instead. They must
    still agree, and if they ever stop, the copy is the stale side."""
    assert wm.support_min() == z4.CLEAN_LIMIT
    assert wm.support_min() == z4.SUPPORT_MIN


def test_the_mirror_plane_agrees_with_z4():
    assert wm.MIRROR_PLANE_X == z4.MIRROR_PLANE_X


# =====================================================================
# THE THRESHOLD LINK IS REAL, NOT A COMMENT.
# =====================================================================


def test_the_support_threshold_is_read_from_g2_weights_not_copied():
    path = wm.REPO_ROOT / wm.CLEAN_LIMIT_SOURCE

    assert path.exists()
    assert wm.read_clean_limit(path) == 0.0015


def test_a_moved_threshold_raises_rather_than_answering_the_old_number(
        tmp_path):
    """The failure mode a comment cannot protect against."""
    stand_in = tmp_path / "g2_weights.py"
    stand_in.write_text("MAX_INFLUENCES = 4\n", encoding="utf-8")

    with pytest.raises(wm.WeightMirrorError, match="must not be guessed"):
        wm.read_clean_limit(stand_in)


def test_a_changed_threshold_is_followed_rather_than_ignored(tmp_path):
    stand_in = tmp_path / "g2_weights.py"
    stand_in.write_text("CLEAN_LIMIT = 0.004\n", encoding="utf-8")

    assert wm.read_clean_limit(stand_in) == 0.004


def test_an_absent_source_file_raises(tmp_path):
    with pytest.raises(wm.WeightMirrorError, match="not present"):
        wm.read_clean_limit(tmp_path / "nope.py")


# =====================================================================
# THE INTERPOLATION Z4 COULD NOT TEST.
# =====================================================================


def test_interpolation_at_a_corner_is_that_corners_weights():
    positions = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0)]
    weights = [{"A": 1.0}, {"B": 1.0}, {"C": 1.0}]

    got = wm.interpolate_weights([0, 1, 2], positions[0], positions,
                                 weights)

    assert got["A"] == pytest.approx(1.0, abs=1e-6)
    assert got.get("B", 0.0) == pytest.approx(0.0, abs=1e-6)


def test_interpolation_at_a_midpoint_is_an_even_blend():
    positions = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0)]
    weights = [{"A": 1.0}, {"A": 0.0}]

    got = wm.interpolate_weights([0, 1], (5.0, 0.0, 0.0), positions,
                                 weights)

    assert got["A"] == pytest.approx(0.5)


def test_interpolation_is_a_partition_of_unity():
    positions = [(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (10.0, 10.0, 0.0),
                 (0.0, 10.0, 0.0)]
    weights = [{"A": 1.0}, {"B": 1.0}, {"A": 0.5, "B": 0.5}, {"A": 1.0}]

    got = wm.interpolate_weights([0, 1, 2, 3], (3.0, 4.0, 0.0), positions,
                                 weights)

    assert sum(got.values()) == pytest.approx(1.0)


def test_mirror_position_reflects_x_and_leaves_y_and_z_alone():
    assert wm.mirror_position((12.5, -3.0, 7.25)) == (-12.5, -3.0, 7.25)


# =====================================================================
# THE INSTRUMENT MAKES NO CLAIM ABOUT A SUBJECT.
# =====================================================================


def test_the_module_does_not_import_bpy_at_import_time():
    """It has to stay runnable in a lane with no geometry lease."""
    assert wm.bpy is None


def test_nothing_here_registers_a_gate_as_passing_on_zyvrax():
    """Z7 built the instrument. Running it on a subject needs the
    capacity-1 lease and a weighted limb, and neither is this lane's."""
    positions, faces, _edges = _strip()
    report = _run(positions, faces, _symmetric_weights(positions),
                  bound=1.0)

    assert "lord-zyvrax" not in repr(report)
    assert report["bones"] == sorted(BONES)
