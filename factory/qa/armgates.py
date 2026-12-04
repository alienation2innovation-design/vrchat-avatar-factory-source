"""The arm gates, and the eight ways an arm passed while looking wrong.

Gary wore `lord-z:Windows:LOCAL_BUILD_TEST:7f33522a3c39:9f1c0b4652b4` on
a Quest 3 through PCVR and reported that the elbows bend around the
biceps and the upper arms collapse and stretch like rubber. Every gate
the factory owned was green. `factory/motion/gates.py` declares 43
library gates and NOT ONE OF THEM IS VISUAL; the one gate that does
speak to this defect, `elbow_fraction`, carries `fails_on={"pc_frozen":
0.406}` and has therefore recorded the failure as knowingly red the
whole time.

So this module is the rule set that would have refused that build, and
it is deliberately NOT a list of numbers about Lord Z. Each gate reads a
fact assembled from evidence documents that any avatar's pipeline can
produce, and every threshold that could have been a guess is either
derived from the subject's own source mesh or declared absolute with a
reason.

THE EIGHT REFUSAL CONDITIONS, and where each one is answered:

  1. the rendered elbow landmark and the armature elbow disagree beyond
     a SOURCE-DERIVED tolerance   -> `arm_elbow_agrees_with_source`
  2. the forearm begins inside the visible biceps
                                  -> `arm_forearm_starts_at_the_elbow`
  3. shoulder/elbow joint locations come from generic fractions rather
     than source evidence         -> `arm_joints_are_source_measured`
  4. arm deformation loses excessive volume, or creates rubber-like
     stretch                      -> `arm_deformation_volume`,
                                     `arm_deformation_stretch`
  5. left/right arms are silently mirrored instead of independently
     measured                     -> `arm_sides_independently_measured`
  6. Unity's imported humanoid bones or bind matrices differ from the
     verified Blender/FBX values  -> `arm_unity_bind_matches_blender`
  7. a static geometry PASS is treated as a deformation PASS
                                  -> `arm_deformation_actually_posed`
  8. a numeric PASS is claimed without matched deformation renders
                                  -> `arm_deformation_rendered`

WHY THE TOLERANCE IS NOT A CONSTANT. The first gate asks whether the
bone elbow sits where the SKIN's elbow is, and the only honest scale for
"beyond" is how sharply that particular arm's elbow waist is defined. A
bodybuilder's elbow is a narrow notch and a cartoon cat's is a shallow
dip, and a millimetre figure that suits one convicts or acquits the
other for reasons that have nothing to do with the rig. So the tolerance
is the HALF-WIDTH OF THE MEASURED WAIST BAND -- the span over which that
arm's own profile sits within half a millimetre of its minimum -- and
the gate compares a dimensionless ratio against 1.0.

WHY THIS MODULE DOES NOT REGISTER ITSELF ON IMPORT. `rigweights` set the
precedent and `test_registration_is_a_call_and_not_an_import` enforces
it: a module-level `register()` makes `len(GATE_LIBRARY)` depend on
import order, and a count that depends on who ran first is not a guard.
`GATES` is a tuple, `register_all()` is a call, and nothing here mutates
a process-wide dict at import time.

PURE PYTHON ON PURPOSE, like the library it extends. The assembler takes
the JSON documents three committed instruments already produce and
returns a facts dict; nothing here opens Blender.
"""
from __future__ import annotations

from factory.motion.gates import Gate

#: The facts schema this module emits.
SCHEMA = "af-arm-gate-facts/1"

#: The poses that are FLEXION, as named by `arm_deformation_board.py`.
#: A pose that only raises the arm cannot see an elbow defect, so it is
#: not counted here even though it is a real posed measurement.
FLEXION_POSES = ("flex45", "flex90", "flex120", "horizontal_flex90")

#: The poses in which flexion is the ONLY applied change, and therefore
#: the only ones whose deformation centroid locates a HINGE.
#:
#: `horizontal_flex90` belongs to the set above and not to this one. It
#: raises the arm AND bends it, and this subject has a separate collapse
#: band near the chord origin, so its centroid lands between the two at
#: 107.0 mm (Left) / 98.4 mm (Right) -- a weighted mean of two separated
#: defects, not a third defect and not a joint. Reading it as a hinge
#: turns a measured 51.85 mm intrusion into 111.57 mm and attributes the
#: shoulder's collapse to the elbow.
HINGE_POSES = ("flex45", "flex90", "flex120")

#: The stretch band. These are the two numbers
#: `blender_scripts/qa/arm_deformation_board.py` colours its heatmap
#: with, carried here unchanged so the gate and the render agree about
#: what is red.
COLLAPSE_FLOOR = 0.70
STRETCH_CEILING = 1.30

#: The percentile gates' limits -- PROVISIONAL, and labelled so. Gary
#: (2026-09-15): the 0.70 / 1.30 figures are diagnostics, not approved
#: aesthetic laws; the verdict reads REGION PERCENTILES, calibrated
#: separately (docs/r14/evidence/z28-arm-divergence/gate-calibration.md).
#: p01 of a segment may not collapse under COLLAPSE_FLOOR in any pose;
#: p99 may not stretch past 1.35 in any pose up to 90 degrees, nor past
#: 1.50 at full flexion, where skin over the olecranon extends by 40-50%
#: on a real elbow (the calibration document carries the citation and
#: the caveat that no bent Meshy reference exists for this character).
P99_STRETCH_TO_90 = 1.35
P99_STRETCH_FULL_FLEXION = 1.50
FULL_FLEXION_POSES = ("flex120",)

#: Blender -> FBX -> Unity was measured lossless to 0.000132 mm on this
#: lineage, so a hundredth of a millimetre is two orders of margin over
#: the observed round trip and still far under anything an eye can see.
#: the corrective proof: the Animator's weights against the blend tree's
#: expression and Blender's driver; the contact distance Unity read at
#: the pose against Blender's; the baked skin against the frame Blender
#: solved (an FBX round trip in centimetres, float32: 0.06 mm measured)
CORRECTIVE_WEIGHT_TOLERANCE = 0.01
CORRECTIVE_DISTANCE_TOLERANCE_MM = 0.5
CORRECTIVE_SKIN_TOLERANCE_MM = 1.0
BIND_TOLERANCE_MM = 0.01

#: How many flexion poses a deformation verdict needs behind it. The
#: mission names 45, 90 and 120 degrees; three is that list's length and
#: not a number chosen here.
MIN_FLEXION_POSES = 3

#: The arm joints whose placement this module governs.
GOVERNED_JOINTS = ("LeftShoulder", "LeftUpperArm", "LeftLowerArm",
                   "LeftHand", "RightShoulder", "RightUpperArm",
                   "RightLowerArm", "RightHand")

#: The one provenance value that clears gate 3. Anything else -- a
#: fraction, a mirror of the other side, a borrowed landmark, a generic
#: humanoid template, or nothing at all -- is generic.
SOURCE_MEASURED = "source_measured"
#: The one exception, and only for the Hand joints: Gary's 2026-09-14
#: decision that approved Hand positions may be recorded and protected
#: and must not be moved without contradictory source evidence. A rig
#: record that uses it must carry the citation (candidate id, the PASS
#: event, the decision) or the value is not accepted.
APPROVED_PROTECTED = "approved_protected"
PROTECTABLE_JOINTS = ("LeftHand", "RightHand")

#: The bones whose rest positions gate 5 reflects against each other.
MIRROR_PAIRS = (("upper", "upper"), ("lower", "lower"), ("hand", "hand"))


class ArmFactsError(ValueError):
    """An evidence document was the wrong shape, or was asked a question
    it does not contain. Raised rather than returning an empty fact,
    because an empty fact reads like a measurement."""


# =====================================================================
# 1. THE ASSEMBLER
# =====================================================================

def _waist_tolerance_mm(entry):
    """Half the width of a waist's own half-millimetre band.

    `source_arm_centreline_probe` records, beside each landmark, the
    span over which the smoothed profile stays within 0.5 mm of the
    minimum. That span IS how well-defined this arm's elbow is, and it
    is the only scale in the evidence that belongs to the subject rather
    than to the person writing the gate.

    A band the probe did not record leaves the tolerance absent, and an
    absent tolerance is left absent rather than replaced by a default.
    """
    band = entry.get("half_mm_band")
    if not band or len(band) != 2:
        return None
    width = float(band[1]) - float(band[0])
    if width < 0.0:
        raise ArmFactsError("a half-mm band runs backwards: %r" % (band,))
    return width / 2.0


def _profile_side(compare, side, which):
    try:
        return compare["sides"][side][which]
    except (KeyError, TypeError):
        raise ArmFactsError(
            "%s has no %r profile in the comparison document"
            % (side, which))


def source_facts(compare, landmarks=None, subject="second", rig=None):
    """Facts about where the arm's joints are, against its own surface.

    `compare` is an `af-arm-profile-compare/1` document. `subject` picks
    which of its two profiles is the thing under test -- the default
    `"second"` is the candidate, because that is the order
    `factory.qa.armprofile` writes them in.

    `landmarks` is the optional source landmark document, which is where
    the half-millimetre bands live. Without it the elbow tolerance is
    absent and the first gate reports UNMEASURED -- the correct outcome,
    because the tolerance IS the claim.
    """
    if subject not in ("first", "second"):
        raise ArmFactsError(
            "a subject is 'first' or 'second', not %r" % (subject,))
    sides = sorted(compare.get("sides") or {})
    if not sides:
        raise ArmFactsError("the comparison document names no sides")

    out = {"subject": subject, "sides": {}}
    worst_ratio = None
    worst_mm = None
    worst_tolerance = None
    elbows = {}
    for side in sides:
        prof = _profile_side(compare, side, subject)
        waist = prof.get("elbow_waist")
        axis = compare["sides"][side].get("axis") or {}
        bone = axis.get("bone_elbow_along_mm")
        if waist is None or bone is None:
            continue
        surface = float(waist["along_mm"])
        elbows[side] = surface
        tolerance = None
        if landmarks and side in landmarks:
            entry = landmarks[side].get("elbow_waist")
            if entry:
                tolerance = _waist_tolerance_mm(entry)
        # THE GATE'S OWN RULE IS "within the subject's measured elbow
        # waist band". When the profile carries that band, the joint is
        # measured against the band's centre and the band's half-width,
        # which is what the sentence says; the argmin is a coin toss on
        # a flat waist and is kept beside it as `surface_elbow_along_mm`.
        band = waist.get("half_mm_band")
        reading = "argmin against the source landmark band half-width"
        centre = surface
        candidate_band = None
        if band and len(band) == 2 and float(band[1]) > float(band[0]):
            centre = 0.5 * (float(band[0]) + float(band[1]))
            tolerance = 0.5 * (float(band[1]) - float(band[0]))
            reading = "subject's own half-millimetre band: centre and half-width"
            candidate_band = [float(band[0]), float(band[1])]
        # THE BAND THE JOINT WAS PLACED FROM (instrument correction, 2026-09-15).
        # When the profile carries the SOURCE landmark projected onto this
        # axis (`factory.qa.armprofile --landmarks`), its half-millimetre band
        # is the reading: the joint stage put the bone at that landmark, and
        # the source resolves 0.5 mm where a 2,700-triangle candidate's
        # profile cannot -- its re-read band was 2 mm wide against the source's
        # 22 mm, and the same 8 mm passed on one side and failed on the other.
        # The candidate's own band stays beside it as a diagnostic.
        projected = ((compare["sides"][side].get("first") or {})
                     .get("landmarks_projected") or {}).get("elbow_waist")
        if projected and projected.get("half_mm_band"):
            pb = projected["half_mm_band"]
            if float(pb[1]) > float(pb[0]):
                centre = 0.5 * (float(pb[0]) + float(pb[1]))
                tolerance = 0.5 * (float(pb[1]) - float(pb[0]))
                band = pb
                reading = ("source landmark's half-millimetre band, projected onto the "
                           "comparison axis: centre and half-width")
        disagreement = abs(centre - float(bone))
        out["sides"][side] = {
            "surface_elbow_along_mm": round(surface, 4),
            "surface_band_mm": ([round(float(v), 4) for v in band]
                                if band and len(band) == 2 else None),
            "surface_reference_mm": round(centre, 4),
            "reading": reading,
            "bone_elbow_along_mm": round(float(bone), 4),
            "disagreement_mm": round(disagreement, 4),
            "tolerance_mm": (None if tolerance is None
                             else round(tolerance, 4)),
            "candidate_band_mm": candidate_band}
        if tolerance:
            ratio = disagreement / tolerance
            out["sides"][side]["disagreement_over_tolerance"] = round(
                ratio, 4)
            if worst_ratio is None or ratio > worst_ratio:
                worst_ratio, worst_mm, worst_tolerance = (
                    ratio, disagreement, tolerance)

    if worst_ratio is not None:
        out["elbow_disagreement_over_tolerance"] = round(worst_ratio, 4)
        out["elbow_disagreement_mm"] = round(worst_mm, 4)
        out["elbow_tolerance_mm"] = round(worst_tolerance, 4)

    if len(elbows) == 2:
        first, second = (elbows[name] for name in sorted(elbows))
        out["surface_bilateral_difference_mm"] = round(
            abs(first - second), 4)

    step = ((compare.get("inputs") or {}).get(subject) or {}).get("step_mm")
    if step:
        out["surface_measurement_step_mm"] = float(step)

    if rig is not None:
        out["generic_fraction_joints"] = count_generic_joints(rig)
        out["joint_provenance"] = dict(rig.get("joint_provenance") or {})
    return out


def count_generic_joints(rig):
    """How many governed arm joints were NOT shown to be measured.

    SILENCE COUNTS AGAINST THE RIG. `g0_measure.py` placed this
    lineage's elbow at a hard-coded 0.5 of the |X| span between two
    percentiles and recorded no provenance at all, so a reader that
    treated a missing entry as "probably fine" would have cleared
    exactly the build Gary rejected.
    """
    declared = rig.get("joint_provenance") or {}
    citation = (rig.get("joint_provenance_citation") or {}).get(APPROVED_PROTECTED) or {}
    cited = bool(citation.get("candidate_id")) and citation.get("human_test_result") == "PASS"
    count = 0
    for name in GOVERNED_JOINTS:
        value = declared.get(name)
        if value == SOURCE_MEASURED:
            continue
        if value == APPROVED_PROTECTED and name in PROTECTABLE_JOINTS and cited:
            continue
        count += 1
    return count


def joint_mirror_residual_mm(board):
    """How exactly the two arm chains reflect through the YZ plane.

    Measured from the board's REST pose, whose `joint_mm` is the rig's
    own rest placement in millimetres. The reflection is
    ``(x, y, z) -> (-x, y, z)``: a POSITION mirrors by negating X alone.
    (A rotation AXIS does not -- it is a pseudo-vector and flips Y and
    Z instead -- and confusing the two is already a recorded trap in
    this repository. These are positions.)

    Returns None when the board does not carry both sides at rest,
    because a mirror residual with one side in it is not a number.
    """
    neutral = ((board.get("poses") or {}).get("neutral") or {})
    sides = neutral.get("sides") or {}
    if set(sides) != {"Left", "Right"}:
        return None
    left = sides["Left"].get("joint_mm") or {}
    right = sides["Right"].get("joint_mm") or {}
    worst = None
    for name, _ in MIRROR_PAIRS:
        if name not in left or name not in right:
            return None
        lx, ly, lz = (float(v) for v in left[name])
        rx, ry, rz = (float(v) for v in right[name])
        residual = max(abs(lx + rx), abs(ly - ry), abs(lz - rz))
        worst = residual if worst is None else max(worst, residual)
    return worst


def deformation_facts(board, landmarks=None, bands=None):
    """Facts about what the rig does to the skin when it is posed.

    `board` is an `af-arm-deformation-board/1` report. `bands` is an
    optional ``{side: (lo_mm, hi_mm)}`` of the elbow waist band, which
    is what "inside the biceps" is measured against; when it is absent
    it is read from `landmarks`.
    """
    poses = board.get("poses") or {}
    if not poses:
        raise ArmFactsError("the board report contains no poses")

    bands = {side: (float(lo), float(hi))
             for side, (lo, hi) in (bands or {}).items()}
    if not bands and landmarks:
        for side, entry in landmarks.items():
            band = (entry.get("elbow_waist") or {}).get("half_mm_band")
            if band and len(band) == 2:
                bands[side] = (float(band[0]), float(band[1]))

    out = {"poses_measured": 0, "flexion_poses_measured": 0,
           "segment_vertices": {}, "hinges": {}}
    collapse = None
    stretch = None
    intrusion_worst = None
    # REGION PERCENTILES AND HARD COUNTS (Gary, 2026-09-15): the single-
    # vertex extremes stay as diagnostics; the verdict reads the
    # segment's p01 / p99 over the poses, and the hard refusals read the
    # board's own fold, tear and self-intersection counts, each taken
    # OVER THE REST POSE's count so a fold the hand's collar carries at
    # rest is not charged to the arm.
    p01_collapse = None
    p99_stretch_to_90 = None
    p99_stretch_full = None
    hard = {"flipped_faces_over_rest": 0, "torn_edges": 0, "self_intersecting_pairs_over_rest": 0,
            "poses_with_hard_counts": 0}
    rest_hard = {}
    neutral = poses.get("neutral") or {}
    for side, row in (neutral.get("sides") or {}).items():
        if row.get("hard"):
            rest_hard[side] = row["hard"]

    for name, pose in sorted(poses.items()):
        sides = pose.get("sides") or {}
        if not sides:
            continue
        out["poses_measured"] += 1
        flexion = name in FLEXION_POSES
        if flexion:
            out["flexion_poses_measured"] += 1
        for side, row in sorted(sides.items()):
            if name != "neutral":
                # THE REST POSE IS THE HEAT PASS'S OWN CONTROL and is
                # exactly 1.0 everywhere by construction. Letting it
                # into the extremes would make every subject look
                # better than it is by exactly the amount it is a
                # tautology.
                for segment in ("upper", "lower"):
                    stats = row.get(segment)
                    if not stats:
                        continue
                    low = float(stats["min"])
                    high = float(stats["max"])
                    collapse = low if collapse is None else min(collapse,
                                                                low)
                    stretch = high if stretch is None else max(stretch,
                                                               high)
                    if "p01" in stats and "p99" in stats:
                        p01 = float(stats["p01"])
                        p99 = float(stats["p99"])
                        p01_collapse = p01 if p01_collapse is None else min(p01_collapse, p01)
                        if name in FULL_FLEXION_POSES:
                            p99_stretch_full = p99 if p99_stretch_full is None else max(p99_stretch_full, p99)
                        else:
                            p99_stretch_to_90 = p99 if p99_stretch_to_90 is None else max(p99_stretch_to_90, p99)
                h = row.get("hard")
                if h:
                    base = rest_hard.get(side) or {}
                    hard["poses_with_hard_counts"] += 1
                    hard["flipped_faces_over_rest"] += max(0, int(h.get("flipped_faces", 0)) - int(base.get("flipped_faces", 0)))
                    hard["torn_edges"] += int(h.get("torn_edges", 0))
                    hard["self_intersecting_pairs_over_rest"] += max(0, int(h.get("self_intersecting_pairs", 0))
                                                                     - int(base.get("self_intersecting_pairs", 0)))
            if name not in HINGE_POSES:
                continue
            prof = row.get("profile") or {}
            # THE HINGE IS WHERE THE SKIN ROTATES, when the board measured
            # it: the centre of the quarter-to-three-quarter rotation
            # transition. The strain centroid was the estimator before
            # the board carried rotation, and it stays beside the hinge
            # as a second reading; on a rig with no elbow support the two
            # agree to a bin, and on one WITH a support bone the centroid
            # drifts proximal of a hinge that did not move.
            hinge = prof.get("rotation_hinge_mm")
            estimator = "rotation transition midpoint"
            if hinge is None:
                hinge = prof.get("deformation_centroid_mm")
                estimator = "strain centroid"
            band = bands.get(side)
            if hinge is None or band is None:
                continue
            intrusion = band[0] - float(hinge)
            out["hinges"].setdefault(side, {})[name] = {
                "hinge_along_mm": round(float(hinge), 4),
                "hinge_estimator": estimator,
                "strain_centroid_mm": prof.get("deformation_centroid_mm"),
                "elbow_band_mm": [round(band[0], 4), round(band[1], 4)],
                "proximal_of_band_mm": round(intrusion, 4)}
            if intrusion_worst is None or intrusion > intrusion_worst:
                intrusion_worst = intrusion

    if collapse is not None:
        out["worst_collapse_ratio"] = round(collapse, 5)
        out["worst_stretch_ratio"] = round(stretch, 5)
        out["extremes_are_diagnostic"] = ("single-vertex extremes; the verdict reads the percentiles "
                                          "and the hard counts (Gary, 2026-09-15)")
    if p01_collapse is not None:
        out["p01_collapse_ratio"] = round(p01_collapse, 5)
    if p99_stretch_to_90 is not None:
        out["p99_stretch_ratio_to_90"] = round(p99_stretch_to_90, 5)
    if p99_stretch_full is not None:
        out["p99_stretch_ratio_full_flexion"] = round(p99_stretch_full, 5)
    if hard["poses_with_hard_counts"]:
        out.update({k: v for k, v in hard.items()})
    if intrusion_worst is not None:
        out["hinge_proximal_of_elbow_band_mm"] = round(intrusion_worst, 4)

    renders = board.get("renders") or []
    out["matched_render_frames"] = len(renders)
    # THE BOARD HOLDS ONE CAMERA SET FOR EVERY POSE AND PASS, derived
    # from the REST arm, which is what makes a before/after pair
    # comparable at all. `cameras` is therefore a single block keyed
    # "<side>.<view>", and a report that keyed it per pose would be
    # declaring the opposite.
    cameras = board.get("cameras") or {}
    out["render_cameras_matched"] = bool(
        renders and cameras and all("." in key for key in cameras))

    for side, row in (board.get("segment_vertex_counts") or {}).items():
        out["segment_vertices"][side] = dict(row)
    return out


def unity_facts(unity):
    """Facts about what Unity actually imported.

    The Unity assemble report for this lineage records NO BONE POSITIONS
    AT ALL, so this returns no delta and the gate reads UNMEASURED. That
    is the honest answer and it is not PASS: the comparison has not been
    made, and saying so is the point of having four verdicts instead of
    two.
    """
    bones = (unity or {}).get("bones") or {}
    worst = None
    rows = {}
    for name, row in sorted(bones.items()):
        delta = (row or {}).get("position_delta_mm")
        if delta is None:
            continue
        delta = abs(float(delta))
        rows[name] = round(delta, 6)
        worst = delta if worst is None else max(worst, delta)
    out = {"bones_compared": len(rows)}
    if worst is not None:
        out["worst_bone_position_delta_mm"] = round(worst, 6)
        out["per_bone_delta_mm"] = rows
    return out


def correctives_facts(doc):
    """What `factory.qa.armcorrectives` measured in Unity, as facts.

    Absent when no corrective document was supplied, so the gate reads
    UNMEASURED on a rig that declares no correctives -- which is the
    right answer only until the rig declares them; after that the
    document is required.
    """
    worst = (doc or {}).get("worst") or {}
    out = {}
    if "animator_weight_mismatch" in worst:
        out["corrective_animator_weight_mismatch"] = float(worst["animator_weight_mismatch"])
    if "contact_distance_difference_mm" in worst:
        out["corrective_contact_distance_difference_mm"] = float(worst["contact_distance_difference_mm"])
    if "corrected_skin_expected_to_baked_max_mm" in worst:
        out["corrective_skin_max_mm"] = float(worst["corrected_skin_expected_to_baked_max_mm"])
        out["corrective_skin_p99_mm"] = float(worst["corrected_skin_expected_to_baked_p99_mm"])
    if (doc or {}).get("refusals"):
        out["corrective_refusals"] = list(doc["refusals"])
    if (doc or {}).get("mechanism"):
        out["corrective_mechanism"] = doc["mechanism"]
    return out


def _correctives_drive(values):
    weight = float(values["arms_unity.corrective_animator_weight_mismatch"])
    dist = float(values["arms_unity.corrective_contact_distance_difference_mm"])
    skin = float(values["arms_unity.corrective_skin_max_mm"])
    measured = {"animator_weight_mismatch": round(weight, 5), "contact_distance_difference_mm": round(dist, 4),
                "corrected_skin_max_mm": round(skin, 4)}
    ok = (weight <= CORRECTIVE_WEIGHT_TOLERANCE and dist <= CORRECTIVE_DISTANCE_TOLERANCE_MM
          and skin <= CORRECTIVE_SKIN_TOLERANCE_MM)
    return ok, measured, {"animator_weight_mismatch": CORRECTIVE_WEIGHT_TOLERANCE,
                          "contact_distance_difference_mm": CORRECTIVE_DISTANCE_TOLERANCE_MM,
                          "corrected_skin_max_mm": CORRECTIVE_SKIN_TOLERANCE_MM}


def facts(compare=None, board=None, landmarks=None, unity=None,
          rig=None, subject="second", correctives=None):
    """Assemble every fact the arm gates read, from what is supplied.

    A document that is not supplied leaves its facts ABSENT, and an
    absent fact is UNMEASURED at the gate -- never PASS. A document that
    IS supplied and does not contain what it should produces a number
    that fails, because "we looked and found nothing" and "we did not
    look" are different statements and only one of them is an excuse.
    """
    out = {"schema": SCHEMA}
    if compare is not None:
        out["arms_source"] = source_facts(
            compare, landmarks=landmarks, subject=subject, rig=rig)
    elif rig is not None:
        out["arms_source"] = {
            "generic_fraction_joints": count_generic_joints(rig),
            "joint_provenance": dict(rig.get("joint_provenance") or {})}
    if board is not None:
        out["arms_deformation"] = deformation_facts(
            board, landmarks=landmarks)
        residual = joint_mirror_residual_mm(board)
        if residual is not None:
            out.setdefault("arms_source", {})[
                "joint_mirror_residual_mm"] = round(residual, 9)
    if unity is not None:
        out["arms_unity"] = unity_facts(unity)
    if correctives is not None:
        out.setdefault("arms_unity", {}).update(correctives_facts(correctives))
    return out


# =====================================================================
# 2. THE GATES
# =====================================================================

def _sides_independently_measured(values):
    """FAIL a bit-exact mirror laid over a surface that is not mirrored.

    Two facts, and the defect is the CONJUNCTION of them. Neither is a
    defect alone: an armature whose sides mirror exactly is correct on a
    symmetric character, and a surface whose sides differ is just a
    hand-made mesh. Together they say the rig was authored once and
    reflected, and therefore that at most one side was ever measured.

    The floor is the surface measurement's OWN step. A bilateral
    difference smaller than the probe's station spacing is not evidence
    of anything, and a mirror residual below it is not evidence of
    exactness either -- so the same number bounds both halves, and the
    gate cannot convict a rig on noise it produced itself.
    """
    mirror = float(values["arms_source.joint_mirror_residual_mm"])
    surface = float(values["arms_source.surface_bilateral_difference_mm"])
    step = float(values["arms_source.surface_measurement_step_mm"])
    mirrored = mirror < step
    asymmetric = surface >= step
    measured = {"joint_mirror_residual_mm": round(mirror, 6),
                "surface_bilateral_difference_mm": round(surface, 4),
                "measurement_step_mm": round(step, 4),
                "armature_is_mirrored": mirrored,
                "surface_is_asymmetric": asymmetric}
    return (not (mirrored and asymmetric)), measured, {
        "refuses": "a joint mirror residual under the measurement step "
                   "while the two surfaces differ by at least one step"}


def _renders_are_matched(values):
    """A render set is matched or it is not evidence.

    Frames from cameras that moved between subjects are a before and an
    after of two different photographs. The board derives its cameras
    from the REST arm and holds them for every pose, pass and subject;
    this asserts that the report it wrote says so.
    """
    frames = int(values["arms_deformation.matched_render_frames"])
    matched = bool(values["arms_deformation.render_cameras_matched"])
    return ((frames > 0 and matched),
            {"frames": frames, "cameras_matched": matched},
            {"frames": "> 0", "cameras_matched": True})


def _build_gates():
    return [
        Gate("arm_elbow_agrees_with_source",
             "the armature's elbow must sit within the subject's own "
             "measured elbow waist band. The tolerance is that band's "
             "half-width -- how sharply THIS arm's elbow is defined -- "
             "so the gate compares a ratio against 1.0 and carries no "
             "millimetre figure of its own. Lord Z's worn candidate "
             "measures 47.11 mm of disagreement against a 12.0 mm band "
             "half-width. The band is the SOURCE landmark's, projected "
             "onto the comparison axis, when the profile carries it "
             "(factory.qa.armprofile --landmarks): a 2,700-triangle "
             "candidate sampled every 4 mm cannot resolve a half-"
             "millimetre band, and read 2 mm where the sculpt measures "
             "22 (gate-calibration.md, 2026-09-15)",
             ["arms_source.elbow_disagreement_over_tolerance"],
             kind="le", limit=1.0,
             fails_on={"lord-z 7f33522a3c39": 3.9258},
             unit="disagreement / source-derived tolerance"),

        Gate("arm_forearm_starts_at_the_elbow",
             "the skin's hinge under flexion may not sit proximal of "
             "the visible elbow waist band. When it does, the forearm "
             "bone begins inside the biceps and the upper arm folds "
             "where no joint is. Lord Z's worn candidate hinges 43.7 "
             "to 52.5 mm proximal of its own elbow band, in every one "
             "of the three pure flexion poses and on both sides",
             ["arms_deformation.hinge_proximal_of_elbow_band_mm"],
             kind="le", limit=0.0,
             fails_on={"lord-z 7f33522a3c39": 52.506},
             unit="mm proximal of the elbow band",
             absolute=True,
             absolute_why="the band edge is already the subject's own "
                          "measurement, so the comparison is scaled "
                          "before it reaches here; being inside the "
                          "upper arm by any amount at all is the "
                          "defect, and there is no avatar-relative "
                          "quantity of 'a little bit inside the "
                          "biceps'"),

        Gate("arm_joints_are_source_measured",
             "every governed arm joint must be recorded as derived from "
             "the subject's own source mesh. A fixed fraction, a mirror "
             "of the other side, a borrowed landmark, a generic "
             "humanoid template and SILENCE all count as generic -- "
             "silence loudest, because `g0_measure.py` placed this "
             "lineage's elbow at a hard-coded 0.5 of an |X| span and "
             "recorded nothing at all",
             ["arms_source.generic_fraction_joints"],
             kind="eq", equals=0,
             fails_on={"lord-z 7f33522a3c39": 8},
             unit="joints",
             absolute=True,
             absolute_why="a count of zero is zero; there is no "
                          "avatar-relative number of joints that may "
                          "come from a guess"),

        Gate("arm_deformation_volume",
             "the first percentile of either arm segment may not lose "
             "more volume under any posed measurement than the "
             "heatmap's own blue end. A REGION reading, not a vertex: "
             "the single-vertex extremes are reported beside it as "
             "diagnostics (Gary, 2026-09-15). Lord Z's worn candidate "
             "collapsed to 0.32826 at one vertex inside the LEFT biceps "
             "at 90 degrees; its p01 is what this gate would have read",
             ["arms_deformation.p01_collapse_ratio"],
             kind="ge", limit=COLLAPSE_FLOOR,
             fails_on={"lord-z 7f33522a3c39 (worst vertex)": 0.32826},
             unit="radial ratio against rest, p01 of the segment"),

        Gate("arm_deformation_stretch",
             "and the 99th percentile may not stretch past 1.35 in any "
             "pose up to 90 degrees of flexion or a 75 degree roll. "
             "Provisional calibration: gate-calibration.md",
             ["arms_deformation.p99_stretch_ratio_to_90"],
             kind="le", limit=P99_STRETCH_TO_90,
             fails_on={"lord-z 7f33522a3c39 (worst vertex, roll)": 1.44389},
             unit="radial ratio against rest, p99 of the segment"),

        Gate("arm_deformation_stretch_full_flexion",
             "at full flexion (120 degrees) the 99th percentile may not "
             "stretch past 1.50: skin over a real olecranon extends by "
             "40-50% there, so 1.35 would refuse an arm that bends the "
             "way an arm bends. Provisional calibration: "
             "gate-calibration.md",
             ["arms_deformation.p99_stretch_ratio_full_flexion"],
             kind="le", limit=P99_STRETCH_FULL_FLEXION,
             fails_on={"lord-z c84108c4 (worst vertex, flex120)": 1.6797},
             unit="radial ratio against rest, p99 of the segment"),

        Gate("arm_no_folded_faces",
             "no arm face may fold over under any pose: a face whose "
             "posed normal opposes the mean normal of its neighbours is "
             "an inversion, and it renders as a dark slit. Counted over "
             "the rest pose's own count, so a fold the approved hand's "
             "collar carries at rest is not charged here",
             ["arms_deformation.flipped_faces_over_rest"],
             kind="eq", equals=0,
             fails_on={"lord-z 2.6.3": 40},
             unit="faces",
             absolute=True,
             absolute_why="a fold is a fold: there is no avatar-relative "
                          "number of faces that may render inside out, and "
                          "the count is already taken over the subject's own "
                          "rest pose"),

        Gate("arm_no_torn_edges",
             "no arm edge may reach three times its rest length under "
             "any pose. No skin stretches by 200%; an edge that does is "
             "two vertices the weights sent to different bones across "
             "a crease",
             ["arms_deformation.torn_edges"],
             kind="eq", equals=0,
             fails_on={"lord-z 2.6.3": 28},
             unit="edges",
             absolute=True,
             absolute_why="a tear is a tear: the ratio is already relative "
                          "to the subject's own rest edge length, so no "
                          "avatar-relative allowance remains to be made"),

        Gate("arm_no_self_intersection",
             "no two non-adjacent arm faces may pass through each other "
             "under any pose, over the rest pose's own count. Lord Z's "
             "rebuilt arm at 2.6.3 crossed itself 84 times inside the "
             "LEFT elbow crease at 120 degrees",
             ["arms_deformation.self_intersecting_pairs_over_rest"],
             kind="eq", equals=0,
             fails_on={"lord-z 2.6.3": 292},
             unit="face pairs",
             absolute=True,
             absolute_why="skin does not pass through skin; the count is "
                          "already taken over the subject's own rest pose, "
                          "and a crossing is a crossing at any avatar size"),

        Gate("arm_sides_independently_measured",
             "an armature whose arm joints mirror to under the surface "
             "measurement's own step, laid over a surface whose two "
             "elbows differ by at least one step, was authored once and "
             "reflected. Lord Z's worn candidate mirrors to "
             "0.000000000 mm over surface elbows 4 mm apart. Neither "
             "fact is a defect alone, which is why this gate carries "
             "its own comparison and refuses a threshold override",
             ["arms_source.joint_mirror_residual_mm",
              "arms_source.surface_bilateral_difference_mm",
              "arms_source.surface_measurement_step_mm"],
             check=_sides_independently_measured,
             fails_on={"lord-z 7f33522a3c39": 0.0},
             unit="mm"),

        Gate("arm_unity_bind_matches_blender",
             "the arm bone positions Unity imported must match the "
             "verified Blender/FBX values. Blender to FBX to Unity was "
             "measured lossless to 0.000132 mm on this lineage, so a "
             "hundredth of a millimetre is two orders of margin. The "
             "shipped assemble report records NO BONE POSITIONS AT "
             "ALL, so this gate reads UNMEASURED -- which is not PASS",
             ["arms_unity.worst_bone_position_delta_mm"],
             kind="le", limit=BIND_TOLERANCE_MM,
             fails_on={},
             unit="mm",
             absolute=True,
             absolute_why="a round trip that is supposed to change "
                          "nothing is judged against zero, not against "
                          "the size of the avatar"),

        Gate("arm_correctives_drive_in_unity",
             "the corrective shapes the board measured must be the shapes "
             "the ASSEMBLED avatar drives: the contact markers survive the "
             "FBX (the distance Unity reads at each flexion equals "
             "Blender's), the FX blend tree turns that distance into the "
             "weights Blender's driver produced, and the baked skin at 90 "
             "and 120 degrees is the corrected frame. A Blender-only "
             "driver is not sufficient (Gary, 2026-09-15); this gate reads "
             "Unity's own bake",
             ["arms_unity.corrective_animator_weight_mismatch",
              "arms_unity.corrective_contact_distance_difference_mm",
              "arms_unity.corrective_skin_max_mm"],
             check=_correctives_drive,
             fails_on={"a rig whose keys did not export": "UNMEASURED, not PASS"},
             unit="weight / mm / mm",
             absolute=True,
             absolute_why="a round trip that is supposed to reproduce a "
                          "frame is judged against that frame, not "
                          "against the avatar's size"),

        Gate("arm_deformation_actually_posed",
             "an arm verdict needs at least three flexion poses behind "
             "it. A REST-POSE MEASUREMENT CANNOT SEE A DEFORMATION "
             "DEFECT -- that is how a rig that hinges 54 mm inside the "
             "biceps passed 43 numeric gates -- so no quantity of "
             "static geometry checks substitutes for one posed one",
             ["arms_deformation.flexion_poses_measured"],
             kind="ge", limit=MIN_FLEXION_POSES,
             fails_on={"a static-geometry-only report": 0},
             unit="poses",
             absolute=True,
             absolute_why="45, 90 and 120 degrees is the declared pose "
                          "set; three is that list's length and not a "
                          "number invented here"),

        Gate("arm_deformation_rendered",
             "and it needs frames, from cameras that did not move. A "
             "numeric PASS with no matched deformation renders is the "
             "exact shape of the green days that ended with Gary in a "
             "headset looking at rubber arms",
             ["arms_deformation.matched_render_frames",
              "arms_deformation.render_cameras_matched"],
             check=_renders_are_matched,
             fails_on={"a numbers-only report": 0},
             unit="frames"),
    ]


#: The gates, in the order the eight refusal conditions are written.
GATES = tuple(_build_gates())

#: By name, for a contract to select from.
BY_NAME = {gate.name: gate for gate in GATES}

#: The names, so a motion contract can require them as a set.
REGISTERED_GATE_NAMES = tuple(gate.name for gate in GATES)


def register_all(replace: bool = False):
    """Add every arm gate to the live library.

    A CALL, never an import side effect -- see the module docstring.
    """
    from factory.motion import gates as library
    return [library.register(gate, replace=replace) for gate in GATES]


def evaluate(arm_facts, gates=None):
    """Every arm gate's verdict against one facts document."""
    return [gate.evaluate(arm_facts) for gate in (gates or GATES)]


# =====================================================================
# 3. THE COMMAND LINE
# =====================================================================
#
#     python -m factory.qa.armgates --compare <arm-profile-compare.json>
#         --board <arm-deformation.json> --landmarks <source-arm-landmarks.json>
#         [--rig <stage report carrying joint_provenance>]
#         [--unity <unity bind comparison>] [--subject second] --out <verdicts.json>
#
# Assembles the facts from the documents named, evaluates every gate,
# writes both, and exits 1 on any verdict that is not PASS. A document
# that is not named leaves its gates UNMEASURED, which is also exit 1:
# the CLI cannot be talked into a green by being given less.

def _read_json(path):
    import json
    from pathlib import Path
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256_file(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(prog="python -m factory.qa.armgates")
    parser.add_argument("--compare")
    parser.add_argument("--board")
    parser.add_argument("--landmarks")
    parser.add_argument("--rig", help="a document carrying joint_provenance "
                                      "(an arm-joint-correction stage report)")
    parser.add_argument("--unity")
    parser.add_argument("--correctives", help="factory.qa.armcorrectives output")
    parser.add_argument("--subject", default="second",
                        choices=("first", "second"))
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    docs = {}
    inputs = {}
    for name in ("compare", "board", "landmarks", "rig", "unity", "correctives"):
        path = getattr(args, name)
        if path:
            docs[name] = _read_json(path)
            inputs[name] = {"path": str(path), "sha256": _sha256_file(path)}
        else:
            docs[name] = None
            inputs[name] = None

    arm_facts = facts(compare=docs["compare"], board=docs["board"],
                      landmarks=docs["landmarks"], unity=docs["unity"],
                      rig=docs["rig"], subject=args.subject,
                      correctives=docs["correctives"])
    verdicts = evaluate(arm_facts)
    summary = {}
    for row in verdicts:
        summary[row["status"]] = summary.get(row["status"], 0) + 1
    out = {"schema": "af-arm-gate-verdicts/1",
           "inputs": inputs,
           "facts": arm_facts,
           "verdicts": verdicts,
           "summary": summary,
           "all_pass": all(row["status"] == "PASS" for row in verdicts)}
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(out, indent=1, sort_keys=True, default=float)
                     + chr(10))
    for row in verdicts:
        print("%-38s %-10s %s" % (row["gate"], row["status"],
                                  row.get("value", "")))
    print("summary", json.dumps(summary, sort_keys=True), "->", target)
    return 0 if out["all_pass"] else 1


if __name__ == "__main__":                                # pragma: no cover
    raise SystemExit(main())
