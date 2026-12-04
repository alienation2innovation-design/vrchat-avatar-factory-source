"""THE DEFORMATION AROUND THE CORRECTED ELBOW, authored rather than blended.

`lord_z_arm_joint_correction` placed both elbow joints on the source's
own elbow-waist centroid and re-split the arm mass with one smoothstep
along the source centreline. Measured on its output (`4976a20e`, FINDINGS
section 14), that was enough to put the hinge at the elbow and to stop
the biceps deforming -- and not enough for the deformation extremes.
Gary's 2026-09-14 decision: keep the joints, author the deformation
around them, and find out whether what remains is weight distribution,
elbow-support topology, bone roll or missing twist distribution.

Tested one at a time on `4976a20e` (the probe is recorded in section
15 of FINDINGS):

  * WEIGHT DISTRIBUTION -- yes, and it was the whole of the extremes.
    Every one of the board's worst vertices sat on a 6-10 mm edge whose
    two ends had UpperArm shares 0.29-0.54 apart, because the nearest-
    station arc lookup is not smooth on a mesh that is not a clean tube:
    two vertices 8 mm apart snapped to stations 25 mm apart in arc. The
    share field's Laplacian residual was 0.28 against a p95 of 0.03.
    Umbrella-smoothing the ARC over the mesh adjacency before the blend
    is taken from it took flex90 1.60 -> 1.40, flex120 1.75 -> 1.54 and
    roll 2.06 -> 1.68, without widening anything.
  * BONE ROLL -- cannot be it. The board rotates about axes derived from
    bone POSITIONS, and linear blend skinning applies `posed x inverse(rest)`
    per bone; a roll change multiplies both by the same rotation and
    cancels. Roll matters to Unity's muscle axes, not to this skin.
  * TOPOLOGY -- cannot change a ratio. Edge stretch is a ratio of the
    same edge before and after; subdividing the elbow band makes the
    same strain field finer, not smaller. It would make the fold render
    smoother and is not touched, because the rest surface is Meshy's.
  * TWIST DISTRIBUTION -- missing. A forearm roll was absorbed by the
    elbow blend alone, one seam ~90 mm wide, because nothing else could
    move. And the physics of the remainder: a single two-bone hinge
    must stretch the outer elbow and fold the inner one by r*theta over
    the blend width, which no blend narrower than the whole arm brings
    under the heatmap's bounds at 120 degrees.

So this stage adds the two helper mechanisms a VRChat/Unity rig can
actually carry -- both are ordinary deform bones driven by rotation
constraints, which the VRChat SDK (3.7+) supports as VRC Constraints --
and authors the weights around them from the source's own landmarks:

  1. `{Side}ElbowSupport`, parented to the UpperArm, resting exactly as
     the LowerArm rests, driven at HALF the LowerArm's rotation
     (Blender: Copy Rotation, world/world, influence 0.5; Unity:
     VRCRotationConstraint, source LowerArm, weight 0.5). The ring at
     the joint follows the half rotation, so the fold is two hinges of
     theta/2 instead of one of theta.
  2. `{Side}LowerArmTwist`, parented to the LowerArm, on the forearm
     axis, driven by the Hand's twist about that axis only (Blender:
     Copy Rotation of the Hand, local/local, Y only; Unity:
     VRCRotationConstraint, source Hand, local space, Y only). The
     forearm skin ramps from LowerArm at the elbow to LowerArmTwist at
     the source's `wrist_waist`, so a hand twist is spread over the
     forearm instead of taken at one seam.

REVISED 2026-09-15 (FINDINGS 20), on the approved rebuild: THREE
helpers -- `{Side}LowerArmTwistHalf` at influence 0.5 sits between the
LowerArm and the full twist so no row blends rotations more than 37.5
degrees apart; the Hand's roll is read on the twist bones' own axes
(`LOCAL_OWNER_ORIENT`, 75.00 of 75); the ramp runs from the elbow to
--twist-rigid-mm short of the hand collar's first real Hand row; and
`s` is a GEODESIC from the elbow ring (--arc geodesic, unsmoothed),
because the nearest-station arc is ambiguous inside a bent crease.

WEIGHTS, per vertex with arm mass, along the source arc `s`:

    f = 1 - smoothstep(s over elbow +- half)           UpperArm share
    h = 1 - smoothstep(|s - elbow| / half)             ElbowSupport bump
    t = smoothstep(s from elbow+half to wrist_waist)   twist ramp
    UpperArm      = m (1-h) f
    ElbowSupport  = m h
    LowerArm      = m (1-h)(1-f)(1-t)
    LowerArmTwist = m (1-h)(1-f) t

where `m` is the mass the two arm bones already held on that vertex.
Every other group on every vertex is left bit-identical.

THE WRIST SEAM IS RELABELLED, NOT RE-AUTHORED. Distal of the wrist
waist the twist ramp is 1.0, so every row there that carries LowerArm
mass -- the seam the wrist stage authored, on both the forearm and the
hand side of the interface -- has that mass moved to LowerArmTwist and
nothing else changed. Under every motion except a hand twist the twist
bone IS the LowerArm, so the approved wrist behaves identically; under
a hand twist it now turns with the hand instead of wrapping. The stage
proves the relabel row by row: LowerArm_before == LowerArm_after +
LowerArmTwist_after to 1e-9, Hand and digit weights untouched, Hand and
digit bones untouched. This is the one place the correction touches
rows the wrist stage wrote, and it is named so Gary can veto it.

    python -m tools.lb_qa lord_z_arm_deformation -- \
        --subject <0.9.2 rigged.blend> --out <dir> \
        --landmarks docs/r14/evidence/z28-arm-divergence/source-arm-landmarks.json \
        --centreline docs/r14/evidence/z28-arm-divergence/source-arm-centreline.json \
        [--blend-half-radii 1.0] [--support-half-radii 1.0] [--smooth-iterations 20]

It approves nothing. `arm_deformation_board` on this output, through the
worn candidate's cameras, is the measurement; appearance is Gary's.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_arm_deformation')

from blender_scripts.authoring import (                  # noqa: E402
    lord_z_arm_joint_correction as joint)
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder_mod  # noqa: E402

SCHEMA = "af-arm-deformation-author/1"
STAGE = "lord_z_arm_deformation"

ELBOW_LANDMARK = "elbow_waist"
MASK_PROXIMAL = "proximal_waist"
TWIST_END_LANDMARK = "wrist_waist"

DEFAULT_BLEND_HALF_RADII = 1.0
DEFAULT_SUPPORT_HALF_RADII = 2.0
DEFAULT_SMOOTH_ITERATIONS = 60
#: where the LowerArm -> LowerArmTwist ramp begins, distal of the elbow,
#: in elbow section radii. Independent of the blend width so that a wide
#: elbow blend cannot squeeze the twist into a short ramp at the wrist.
DEFAULT_TWIST_START_RADII = 0.0
#: the ramp SHAPE. A smoothstep concentrates its slope in the middle of
#: the band, 1.5x the mean, and the skin's strain follows the slope; a
#: linear ramp spreads the same total strain uniformly across the band,
#: which is the minimum possible peak for a given width. Measured, not
#: assumed -- see the sweep in FINDINGS section 15.
DEFAULT_PROFILE = "linear"


def ramp(t, profile):
    """0 -> 1 over t in [0, 1], clamped, in the declared shape."""
    t = np.clip(t, 0.0, 1.0)
    if profile == "smoothstep":
        return t * t * (3.0 - 2.0 * t)
    if profile == "linear":
        return t
    if profile == "eased":
        # LINEAR WITH C1 ENDS. A linear ramp has a slope discontinuity where
        # it begins: on the Left biceps 85 mm above the elbow, where the
        # support share starts, that kink read as a blade-like groove at 90
        # degrees (FINDINGS 21). Quadratic ease over the outer quarter at
        # each end removes the kink for a 1.33x mid slope, where a full
        # smoothstep's 1.5x left the corrective solver short of the limits.
        e = 0.25
        k = 1.0 / (1.0 - e)                  # the mid slope that makes the pieces meet
        return np.where(t < e, k * t * t / (2.0 * e),
                        np.where(t > 1.0 - e, 1.0 - k * (1.0 - t) ** 2 / (2.0 * e), k * (t - e / 2.0)))
    raise SystemExit("REFUSED: unknown profile %r" % (profile,))
#: inside the arm proper a vertex is on the arm within this many section
#: radii; at the wrist seam, where the section flattens to aspect ~2 and
#: the hand's collar rows sit off the forearm axis, the relabel reaches
#: further so that no seam row is left behind with LowerArm mass.
PERP_RADII = 1.5
PERP_RADII_SEAM = 3.0
#: a row is on the hand collar when it carries at least this much Hand
#: mass; below it is the baseline copy's dust
SEAM_HAND_MASS = 0.1
SUM_TOLERANCE = 1.0e-6
WEIGHT_FLOOR = 1.0e-6
RELABEL_TOLERANCE = 1.0e-9
NEWLINE = chr(10)

sha256_of = joint.sha256_of
_args = joint._args
_refuse = joint._refuse
smoothstep = joint.smoothstep


#: TWO TWIST BONES, NOT ONE (2026-09-15). A vertex blended between a
#: LowerArm at 0 and a twist bone at 75 degrees is scaled by cos(37.5)
#: = 0.79 at the middle of the ramp -- the candy-wrapper dip -- and the
#: forearm's faces at different depths cross one another (68 crossings
#: on the Right at 300-325 mm, FINDINGS 20). With a half-twist bone in
#: between, no vertex blends rotations more than 37.5 degrees apart and
#: the dip is cos(18.75) = 0.95. The half bone copies the Hand's Y at
#: influence 0.5 (Unity: VRCRotationConstraint weight 0.5).
DEFAULT_TWIST_BONES = 2


def helper_names(side, twist_bones=DEFAULT_TWIST_BONES):
    names = {"support": "%sElbowSupport" % side, "twist": "%sLowerArmTwist" % side}
    if int(twist_bones) >= 2:
        names["twist_half"] = "%sLowerArmTwistHalf" % side
    return names


def load_evidence(landmarks_path, centreline_path, subject, subject_sha):
    """The joint stage's checks, plus chain of custody through it.

    The centreline was measured against the WORN candidate. This stage's
    subject is the joint-corrected one, whose stage report declares the
    worn candidate as its subject and proves every mesh identical, so
    the registration offset still applies. Anything less is refused.
    """
    landmarks = json.loads(Path(landmarks_path).read_text(encoding="utf-8"))
    centreline = json.loads(Path(centreline_path).read_text(encoding="utf-8"))
    problems = []
    cand_sha = (centreline.get("candidate") or {}).get("sha256")
    custody = {"centreline_candidate_sha256": cand_sha, "subject_sha256": subject_sha}
    if cand_sha != subject_sha:
        # walk the stage reports upward: each hop must declare its subject
        # and prove every mesh identical, until the measured candidate is
        # reached. Five hops is generous; a chain longer than that is a
        # lineage nobody should trust by transitivity anyway.
        # WHAT A HOP MAY BE. An identical mesh (a joint or weight stage);
        # or a stage that proves every OLD vertex bit-identical and adds
        # only geometry that is the registered source itself -- the arm
        # rebuild (2026-09-15): the cut, the reclaim and the assembly each
        # prove their survivors unchanged, and the new arm is the Meshy
        # master translated by this very offset, which is the strongest
        # custody a centreline can have.
        # ONE definition of what a hop may prove: lord_z_shoulder_joint_correction.custody_chain
        reached, hops = shoulder_mod.custody_chain(subject, cand_sha, max_hops=24)
        if not reached:
            problems.append(
                "the centreline was measured against %s; the subject is %s and "
                "no chain of stage reports proves an identical mesh descending "
                "from that candidate" % (str(cand_sha)[:12], subject_sha[:12]))
        custody["hops"] = hops
    offset = (centreline.get("registration") or {}).get("offset_mm")
    if not offset or len(offset) != 3:
        problems.append("centreline carries no registration offset_mm")
    sides = {}
    for side in ("Left", "Right"):
        stations = (centreline.get("sides") or {}).get(side, {}).get("stations")
        if not stations:
            problems.append("centreline has no %s stations" % side)
            continue
        by_centre = {tuple(s["centre_mm"]): s for s in stations}
        rows = landmarks.get(side) or {}
        for name in (ELBOW_LANDMARK, MASK_PROXIMAL, TWIST_END_LANDMARK):
            row = rows.get(name)
            if row is None:
                problems.append("%s landmark %s is absent" % (side, name))
            elif tuple(row["centre_mm"]) not in by_centre:
                problems.append("%s landmark %s is not a station of the "
                                "centreline" % (side, name))
        sides[side] = {"stations": stations, "landmarks": rows}
    return landmarks, centreline, offset, sides, custody, problems


def parent_provenance(subject):
    """Every `joint_provenance` recorded along the subject's lineage,
    merged, nearest record winning -- the shoulder stage's walker."""
    from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder
    return shoulder.parent_provenance(subject)


def main():
    args = _args()
    for required in ("subject", "out", "landmarks", "centreline"):
        if not args.get(required):
            _refuse("--%s is required" % required)
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    half_radii = float(args.get("blend_half_radii", DEFAULT_BLEND_HALF_RADII))
    support_radii = float(args.get("support_half_radii", DEFAULT_SUPPORT_HALF_RADII))
    support_influence = float(args.get("support_influence", 0.5))
    arc_mode = str(args.get("arc", "plane"))
    if arc_mode not in ("centreline", "geodesic", "plane"):
        _refuse("--arc is centreline, geodesic or plane")
    # a geodesic arc is continuous by construction and is NOT smoothed: sixty
    # umbrella passes pulled two rows 8 mm apart to arcs 14 mm apart (a
    # support-share step of 0.15 that folded the inner forearm under every
    # roll); the centreline arc still needs its smoothing for the seams the
    # nearest-station lookup leaves
    smooth_iterations = int(args.get("smooth_iterations", 0 if arc_mode in ("geodesic", "plane") else DEFAULT_SMOOTH_ITERATIONS))
    twist_start_radii = float(args.get("twist_start_radii", DEFAULT_TWIST_START_RADII))
    twist_bones = int(args.get("twist_bones", DEFAULT_TWIST_BONES))
    # WHERE THE TWIST RAMP ENDS. `wrist_waist`: the source landmark, 73-83
    # mm proximal of the Hand head, so the last third of the forearm is
    # pure twist and the ramp spends 75 degrees over ~110 mm of arc --
    # 1.0 deg/mm at the smoothstep's middle, which is where the Right
    # forearm crossed itself 49-68 times under a hand roll (FINDINGS 20).
    # `seam`: the ramp reaches 1.0 at the hand collar's proximal ring --
    # the first row carrying Hand mass -- so the whole forearm shares the
    # roll, as a forearm does (the radius turns about the ulna along its
    # full length), at ~0.4 deg/mm.
    twist_end = str(args.get("twist_end", "seam"))
    twist_profile = str(args.get("twist_profile", "linear"))
    if twist_profile not in ("linear", "smoothstep"):
        _refuse("--twist-profile is linear or smoothstep")
    twist_rigid_mm = float(args.get("twist_rigid_mm", 40.0))
    # LOCAL: the Hand's rotation in its own rest frame, Y extracted last (ZXY) --
    # 74.57 degrees of a 75 degree roll, because the Hand bone is not collinear
    # with the forearm. LOCAL_OWNER_ORIENT: the same rotation re-expressed on
    # the TWIST bone's axes, whose Y IS the forearm, so the roll is pure Y.
    twist_target_space = str(args.get("twist_target_space", "LOCAL_OWNER_ORIENT"))
    if twist_target_space not in ("LOCAL", "LOCAL_OWNER_ORIENT"):
        _refuse("--twist-target-space is LOCAL or LOCAL_OWNER_ORIENT")
    if twist_end not in ("wrist_waist", "seam"):
        _refuse("--twist-end is wrist_waist or seam")
    if twist_bones not in (1, 2):
        _refuse("--twist-bones is 1 or 2")
    profile_shape = str(args.get("profile", DEFAULT_PROFILE))
    ramp(np.array([0.5]), profile_shape)
    for name, value in (("blend-half-radii", half_radii),
                        ("support-half-radii", support_radii)):
        if not (0.0 < value <= 4.0):
            _refuse("--%s %r is outside (0, 4]" % (name, value))
    if smooth_iterations < 0:
        _refuse("--smooth-iterations must be >= 0")

    subject_sha = sha256_of(subject)
    landmarks, centreline, offset_mm, sides, custody, problems = load_evidence(
        args["landmarks"], args["centreline"], subject, subject_sha)
    if problems:
        _refuse("; ".join(problems))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(args.get("armature", "Beeruz_Armature"))
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    if arm.matrix_world != arm.matrix_world.Identity(4) or \
            body.matrix_world != body.matrix_world.Identity(4):
        _refuse("armature or body carries a non-identity world transform")

    # RE-AUTHORING ON A REBUILT ARM. The socket carried the 0.9.7 helper
    # bones and the rebuilt arm carries baseline copies of their weights;
    # with --reauthor yes the helper bones are removed, their mass folded
    # back into LowerArm (both rest as LowerArm), and the stage authors
    # them again from the new mesh. Recorded, never silent.
    reauthor = {"requested": str(args.get("reauthor", "no")).lower() == "yes", "removed_bones": [],
                "folded_rows": {}}
    if reauthor["requested"]:
        existing = [hn for side in ("Left", "Right") for hn in helper_names(side, 2).values()
                    if hn in arm.data.bones]
        for side in ("Left", "Right"):
            hn = helper_names(side, 2)
            lo = "%sLowerArm" % side
            for ob in [o for o in bpy.data.objects if o.type == "MESH"]:
                gl = ob.vertex_groups.get(lo)
                folded = 0
                for name in hn.values():
                    g = ob.vertex_groups.get(name)
                    if g is None:
                        continue
                    if gl is None:
                        gl = ob.vertex_groups.new(name=lo)
                    for v in ob.data.vertices:
                        w = next((e.weight for e in v.groups if e.group == g.index), 0.0)
                        if w > 0.0:
                            cur = next((e.weight for e in v.groups if e.group == gl.index), 0.0)
                            gl.add([v.index], cur + w, "REPLACE")
                            folded += 1
                    ob.vertex_groups.remove(g)
                if folded:
                    reauthor["folded_rows"][ob.name + ":" + side] = folded
        if existing:
            bpy.context.view_layer.objects.active = arm
            bpy.ops.object.mode_set(mode="EDIT")
            for name in existing:
                eb = arm.data.edit_bones.get(name)
                if eb is not None:
                    arm.data.edit_bones.remove(eb)
            bpy.ops.object.mode_set(mode="OBJECT")
            reauthor["removed_bones"] = existing
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    n = len(body.data.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    body.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)


    report = {
        "schema": SCHEMA, "stage": STAGE,
        "subject": str(subject), "subject_sha256": subject_sha,
        "mesh": body.name, "armature": arm.name, "vertices": n,
        "units": {"scale_length_mm_per_unit": scale_mm},
        "evidence": {
            "landmarks": {"path": str(Path(args["landmarks"])),
                          "sha256": sha256_of(args["landmarks"])},
            "centreline": {"path": str(Path(args["centreline"])),
                           "sha256": sha256_of(args["centreline"]),
                           "schema": centreline.get("schema"),
                           "registration_offset_mm": offset_mm},
            "custody": custody},
        "parameters": {"blend_half_radii": half_radii,
                       "support_half_radii": support_radii, "support_influence": support_influence,
                       "smooth_iterations": smooth_iterations,
                       "twist_start_radii": twist_start_radii, "twist_bones": twist_bones,
                       "twist_end": twist_end, "twist_profile": twist_profile, "arc": arc_mode,
                       "twist_rigid_mm": twist_rigid_mm, "twist_target_space": twist_target_space,
                       "profile": profile_shape,
                       "twist_ramp": ("from elbow_arc + twist_start_radii x radius to the %s arc minus "
                                      "twist_rigid_mm; 1.0 beyond it (t from the geodesic arc when --arc geodesic)"
                                      % ("hand collar's first Hand row" if twist_end == "seam" else "wrist_waist landmark")),
                       "perp_radii": PERP_RADII, "perp_radii_seam": PERP_RADII_SEAM,
                       "relabel_tolerance": RELABEL_TOLERANCE},
        "helpers": {}, "sides": {}, "refusals": [], "reauthor": reauthor,
    }

    plan = {}
    for side in ("Left", "Right"):
        up, lo, hd = ("%s%s" % (side, k) for k in ("UpperArm", "LowerArm", "Hand"))
        hn = helper_names(side, twist_bones)
        for name in (up, lo, hd):
            if name not in arm.data.bones:
                _refuse("bone %s is absent" % name)
        for name in hn.values():
            if name in arm.data.bones:
                _refuse("bone %s already exists; this stage authors it once" % name)
        rows = sides[side]["landmarks"]
        cl = joint.Centreline(sides[side]["stations"], offset_mm, scale_mm)
        elbow_arc, elbow_idx = cl.arc_of_landmark(rows[ELBOW_LANDMARK], offset_mm, scale_mm)
        prox_arc, _ = cl.arc_of_landmark(rows[MASK_PROXIMAL], offset_mm, scale_mm)
        wrist_arc, wrist_idx = cl.arc_of_landmark(rows[TWIST_END_LANDMARK], offset_mm, scale_mm)
        wrist_waist_arc = wrist_arc
        if twist_end == "seam":
            hand_group = body.vertex_groups.get(hd)
            # the collar's first ring is the first row carrying REAL Hand
            # mass; the baseline copy left Hand dust under 0.02 as far as
            # 50 mm proximal of it (68 / 139 rows), which is not a seam
            hand_rows = [v.index for v in body.data.vertices
                         if hand_group is not None and any(g.group == hand_group.index and g.weight >= SEAM_HAND_MASS
                                                           for g in v.groups)]
            if not hand_rows:
                _refuse("%s: no row carries Hand mass, so the seam cannot be located" % side)
            hco = np.empty(len(hand_rows) * 3, dtype=np.float64)
            for i, vi in enumerate(hand_rows):
                hco[3 * i:3 * i + 3] = body.data.vertices[vi].co
            _i, harc, hperp = cl.locate(hco.reshape(-1, 3))
            near = hperp <= PERP_RADII_SEAM * float(cl.eqr[wrist_idx])
            if not near.any():
                _refuse("%s: no Hand row lies within the seam radius of the centreline" % side)
            wrist_arc = float(np.min(harc[near]))
            if wrist_arc <= wrist_waist_arc:
                _refuse("%s: the hand collar's first row (arc %.1f mm) is not distal of the wrist waist (%.1f mm)"
                        % (side, wrist_arc * scale_mm, wrist_waist_arc * scale_mm))
        radius = float(cl.eqr[elbow_idx])
        half = half_radii * radius
        support_half = support_radii * radius
        twist_start = elbow_arc + twist_start_radii * radius
        # the joint stage placed the LowerArm head ON the landmark centroid;
        # this stage requires that, because its bump is centred on it.
        head = np.array(arm.data.bones[lo].head_local, dtype=np.float64)
        target = (np.array(rows[ELBOW_LANDMARK]["centre_mm"]) - np.array(offset_mm)) / scale_mm
        if np.linalg.norm(head - target) * scale_mm > 0.01:
            _refuse("%s LowerArm head is %.3f mm from the elbow landmark; run "
                    "lord_z_arm_joint_correction first" % (
                        side, np.linalg.norm(head - target) * scale_mm))
        if not (prox_arc < elbow_arc - max(half, support_half)
                and elbow_arc + max(half, support_half) < wrist_arc
                and twist_start < wrist_arc):
            _refuse("%s bands do not nest: prox %.1f, elbow %.1f, half %.1f, "
                    "support %.1f, wrist %.1f mm" % (
                        side, prox_arc * scale_mm, elbow_arc * scale_mm,
                        half * scale_mm, support_half * scale_mm, wrist_arc * scale_mm))
        plan[side] = {"up": up, "lo": lo, "hd": hd, "hn": hn, "cl": cl,
                      "elbow_arc": elbow_arc, "prox_arc": prox_arc,
                      "wrist_arc": wrist_arc, "half": half,
                      "support_half": support_half, "radius": radius,
                      "twist_start": twist_start}
        report["sides"][side] = {"bands": {
            "elbow_arc_mm": round(elbow_arc * scale_mm, 3),
            "blend_arc_mm": [round((elbow_arc - half) * scale_mm, 3),
                             round((elbow_arc + half) * scale_mm, 3)],
            "support_arc_mm": [round((elbow_arc - support_half) * scale_mm, 3),
                               round((elbow_arc + support_half) * scale_mm, 3)],
            "twist_ramp_arc_mm": [round(twist_start * scale_mm, 3),
                                  round(wrist_arc * scale_mm, 3)],
            "twist_end": twist_end,
            "wrist_waist_arc_mm": round(wrist_waist_arc * scale_mm, 3),
            "mask_proximal_arc_mm": round(prox_arc * scale_mm, 3),
            "elbow_section_radius_mm": round(radius * scale_mm, 4),
            "wrist_section_radius_mm": round(float(cl.eqr[wrist_idx]) * scale_mm, 4)}}

    # ---- 1. the helper bones ---------------------------------------
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebs = arm.data.edit_bones
        for side, p in plan.items():
            e_up, e_lo = ebs[p["up"]], ebs[p["lo"]]
            lower_dir = (Vector(e_lo.tail) - Vector(e_lo.head)).normalized()
            lower_len = (Vector(e_lo.tail) - Vector(e_lo.head)).length
            lower_z = Vector(e_lo.z_axis)
            # ElbowSupport: rests AS the LowerArm rests, parented to the UpperArm
            sup = ebs.new(p["hn"]["support"])
            sup.head = Vector(e_lo.head)
            sup.tail = Vector(e_lo.head) + lower_dir * (0.4 * lower_len)
            sup.align_roll(lower_z)
            sup.parent = e_up
            sup.use_connect = False
            sup.use_deform = True
            # LowerArmTwist: on the forearm axis, from mid-forearm to the wrist
            tw = ebs.new(p["hn"]["twist"])
            tw.head = Vector(e_lo.head) + lower_dir * (0.5 * lower_len)
            tw.tail = Vector(e_lo.tail)
            tw.align_roll(lower_z)
            tw.parent = e_lo
            tw.use_connect = False
            tw.use_deform = True
            if "twist_half" in p["hn"]:
                # LowerArmTwistHalf: the same axis, the proximal half of the forearm
                th = ebs.new(p["hn"]["twist_half"])
                th.head = Vector(e_lo.head) + lower_dir * (0.25 * lower_len)
                th.tail = Vector(e_lo.head) + lower_dir * (0.5 * lower_len)
                th.align_roll(lower_z)
                th.parent = e_lo
                th.use_connect = False
                th.use_deform = True
            report["helpers"][side] = {
                name: {"head_mm": [round(v * scale_mm, 4) for v in ebs[name].head],
                       "tail_mm": [round(v * scale_mm, 4) for v in ebs[name].tail],
                       "parent": ebs[name].parent.name,
                       "roll_deg": round(np.degrees(ebs[name].roll), 4),
                       "z_axis_vs_lowerarm_deg": round(np.degrees(
                           Vector(ebs[name].z_axis).angle(lower_z)), 4)}
                for name in p["hn"].values()}
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    for side, p in plan.items():
        pb_sup = arm.pose.bones[p["hn"]["support"]]
        c = pb_sup.constraints.new("COPY_ROTATION")
        c.name = "af_half_of_lowerarm"
        c.target = arm
        c.subtarget = p["lo"]
        c.influence = support_influence
        c.mix_mode = "REPLACE"
        c.owner_space = "WORLD"
        c.target_space = "WORLD"
        pb_tw = arm.pose.bones[p["hn"]["twist"]]
        c = pb_tw.constraints.new("COPY_ROTATION")
        c.name = "af_hand_twist_only"
        c.target = arm
        c.subtarget = p["hd"]
        c.use_x, c.use_y, c.use_z = False, True, False
        c.mix_mode = "REPLACE"
        c.owner_space = "LOCAL"
        c.target_space = twist_target_space
        # MEASURED, not chosen: for a +-75 degree hand roll about the
        # forearm axis the twist bone takes 68.2 / -71.4 degrees under the
        # default XYZ order and 74.6 / -74.3 under ZXY -- Y extracted last,
        # which is a swing-then-twist reading and is also the order Unity
        # applies its Euler angles in (Z, X, then Y).
        c.euler_order = "ZXY"
        if "twist_half" in p["hn"]:
            pb_th = arm.pose.bones[p["hn"]["twist_half"]]
            c2 = pb_th.constraints.new("COPY_ROTATION")
            c2.name = "af_hand_half_twist_only"
            c2.target = arm
            c2.subtarget = p["hd"]
            c2.use_x, c2.use_y, c2.use_z = False, True, False
            c2.mix_mode = "REPLACE"
            c2.owner_space = "LOCAL"
            c2.target_space = twist_target_space
            c2.euler_order = "ZXY"
            c2.influence = 0.5
        report["helpers"][side]["constraints"] = {
            p["hn"]["support"]: {"kind": "COPY_ROTATION", "source": p["lo"],
                                 "influence": support_influence, "space": "WORLD/WORLD",
                                 "unity": "VRCRotationConstraint source %s weight %s, "
                                          "all axes, world space" % (p["lo"], support_influence)},
            p["hn"]["twist"]: {"kind": "COPY_ROTATION", "source": p["hd"],
                               "axes": "Y only", "space": "LOCAL/LOCAL",
                               "unity": "VRCRotationConstraint source %s weight 1.0, "
                                        "Y only, solve in local space" % p["hd"]}}
        if "twist_half" in p["hn"]:
            report["helpers"][side]["constraints"][p["hn"]["twist_half"]] = {
                "kind": "COPY_ROTATION", "source": p["hd"], "axes": "Y only", "influence": 0.5,
                "space": "LOCAL/LOCAL",
                "unity": "VRCRotationConstraint source %s weight 0.5, Y only, solve in local space" % p["hd"]}
    bpy.context.view_layer.update()

    # ---- 2. the weights ---------------------------------------------
    adjacency = {}
    for edge in body.data.edges:
        a, b = int(edge.vertices[0]), int(edge.vertices[1])
        adjacency.setdefault(a, []).append(b)
        adjacency.setdefault(b, []).append(a)
    groups = {g.name: g for g in body.vertex_groups}
    rows_before = before["rows"]
    relabel_rows = {}
    arc_field = {}   # per side: vertex -> [arc_raw_mm, arc_mm, t, f, h, beyond]; written beside the output
    touched_sets = {}
    for side, p in plan.items():
        up, lo = p["up"], p["lo"]
        sup_name, tw_name = p["hn"]["support"], p["hn"]["twist"]
        g_up, g_lo = groups[up], groups[lo]
        g_sup = body.vertex_groups.new(name=sup_name)
        g_tw = body.vertex_groups.new(name=tw_name)
        th_name = p["hn"].get("twist_half")
        g_th = body.vertex_groups.new(name=th_name) if th_name else None
        members = np.array(sorted(i for i, r in rows_before.items()
                                  if up in r or lo in r), dtype=np.int64)
        idx, arc, perp = p["cl"].locate(co[members])
        radius_at = p["cl"].eqr[idx]
        position = {int(v): k for k, v in enumerate(members)}
        geodesic = None
        if arc_mode in ("geodesic", "plane"):
            # THE ARC IS A GEODESIC FROM THE ELBOW RING (2026-09-15). The nearest
            # centreline station is ambiguous inside a bent crease: two rows 12
            # mm apart on the inner elbow read stations 21 mm apart, and the
            # support share stepped 0.22 across that edge -- which is the fold
            # that came back under every roll however finely the face was split
            # (FINDINGS 20). Walking the SURFACE from the ring where the arm
            # crosses the elbow plane gives a parameter that is continuous by
            # construction, on the crease and on the olecranon alike.
            import heapq
            elbow_pt = np.array(arm.data.bones[lo].head_local, dtype=np.float64)
            u_head = np.array(arm.data.bones[up].head_local, dtype=np.float64)
            h_head = np.array(arm.data.bones[p["hd"]].head_local, dtype=np.float64)
            u_dir = (elbow_pt - u_head) / np.linalg.norm(elbow_pt - u_head)
            l_dir = (h_head - elbow_pt) / np.linalg.norm(h_head - elbow_pt)
            n_pl = u_dir + l_dir
            n_pl /= np.linalg.norm(n_pl)
            sdist = (co[members] - elbow_pt) @ n_pl
            dist = np.full(len(members), np.inf)
            heap = []
            for k, vi in enumerate(members):
                for j in adjacency.get(int(vi), ()):
                    kj = position.get(j)
                    if kj is not None and sdist[k] * sdist[kj] <= 0.0:
                        d0 = abs(float(sdist[k]))
                        if d0 < dist[k]:
                            dist[k] = d0
                            heapq.heappush(heap, (d0, k))
                        break
            while heap:
                d, k = heapq.heappop(heap)
                if d > dist[k]:
                    continue
                vi = int(members[k])
                for j in adjacency.get(vi, ()):
                    kj = position.get(j)
                    if kj is None:
                        continue
                    nd = d + float(np.linalg.norm(co[vi] - co[j]))
                    if nd < dist[kj]:
                        dist[kj] = nd
                        heapq.heappush(heap, (nd, kj))
            reached = np.isfinite(dist)
            if arc_mode == "plane":
                # THE SIGNED DISTANCE TO THE ELBOW PLANE. A geodesic has a cut
                # locus: on the anterior biceps the shortest paths from the ring
                # switch route and the field's gradient kinks along a line, which
                # reads as a blade-like groove at 90 degrees (FINDINGS 21). The
                # plane distance is linear everywhere; along a forearm bent 10
                # degrees from the plane normal it under-reads arc by 1.5%.
                reached = np.ones(len(members), dtype=bool)
                geodesic = p["elbow_arc"] + sdist
            else:
                geodesic = np.where(reached, p["elbow_arc"] + np.sign(sdist) * dist, arc)
            geo_vs_centreline = float(np.abs(geodesic[reached] - arc[reached]).max()) if reached.any() else 0.0
            arc = geodesic
            # the seam, on the same ruler: the least geodesic arc among the collar's rows
            hand_group_ = body.vertex_groups.get(p["hd"])
            collar_k = [k for k, vi in enumerate(members)
                        if hand_group_ is not None and reached[k]
                        and any(g.group == hand_group_.index and g.weight >= SEAM_HAND_MASS
                                for g in body.data.vertices[int(vi)].groups)
                        and perp[k] <= PERP_RADII_SEAM * radius_at[k]]
            if twist_end == "seam" and collar_k:
                p["wrist_arc"] = float(np.min(arc[collar_k]))
            report["sides"][side]["arc"] = {
                "mode": "signed distance to the elbow plane" if arc_mode == "plane" else "geodesic from the elbow ring", "ring_normal": [round(float(x), 6) for x in n_pl],
                "unreached_rows": int((~reached).sum()),
                "max_abs_difference_to_centreline_arc_mm": round(geo_vs_centreline * scale_mm, 3),
                "seam_arc_mm": round(p["wrist_arc"] * scale_mm, 3)}
        beyond = arc >= p["wrist_arc"]
        on_arm = np.where(beyond, perp <= PERP_RADII_SEAM * radius_at,
                          perp <= PERP_RADII * radius_at)
        mask = (arc >= p["prox_arc"]) & on_arm
        movable = mask & ~beyond

        def residual(vals):
            worst = 0.0
            for k, vi in enumerate(members):
                if not movable[k]:
                    continue
                nb = [position[j] for j in adjacency.get(int(vi), ()) if j in position]
                if nb:
                    worst = max(worst, abs(vals[k] - float(np.mean(vals[nb]))))
            return worst

        arc_raw = arc.copy()
        res_before = residual(arc)
        # INVERSE-EDGE-LENGTH WEIGHTS (2026-09-15). A uniform mean over the
        # graph is not a Laplacian on an irregular mesh: where 7 mm edges
        # crowd one side of a vertex and a 30 mm edge sits on the other,
        # sixty uniform averages drag the arc 20-30 mm toward the crowd,
        # and the forearm's twist ramp then read t=0.56 and t=0.93 on two
        # vertices eight millimetres apart (17.98 mm of arc per mm of
        # edge, FINDINGS 20). Weighting each neighbour by 1/edge length
        # makes the fixed point a geometric harmonic field again.
        inv_len = {}
        for k, vi in enumerate(members):
            for j in adjacency.get(int(vi), ()):
                if j in position:
                    length = float(np.linalg.norm(co[int(vi)] - co[j]))
                    inv_len[(k, position[j])] = 1.0 / max(length, 1e-6)
        for _ in range(smooth_iterations):
            nxt = arc.copy()
            for k, vi in enumerate(members):
                if not movable[k]:
                    continue
                nb = [position[j] for j in adjacency.get(int(vi), ()) if j in position]
                if nb:
                    w = np.array([inv_len[(k, m)] for m in nb])
                    nxt[k] = float(np.dot(w, arc[nb]) / w.sum())
            arc = nxt
        res_after = residual(arc)
        arc_shift = float(np.abs(arc[movable] - arc_raw[movable]).max()) if movable.any() else 0.0
        # the steepest arc gradient across one edge, in mm of arc per mm of
        # edge; the arc cannot honestly change faster than the surface is
        # long, so anything well above 1.0 is a snap the smoothing left
        edge_grad = 0.0
        for k, vi in enumerate(members):
            if not mask[k]:
                continue
            for j in adjacency.get(int(vi), ()):
                if j in position:
                    length = float(np.linalg.norm(co[int(vi)] - co[j]))
                    if length > 1e-9:
                        edge_grad = max(edge_grad, abs(arc[k] - arc[position[j]]) / length)

        e, half, sh = p["elbow_arc"], p["half"], p["support_half"]
        f = 1.0 - ramp((arc - (e - half)) / (2.0 * half), profile_shape)
        h = 1.0 - ramp(np.abs(arc - e) / sh, profile_shape)
        # the twist ramp keeps the smoothstep: measured, a linear twist
        # ramp starting inside the elbow crease raised hand_roll_in from
        # 1.23 to 1.52 while the linear flexion ramps lowered flex120
        # --twist-rigid-mm before the seam the ramp is already 1.0, so the
        # collar's own rows and the forearm rows beside them turn as one
        # body: the collar carries 1.3 mm slivers whose overlap state
        # flickers under a half-degree of differential twist (FINDINGS 20)
        twist_end_arc = p["wrist_arc"] - twist_rigid_mm / scale_mm
        t = ramp((arc - p["twist_start"]) / max(twist_end_arc - p["twist_start"], 1e-9), twist_profile)
        # the rigid zone is read from the RAW arc: smoothing pulls the arc a few
        # millimetres near the end and left rows at t = 0.988 beside rows at 1.0
        t = np.where(beyond | (arc_raw >= twist_end_arc), 1.0, t)

        stray_seam = 0
        dust = []
        touched, changed = 0, 0
        profile = {}
        arc_field.setdefault(side, {})
        for k, vi in enumerate(members):
            if mask[k]:
                arc_field[side][int(vi)] = [round(float(arc_raw[k]) * scale_mm, 2), round(float(arc[k]) * scale_mm, 2),
                                            round(float(t[k]), 4), round(float(f[k]), 4), round(float(h[k]), 4),
                                            bool(beyond[k])]
        for k, vi in enumerate(members):
            row = rows_before[int(vi)]
            mass = row.get(up, 0.0) + row.get(lo, 0.0)
            if mass <= 0.0:
                continue
            if not mask[k]:
                if arc_raw[k] >= p["wrist_arc"] and row.get(lo, 0.0) > 0.0:
                    # the subject carries three vertices -- a leg and two
                    # tail vertices, 690-820 mm off the arm -- holding
                    # RightLowerArm DUST under 1e-3. Pre-existing, left
                    # exactly as found, and named; a real seam row left
                    # behind is still a refusal.
                    if row.get(lo, 0.0) < 1e-3:
                        dust.append({"vertex": int(vi), "lowerarm_weight": row.get(lo, 0.0),
                                     "perp_mm": round(float(perp[k]) * scale_mm, 1)})
                    else:
                        stray_seam += 1
                continue
            w_up = mass * (1.0 - h[k]) * f[k]
            w_sup = mass * h[k]
            forearm_mass = mass * (1.0 - h[k]) * (1.0 - f[k])
            tk = float(t[k])
            if g_th is not None:
                # three twist levels (0, 1/2, 1): a vertex blends only the two it sits between
                if tk <= 0.5:
                    w_lo, w_th, w_tw = forearm_mass * (1.0 - 2.0 * tk), forearm_mass * 2.0 * tk, 0.0
                else:
                    w_lo, w_th, w_tw = 0.0, forearm_mass * 2.0 * (1.0 - tk), forearm_mass * (2.0 * tk - 1.0)
            else:
                w_lo = forearm_mass * (1.0 - tk)
                w_th = 0.0
                w_tw = forearm_mass * tk
            if beyond[k]:
                # the seam: pure relabel, recorded for the identity check
                w_up, w_sup = row.get(up, 0.0), 0.0
                w_lo, w_th, w_tw = 0.0, 0.0, row.get(lo, 0.0)
                relabel_rows[int(vi)] = (side, row.get(lo, 0.0))
            touched += 1
            new = {up: w_up, lo: w_lo, sup_name: w_sup, tw_name: w_tw}
            if th_name:
                new[th_name] = w_th
            if any(abs(new[g] - row.get(g, 0.0)) > 1e-12 for g in new):
                changed += 1
            writes = [(g_up, w_up), (g_lo, w_lo), (g_sup, w_sup), (g_tw, w_tw)]
            if g_th is not None:
                writes.append((g_th, w_th))
            # the floor drops a 1e-7 share; the rest is rescaled so the arm mass
            # is returned exactly (a smoothstep profile left two rows 2e-6 short)
            kept_total = sum(w for _g, w in writes if w > WEIGHT_FLOOR)
            if kept_total > 0.0 and abs(kept_total - mass) > 0.0:
                writes = [(g, (w * mass / kept_total) if w > WEIGHT_FLOOR else w) for g, w in writes]
            for g, w in writes:
                if w > WEIGHT_FLOOR:
                    g.add([int(vi)], float(w), "REPLACE")
                else:
                    g.remove([int(vi)])
            b = int(np.floor(arc[k] * scale_mm / 10.0)) * 10
            profile.setdefault(b, []).append((w_up / mass, w_sup / mass, w_lo / mass, w_th / mass, w_tw / mass))
        touched_sets[side] = set(int(v) for v in members[mask])
        step_now = 0.0
        share_now = {int(vi): ((1.0 - h[k]) * f[k], h[k]) for k, vi in enumerate(members) if mask[k]}
        for vi, (fu, hs) in share_now.items():
            for j in adjacency.get(vi, ()):
                if j in share_now:
                    step_now = max(step_now, abs(fu - share_now[j][0]),
                                   abs(hs - share_now[j][1]))
        report["sides"][side]["weights"] = {
            "members_with_arm_mass": int(len(members)),
            "in_mask": int(mask.sum()),
            "seam_rows_relabelled": int(sum(1 for v in relabel_rows if relabel_rows[v][0] == side)),
            "seam_rows_with_lowerarm_mass_left_unrelabelled": stray_seam,
            "dust_rows_far_from_arm_left_as_found": dust,
            "rows_rewritten": touched, "rows_changed": changed,
            "arc_smoothing": {"iterations": smooth_iterations,
                              "arc_residual_mm_before": round(res_before * scale_mm, 4),
                              "arc_residual_mm_after": round(res_after * scale_mm, 4),
                              "steepest_arc_gradient_per_edge": round(edge_grad, 4),
                              "max_shift_from_raw_arc_mm": round(arc_shift * scale_mm, 4),
                              "weights": "inverse edge length",
                              "largest_share_step_across_one_edge": round(step_now, 4)},
            "profile_by_arc_bin_mm": {
                str(b): [round(float(np.mean([v[i] for v in vals])), 4) for i in range(5)]
                for b, vals in sorted(profile.items())},
            "profile_columns": ["UpperArm", "ElbowSupport", "LowerArm", "LowerArmTwistHalf", "LowerArmTwist"]}
        if stray_seam:
            report["refusals"].append(
                "%s: %d rows distal of the wrist waist still carry LowerArm "
                "mass and were not relabelled; a twist seam would remain"
                % (side, stray_seam))

    # ---- 3. prove the scope ------------------------------------------
    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
             "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    unchanged = {"materials": before["materials"] == after["materials"],
                 "meshes": {}, "bones_changed": [], "bones_added": [],
                 "bones_unchanged": 0, "bones_float_noise_max": 0.0,
                 "vertex_rows_changed_outside_mask": 0,
                 "protected_group_rows_changed": 0,
                 "relabel_identity_violations": 0,
                 "rows_not_summing_to_one": 0}
    for name, d in before["meshes"].items():
        diff = [k for k, v in d.items() if after["meshes"].get(name, {}).get(k) != v]
        unchanged["meshes"][name] = "identical" if not diff else diff
        if diff:
            report["refusals"].append("mesh %s changed in %s" % (name, diff))
    if not unchanged["materials"]:
        report["refusals"].append("materials changed")
    added = {n for p in plan.values() for n in p["hn"].values()}
    for name in after["bones"]:
        if name not in before["bones"]:
            unchanged["bones_added"].append(name)
            if name not in added:
                report["refusals"].append("unexpected bone %s appeared" % name)
    for name, d in before["bones"].items():
        delta = float(np.abs(after["bones"][name]["matrix_local"] - d["matrix_local"]).max())
        if delta > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(name)
            report["refusals"].append("bone %s changed by %.3e" % (name, delta))
        else:
            unchanged["bones_unchanged"] += 1
            unchanged["bones_float_noise_max"] = max(unchanged["bones_float_noise_max"], delta)
    arm_groups = {p[k] for p in plan.values() for k in ("up", "lo")} | added
    allowed = touched_sets["Left"] | touched_sets["Right"]
    sums_bad = 0
    for vi, row_b in rows_before.items():
        row_a = after["rows"][vi]
        for g in set(row_b) | set(row_a):
            if abs(row_b.get(g, 0.0) - row_a.get(g, 0.0)) <= 1e-12:
                continue
            if g in arm_groups and vi in allowed:
                continue
            if g in arm_groups:
                unchanged["vertex_rows_changed_outside_mask"] += 1
            else:
                unchanged["protected_group_rows_changed"] += 1
        if row_a and abs(sum(row_a.values()) - 1.0) > SUM_TOLERANCE \
                and abs(sum(row_b.values()) - 1.0) <= SUM_TOLERANCE:
            sums_bad += 1
        if vi in relabel_rows:
            side, lo_before = relabel_rows[vi]
            p = plan[side]
            lo_after = row_a.get(p["lo"], 0.0) + row_a.get(p["hn"]["twist"], 0.0)
            if abs(lo_after - lo_before) > RELABEL_TOLERANCE \
                    or abs(row_a.get(p["up"], 0.0) - row_b.get(p["up"], 0.0)) > 1e-12 \
                    or row_a.get(p["hn"]["support"], 0.0) > 0.0:
                unchanged["relabel_identity_violations"] += 1
    unchanged["rows_not_summing_to_one"] = sums_bad
    unchanged["seam_rows_relabelled"] = len(relabel_rows)
    for key, why in (("vertex_rows_changed_outside_mask", "arm-group rows changed outside the mask"),
                     ("protected_group_rows_changed", "rows of a protected group changed"),
                     ("relabel_identity_violations", "seam rows were not a pure LowerArm->Twist relabel"),
                     ("rows_not_summing_to_one", "rows stopped summing to one")):
        if unchanged[key]:
            report["refusals"].append("%d %s" % (unchanged[key], why))
    report["unchanged"] = unchanged
    provenance, unmeasured = parent_provenance(subject)
    # THE HAND JOINTS ARE APPROVED AND PROTECTED, not source-measured
    # here. Gary physically wore lord-z:Windows:LOCAL_BUILD_TEST:
    # 7f33522a3c39:9f1c0b4652b4 on 2026-09-13 and recorded HANDS PASS
    # (chronicle/lord-z/events.jsonl, human_test_result, feature hands),
    # and his 2026-09-14 decision says approved Hand positions may be
    # recorded and protected and must not be moved without contradictory
    # source evidence. None exists: the source wrist_waist landmark sits
    # 73-83 mm proximal of the Hand head (FINDINGS 12.5), which is where
    # a wrist joint sits relative to the arm's wrist waist, not a
    # disagreement. This stage asserts the Hand bones unchanged.
    for p in plan.values():
        provenance[p["hd"]] = "approved_protected"
    report["joint_provenance"] = provenance
    report["joint_provenance_citation"] = {
        "approved_protected": {
            "candidate_id": "lord-z:Windows:LOCAL_BUILD_TEST:7f33522a3c39:9f1c0b4652b4",
            "human_test_result": "PASS", "feature": "hands", "worn_utc": "2026-09-13T22:22",
            "chronicle": "chronicle/lord-z/events.jsonl",
            "decision": "Gary, 2026-09-14: approved Hand positions may be recorded and "
                        "protected; they must not be moved without contradictory source "
                        "evidence",
            "hand_bones_unchanged_here": True}}
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    report["approves"] = ("NOTHING. Two helper bones per side and an authored "
                          "share field; the deformation is measured by "
                          "arm_deformation_board on this output through the worn "
                          "candidate's cameras, and appearance is Gary's.")

    if report["refusals"]:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "arm_deformation.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))

    # THE GARMENTS FOLLOW THE SKIN THEY SIT ON. The band and the cuff are
    # their own objects with baseline weights copied from the old arm;
    # after the body's arm field is authored, every garment vertex takes
    # the weights of the nearest body face, interpolated, so the strap
    # and the arm under it deform as one.
    report["garments"] = {}
    for ob in [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("Beeruz_Arm")]:
        for g in body.vertex_groups:
            if g.name not in ob.vertex_groups:
                ob.vertex_groups.new(name=g.name)
        bpy.context.view_layer.objects.active = ob
        for other in bpy.data.objects:
            other.select_set(other is ob)
        mod = ob.modifiers.new("skin_weights", "DATA_TRANSFER")
        mod.object = body
        mod.use_vert_data = True
        mod.data_types_verts = {"VGROUP_WEIGHTS"}
        mod.vert_mapping = "POLYINTERP_NEAREST"
        mod.layers_vgroup_select_src = "ALL"
        mod.layers_vgroup_select_dst = "NAME"
        mod.mix_mode = "REPLACE"
        bpy.ops.object.modifier_apply(modifier=mod.name)
        sums = [sum(e.weight for e in v.groups) for v in ob.data.vertices]
        report["garments"][ob.name] = {"vertices": len(ob.data.vertices),
                                       "row_sum_min_max": [round(min(sums), 6), round(max(sums), 6)],
                                       "weights": "transferred from the body, nearest face interpolated"}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "arc_field.json").write_text(
        json.dumps({"columns": ["arc_raw_mm", "arc_mm", "twist_t", "flex_f", "support_h", "beyond"],
                    "sides": arc_field}, separators=(",", ":")) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"],
               "subject_sha256": report["subject_sha256"],
               "parameters": report["parameters"], "helpers": report["helpers"],
               "joint_provenance": report["joint_provenance"],
               "joint_provenance_citation": report["joint_provenance_citation"],
               "joint_provenance_inherited_unmeasured": report["joint_provenance_inherited_unmeasured"],
               "unchanged": unchanged}))
    (out_dir / "arm_deformation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({s: {"bands": v["bands"], "weights": {k: vv for k, vv in v["weights"].items()
                                                             if k != "profile_by_arc_bin_mm"}}
                      for s, v in report["sides"].items()}, indent=2, sort_keys=True, default=float))
    print(json.dumps({"unchanged": unchanged, "output": report["output"]},
                     indent=2, sort_keys=True, default=float))
    print("<<<ARM_DEFORMATION_OK>>>")


if __name__ == "__main__":
    main()
