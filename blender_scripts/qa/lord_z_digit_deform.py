"""Amendment item 9: validate the digit rig by ACTUAL DEFORMATION. READ ONLY.

Gary's RIG-AUTHORITY AMENDMENT, 2026-09-13, item 9:

    Validate using actual deformation: relaxed hand, fully open hand,
    fist, PIP/DIP curls, thumb opposition, wrist flexion and rotation;
    no collapsing, candy-wrapper twisting, clipping, stretching or
    broken wrist seam.

WHY THIS IS A NEW STAGE AND NOT A REUSE. `blender_scripts/qa/posed_hand_probe.py`
has the right TECHNIQUE and the wrong subject: it is bound to the
thumbprobe / pad-coordinates lineage, a canonical palm frame those
fixtures share, and a three-finger region map. This rig has five digits,
fifteen bones a side, and no pad fixture. `blender_scripts/authoring/qa_deform.py`
is the v2 builder's 54-bone `weights.json` harness and does not describe
this armature either. What carries over is the rule, and it is Gary's,
2026-09-06:

    "use BLENDER'S ACTUAL EVALUATED SKINNED MESH read-only...
     never save the .blend."

So every number below comes from `object.evaluated_get(depsgraph)` after
the armature modifier has actually run. There is no `save_mainfile` in
this file and no export of the posed shape; the poses are set on an
in-memory copy and discarded when the process exits.

WHAT IS MEASURED, and why each one is the named defect rather than a
proxy for it.

  COLLAPSING and CANDY-WRAPPER TWISTING are one measurement. Both are a
  loss of GIRTH at a joint or in a twisted cuff, so each bone's region is
  cut at REST into station slices, and each slice's girth is the mean
  distance of its own vertices from their own centroid. That quantity is
  invariant under any rigid motion of the slice, so a slice that merely
  swings with the bone reports 1.000, and only a slice that is actually
  wrung or flattened reports less. Membership is fixed at rest, so the
  same vertices are compared in every pose.

  STRETCHING is per-edge length ratio against rest, over the hand and
  cuff. An LBS skin legitimately compresses on the inside of a 95-degree
  flex, so both tails are reported with their counts and their worst
  offenders named, not just a maximum.

  CLIPPING is triangle-triangle intersection between region pairs,
  through Blender's own `BVHTree.overlap`. It is reported as INTRODUCED
  pairs: the rest pose is measured first and its pairs are subtracted,
  because neighbouring regions share a border and touch at rest, and a
  raw count would report that shared border as a defect in every pose.

  A BROKEN WRIST SEAM is the same two instruments aimed at the ring of
  vertices where the Hand region meets the LowerArm region: the strain on
  the edges that cross it, and the girth of the ring itself.

WHAT IS DERIVED RATHER THAN ASSUMED. The direction a finger curls is not
declared here. For each digit the curl axis is the axis perpendicular to
both that digit's own proximal bone and its own hand's measured palm
normal, and its SIGN is chosen by probing: the proximal bone is rotated
fifteen degrees each way and the sign kept is the one that carries that
digit's own distal region toward its own palm centroid. The probe and its
two distances are recorded. No sign convention is trusted and no
coordinate is copied from the other hand, which is amendment item 5 held
through to the validation.

WHAT THIS APPROVES. Nothing. It measures deformation and reports it.
Whether the hands LOOK right is Gary's.
"""
from __future__ import annotations

import hashlib
import json
import math
import pathlib
import sys
from collections import defaultdict

import bpy                                            # noqa: F401
import numpy as np
from mathutils import Matrix, Quaternion, Vector      # noqa: F401
from mathutils.bvhtree import BVHTree                 # noqa: F401

HERE = pathlib.Path(__file__).resolve()
REPO = HERE.parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-digit-deform/1"

SIDES = ("Left", "Right")
DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
LINKS = ("Proximal", "Intermediate", "Distal")

#: Slices per bone region. Six separates a joint neighbourhood from a
#: shaft on a digit whose whole region is a few hundred vertices, and is
#: few enough that each slice keeps a population worth a mean.
SLICES_PER_BONE = 6
MIN_SLICE_VERTS = 4

#: Declared verdict thresholds, stated beside the measurements they
#: judge so a reader can disagree with a threshold without having to
#: re-derive the measurement.
GIRTH_MIN_RATIO = 0.70       # below this a slice is visibly wrung or flat
STRAIN_MAX = 1.50            # an edge half again its rest length is visible
STRAIN_MIN = 0.60
# A strain RATIO is evidence only when its rest edge is long enough for the
# ratio to mean a visible distance. Below this, report the number and do
# not let it become a defect by itself.
STRAIN_MIN_EDGE_M = 0.0005
#: A RATIO IS NOT A DISTANCE, AND SKIN IS SEEN AS A DISTANCE.
#: A 0.7 mm edge posed at 2.6 mm breaks the 1.5 bound by a mile and has
#: moved 1.9 mm; a 4.0 mm edge posed at 9.1 mm breaks it by less and has
#: moved 5.1 mm. Counting them as one finding each says the first is the
#: worse hand. So every failing edge is ALSO measured in millimetres of
#: actual change, and the count of those over this floor is reported
#: beside the count of ratio failures. This changes nothing about what
#: becomes a finding -- the bounds are unchanged and every ratio failure
#: is still reported -- it adds the second number the first one cannot
#: supply on its own.
VISIBLE_CHANGE_MM = 1.0
# A COUNT OF INTERSECTING TRIANGLE PAIRS IS NOT A DEPTH.
# Two surfaces meeting at a fold cross each other by a fraction of a
# millimetre and look like skin; a finger driven through a palm crosses by
# millimetres and looks broken. The clipping FINDING is scored on the
# length of the intersection segment, and the pair count is reported.
CLIP_DEPTH_MIN_M = 0.0010            # so is one squeezed under three fifths
SEAM_GIRTH_MIN_RATIO = 0.85  # the cuff ring is a silhouette; judged tighter
PROBE_DEG = 15.0


# --------------------------------------------------------------------------
# poses
#
# Angles are DEGREES about each digit's own derived curl axis, given per
# link because that is what the amendment asks to be exercised: a PIP/DIP
# curl with a straight MCP is a different load on the skin than a fist.
#
# `wrist` is (flex, twist) on the Hand bone -- flex about the axis
# perpendicular to that hand's own direction and its own palm normal,
# twist about the hand bone's own axis. `oppose` and `spread` are
# rotations about the palm normal.
# --------------------------------------------------------------------------
POSES = {
    "rest": {},
    "relaxed": {
        "why": "the hand at ease; the pose the avatar idles in",
        "fingers": (20.0, 35.0, 15.0),
        "thumb": (12.0, 18.0, 10.0),
        "oppose": 12.0,
    },
    "open": {
        "why": ("fully open. The sculpt carries ~10 mm of resting claw "
                "curl, so an open hand is an EXTENSION away from rest, "
                "not the rest pose renamed"),
        "fingers": (-15.0, -10.0, -8.0),
        "thumb": (-10.0, -8.0, -6.0),
        "oppose": -10.0,
        "spread": 8.0,
    },
    "fist": {
        "why": "the full closure, and the hardest case for clipping",
        "fingers": (80.0, 95.0, 70.0),
        "thumb": (30.0, 40.0, 35.0),
        "oppose": 35.0,
    },
    "curl_pip_dip": {
        "why": ("the hook: PIP and DIP only, MCP straight. This is the "
                "pose the amendment names, and it is the one that tests "
                "whether a template-fitted DIP is a real joint rather "
                "than a decoration -- a mis-sited DIP folds the skin in "
                "the wrong place here and nowhere else"),
        "fingers": (0.0, 90.0, 80.0),
        "thumb": (0.0, 55.0, 45.0),
    },
    "thumb_opposition": {
        "why": ("the specific test of placing the thumb's CMC at the "
                "tube base: if that base is not a CMC, opposition "
                "collapses the thenar web"),
        "thumb": (20.0, 25.0, 15.0),
        "oppose": 55.0,
    },
    "wrist_flex": {
        "why": "wrist flexion, palm toward forearm",
        "wrist": (50.0, 0.0),
    },
    "wrist_extend": {
        "why": "the other half of flexion; the seam loads the other way",
        "wrist": (-50.0, 0.0),
    },
    "wrist_rotate": {
        "why": ("wrist rotation. A twist about the hand's own axis is "
                "where linear blend skinning wrings a cuff, so this is "
                "the candy-wrapper case"),
        "wrist": (0.0, 80.0),
    },
    "wrist_rotate_back": {
        "why": "the opposite twist",
        "wrist": (0.0, -80.0),
    },
    "wrist_rotate_human": {
        "why": (
            "the same twist at the angle a radiocarpal joint actually has. "
            "The two poses above drive EIGHTY degrees through the Hand bone "
            "alone, and this stage already records that this is not how a "
            "wrist works: axial rotation of the hand on the forearm is "
            "about fifteen degrees, and the hundred and fifty of pronation "
            "and supination belong to the radioulnar joint, which Unity "
            "drives as the LowerArm's own twist and spreads along the "
            "forearm. IT IS HERE BECAUSE THE EIGHTY-DEGREE FRAME CANNOT BE "
            "READ WITHOUT IT. The seam girth under twist tracks "
            "cos(theta/2) to within 0.016 over the whole sweep on both "
            "hands -- that is the linear blend skinning identity for a "
            "vertex halfway between two frames theta apart, and it is why "
            "every weighting configuration tried moved it by nothing. So "
            "the eighty-degree pinch is arithmetic, not a defect, and the "
            "honest way to show that is to photograph the same seam at the "
            "angle the joint has. The stress test is NOT replaced: both "
            "poses are scored, and the candy-wrapper finding still reads "
            "the eighty-degree pair and only that pair. "),
        "wrist": (0.0, 15.0),
    },
}

POSE_ORDER = ("rest", "relaxed", "open", "fist", "curl_pip_dip",
              "thumb_opposition", "wrist_flex", "wrist_extend",
              "wrist_rotate", "wrist_rotate_back", "wrist_rotate_human")


def parse_args(argv):
    args, key = {}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
            args[key] = True
        elif key is not None:
            args[key] = token
            key = None
    return args


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bone_names(side):
    return ["%s%s%s" % (side, d, l) for d in DIGITS for l in LINKS]


def chain_names(side):
    return ["%sLowerArm" % side, "%sHand" % side] + bone_names(side)


def dominant_regions(body, names_by_side):
    """vertex index -> (side, bone name), for the vertices the chain owns.

    A vertex is claimed only if a CHAIN bone is its heaviest influence
    ACROSS THE WHOLE ARMATURE. A vertex the shoulder mostly owns is not a
    hand vertex merely because a finger touched it, and scoring it as one
    would move the girth and strain populations without moving any skin.
    """
    gidx = {g.index: g.name for g in body.vertex_groups}
    owner_side = {n: s for s, ns in names_by_side.items() for n in ns}
    out = {}
    for v in body.data.vertices:
        best_name, best_w = None, 0.0
        for g in v.groups:
            w = float(g.weight)
            if w > best_w:
                best_w, best_name = w, gidx.get(g.group)
        if best_name in owner_side and best_w > 0.0:
            out[v.index] = (owner_side[best_name], best_name)
    return out


def evaluated_points(body, expect):
    """The ACTUAL skinned mesh, after the armature modifier has run."""
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    me = ev.to_mesh()
    if len(me.vertices) != expect:
        ev.to_mesh_clear()
        raise SystemExit(
            "the evaluated mesh has %d vertices against the base mesh's %d; "
            "a modifier is changing topology and every index-paired "
            "measurement below would be comparing different vertices"
            % (len(me.vertices), expect))
    pts = np.empty((expect, 3), dtype=np.float64)
    me.vertices.foreach_get("co", pts.ravel())
    ev.to_mesh_clear()
    return pts


def clear_pose(arm):
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = Quaternion((1.0, 0.0, 0.0, 0.0))
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()


def local_axis(arm, name, axis_arm):
    """An axis given in ARMATURE space, expressed in the bone's own space.

    `pose_bone.rotation_quaternion` is a rotation relative to rest in the
    bone's local basis, and that basis is the orientation part of
    `bone.matrix_local`. Converting here rather than guessing which of a
    bone's local axes points where is the whole reason this campaign has
    a memory entry called "the declared and executed axes diverge".
    """
    m = arm.data.bones[name].matrix_local.to_3x3()
    v = m.inverted() @ Vector(axis_arm)
    if v.length < 1e-9:
        raise SystemExit("degenerate rotation axis on %s" % name)
    return v.normalized()


def set_rotation(arm, name, axis_arm, deg):
    if abs(deg) < 1e-12:
        return
    pb = arm.pose.bones[name]
    pb.rotation_mode = "QUATERNION"
    q = Quaternion(local_axis(arm, name, axis_arm), math.radians(deg))
    pb.rotation_quaternion = pb.rotation_quaternion @ q


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = parse_args(argv)
    for required in ("blend", "rig", "out"):
        if not isinstance(args.get(required), str):
            raise SystemExit("--%s is required" % required)
    # THE BLEND ARGUMENT IS CALLED --blend ON PURPOSE.
    # `tools/lb_qa.validate_source_binding` cross-checks an attested
    # `--source` against a probe's `--blend` and REFUSES when the two
    # differ. Named anything else, the launcher would still demand a
    # `--source` for a qa/ script and would then attest a file it could
    # not prove this probe opens -- an attestation with nothing behind
    # it, which is the shape of every false green in this repo.

    out_dir = pathlib.Path(args["out"])
    out_dir.mkdir(parents=True, exist_ok=True)

    rig_report = json.loads(
        pathlib.Path(args["rig"]).read_text(encoding="utf-8"))

    bpy.ops.wm.open_mainfile(filepath=args["blend"], load_ui=False)
    body = bpy.data.objects[args.get("mesh") or "Beeruz_Body"]
    arm = bpy.data.objects[args.get("armature") or "Beeruz_Armature"]
    if body.matrix_world != Matrix.Identity(4):
        raise SystemExit("the mesh carries a non-identity object matrix; "
                         "every measurement below is in mesh space")
    if arm.matrix_world != Matrix.Identity(4):
        raise SystemExit("the armature carries a non-identity object "
                         "matrix; bone head_local and the mesh coordinates "
                         "are then in different frames and every station, "
                         "slice and seam below would be measured in the "
                         "wrong one")

    report = {
        "schema": SCHEMA,
        "subject": args["blend"],
        "subject_sha256": sha256_of(args["blend"]),
        "rig_report": {"path": args["rig"],
                       "subject_sha256": rig_report.get("subject_sha256")},
        "authority": ("Gary's RIG-AUTHORITY AMENDMENT 2026-09-13 item 9. "
                      "READ ONLY: this stage never saves the blend and "
                      "never exports the posed shape."),
        "modifiers": [m.type for m in body.modifiers],
        "bones": len(arm.data.bones),
        "thresholds": {
            "girth_min_ratio": GIRTH_MIN_RATIO,
            "strain_max": STRAIN_MAX,
            "strain_min": STRAIN_MIN,
            "seam_girth_min_ratio": SEAM_GIRTH_MIN_RATIO,
        },
        "approves": ("NOTHING. Deformation is measured and reported; "
                     "whether the hands LOOK right is Gary's."),
    }

    keys = body.data.shape_keys
    if keys is not None:
        nonzero = {k.name: round(k.value, 6) for k in keys.key_blocks[1:]
                   if abs(k.value) > 1e-9}
        report["shape_keys"] = {"count": len(keys.key_blocks),
                                "nonzero_at_open": nonzero}
        if nonzero:
            raise SystemExit("shape keys are driving the subject: %s"
                             % sorted(nonzero))

    names_by_side = {s: chain_names(s) for s in SIDES}
    missing = [n for s in SIDES for n in names_by_side[s]
               if n not in arm.data.bones]
    if missing:
        raise SystemExit("armature is missing chain bones: %s" % missing)

    owners = dominant_regions(body, names_by_side)
    by_bone = defaultdict(list)
    for vi, (side, name) in owners.items():
        by_bone[(side, name)].append(vi)
    empty = [(s, n) for s in SIDES for n in names_by_side[s]
             if not by_bone[(s, n)]]
    if empty:
        raise SystemExit("chain bones own no vertices at all: %s" % empty)
    report["regions_before_reach"] = {
        s: {n: len(by_bone[(s, n)]) for n in names_by_side[s]} for s in SIDES}
    report["regions_are"] = (
        "dominant-influence labels taken over the whole armature: a "
        "vertex is claimed only if a chain bone is its heaviest "
        "influence, so a vertex the arm mostly owns stays the arm's")

    nverts = len(body.data.vertices)
    arm_inv = arm.matrix_world.to_3x3().inverted()

    # ---- per-side derived axes -------------------------------------------
    axes = {}
    for side in SIDES:
        n_world = Vector(rig_report["palm_normal"][side]["direction_world"])
        n = (arm_inv @ n_world).normalized()
        hand = arm.data.bones["%sHand" % side]
        hdir = (hand.tail_local - hand.head_local).normalized()
        flex = n.cross(hdir)
        if flex.length < 1e-6:
            raise SystemExit("%s hand is parallel to its own palm normal"
                             % side)
        side_axes = {"palm_normal_armature": list(n),
                     "hand_direction_armature": list(hdir),
                     "wrist_flex_axis": list(flex.normalized()),
                     "wrist_twist_axis": list(hdir),
                     "digits": {}}
        for d in DIGITS:
            prox = arm.data.bones["%s%sProximal" % (side, d)]
            bdir = (prox.tail_local - prox.head_local).normalized()
            ax = n.cross(bdir)
            if ax.length < 1e-6:
                raise SystemExit("%s %s proximal is parallel to the palm "
                                 "normal; no curl axis is derivable"
                                 % (side, d))
            side_axes["digits"][d] = {"curl_axis": list(ax.normalized()),
                                      "abduct_axis": list(n)}
        axes[side] = side_axes

    # ---- rest baseline ----------------------------------------------------
    clear_pose(arm)
    rest = evaluated_points(body, nverts)

    # THE PALM REFERENCE IS RIG GEOMETRY, NOT A VERTEX GROUP.
    #
    # The first version of this probe took the centroid of the
    # `{side}Hand` dominant region and got a point 656 mm from the
    # fingertips on a hand 278 mm long. `{side}Hand` still carries the
    # 0.4.x rig's weights everywhere the digit rig did not rewrite --
    # it wrote 8,701 vertices over both sides, and this group alone
    # claims 4,590 on the Left -- so its centroid is a statement about
    # the legacy weighting of the arm, not about where the palm is.
    #
    # The five Proximal bone HEADS are the MCP arc plus the thumb CMC.
    # They are measured joints, they are this hand's own, and no weight
    # touches them.
    # head_local is ARMATURE space; the mesh was proved identity above, so
    # arm.matrix_world is exactly the map into the space `rest` is in.
    a2m = arm.matrix_world
    palm_ref = {}
    for side in SIDES:
        heads = [np.asarray(a2m @ arm.data.bones["%s%sProximal" % (side, d)]
                            .head_local, dtype=np.float64) for d in DIGITS]
        palm_ref[side] = np.mean(heads, axis=0)

    # THE HAND SET, calibrated by the hand's own reach. Every digit
    # vertex is kept. A Hand- or LowerArm-dominant vertex is kept only
    # if it lies within 1.5 of the farthest digit vertex's distance from
    # the palm reference -- the cuff is inside that and the shoulder is
    # not. The EXCLUDED count is reported rather than discarded, because
    # it is the measure of how far the legacy groups reach.
    hand_reach, excluded = {}, {}
    for side in SIDES:
        digit_idx = np.asarray(
            [i for n in bone_names(side) for i in by_bone[(side, n)]],
            dtype=np.int64)
        R = float(np.linalg.norm(rest[digit_idx] - palm_ref[side],
                                 axis=1).max())
        hand_reach[side] = R
        drop = []
        for n in ("%sHand" % side, "%sLowerArm" % side):
            keep_v, lost = [], 0
            for vi in by_bone[(side, n)]:
                if float(np.linalg.norm(rest[vi] - palm_ref[side])) <= 1.5 * R:
                    keep_v.append(vi)
                else:
                    lost += 1
            by_bone[(side, n)] = keep_v
            drop.append((n, lost, len(keep_v)))
            if not keep_v:
                raise SystemExit("%s kept no vertices within reach" % n)
        excluded[side] = {n: {"dropped": lost, "kept": kept}
                          for n, lost, kept in drop}
        kept = {n: set(by_bone[(side, n)])
                for n in ("%sHand" % side, "%sLowerArm" % side)}
        for vi, (s2, n2) in list(owners.items()):
            if s2 == side and n2 in kept and vi not in kept[n2]:
                del owners[vi]
    report["hand_set"] = {
        "reach_mm": {s: round(hand_reach[s] * 1000.0, 4) for s in SIDES},
        "palm_reference_mm": {s: [round(float(x) * 1000.0, 4)
                                  for x in palm_ref[s]] for s in SIDES},
        "palm_reference_is": ("the centroid of this hand's own five "
                              "Proximal bone heads -- the MCP arc and the "
                              "thumb CMC, which are measured joints"),
        "excluded_beyond_reach": excluded,
        "why_excluded": ("these are vertices the 0.4.x rig left dominated "
                         "by {side}Hand or {side}LowerArm that lie further "
                         "from the palm than 1.5x the hand's own reach. "
                         "They are arm, not hand, and scoring them would "
                         "move every population in this report without "
                         "moving any skin"),
    }
    report["regions"] = {
        s: {n: len(by_bone[(s, n)]) for n in names_by_side[s]} for s in SIDES}

    def distal_centroid(pts, side, digit):
        return pts[by_bone[(side, "%s%sDistal" % (side, digit))]].mean(axis=0)

    # THE CURL REFERENCE MUST NOT LIE ON THE AXIS IT IS JUDGING.
    #
    # The MCP arc point above is the right anchor for reach, and the WRONG
    # one for the curl probe: every digit's curl axis passes through that
    # digit's own proximal HEAD, so a reference sitting on the arc is
    # almost on the axis, the tip rides a sphere around it, and 15 degrees
    # of real flexion changed the measured distance by ~3 mm out of 81.
    # A sign read off that is a sign read off rounding.
    #
    # The palm is the reference, and the palm is the {side}Hand region --
    # now that it is confined to this hand. The lever arm is MEASURED and
    # the probe REFUSES a digit whose reference is too near its own axis,
    # because that is the failure the first version could not see.
    palm_centroid = {s2: rest[by_bone[(s2, "%sHand" % s2)]].mean(axis=0)
                     for s2 in SIDES}
    LEVER_MIN_MM = 15.0
    lever = {}
    for side in SIDES:
        lever[side] = {}
        for d in DIGITS:
            head = np.asarray(a2m @ arm.data.bones["%s%sProximal"
                                                   % (side, d)].head_local,
                              dtype=np.float64)
            ax = np.asarray(a2m.to_3x3()
                            @ Vector(axes[side]["digits"][d]["curl_axis"]),
                            dtype=np.float64)
            ax = ax / np.linalg.norm(ax)
            r = palm_centroid[side] - head
            perp = float(np.linalg.norm(r - np.dot(r, ax) * ax)) * 1000.0
            lever[side][d] = round(perp, 4)
            if perp < LEVER_MIN_MM:
                raise SystemExit(
                    "%s %s: the palm reference is %.4f mm from its own curl "
                    "axis, under the %.1f mm floor -- a sign probed from "
                    "that is noise" % (side, d, perp, LEVER_MIN_MM))
    report["curl_reference"] = {
        "point_is": ("the centroid of this hand's own {side}Hand region, "
                     "after the reach prune -- the palm"),
        "palm_centroid_mm": {s2: [round(float(x) * 1000.0, 4)
                                  for x in palm_centroid[s2]] for s2 in SIDES},
        "mcp_arc_to_palm_mm": {
            s2: round(float(np.linalg.norm(palm_centroid[s2] - palm_ref[s2]))
                      * 1000.0, 4) for s2 in SIDES},
        "lever_arm_mm": lever,
        "lever_arm_floor_mm": LEVER_MIN_MM,
        "why": ("a reference on the rotation axis cannot distinguish the "
                "two senses of that rotation at all"),
    }

    # ---- derive the curl SIGN by probing, per digit, per side -------------
    probes = {}
    for sign in (+1.0, -1.0):
        clear_pose(arm)
        for side in SIDES:
            for d in DIGITS:
                set_rotation(arm, "%s%sProximal" % (side, d),
                             axes[side]["digits"][d]["curl_axis"],
                             sign * PROBE_DEG)
        bpy.context.view_layer.update()
        pts = evaluated_points(body, nverts)
        for side in SIDES:
            for d in DIGITS:
                c = distal_centroid(pts, side, d)
                disp = c - distal_centroid(rest, side, d)
                nrm = np.asarray(a2m.to_3x3()
                                 @ Vector(axes[side]["palm_normal_armature"]),
                                 dtype=np.float64)
                nrm = nrm / np.linalg.norm(nrm)
                probes.setdefault((side, d), {})[sign] = (
                    float(np.linalg.norm(c - palm_centroid[side])),
                    float(np.linalg.norm(disp)),
                    float(np.dot(disp, nrm)))
    curl_sign, probe_record = {}, {}
    for (side, d), got in probes.items():
        rest_d = float(np.linalg.norm(
            distal_centroid(rest, side, d) - palm_centroid[side]))
        # THE SIGN IS READ ALONG THE PALM NORMAL, not along a distance.
        #
        # The rig's `palm_normal.direction_world` is SIGNED, and its own
        # record says how: "palmar = the side of the knuckle row that the
        # finger-lobe TIPS lie on: claws curl toward the palm", with the
        # curl positive by construction along the elected normal. So +n is
        # palmar, measured on this hand, from the same source, and flexion
        # is whichever sense carries this digit's own distal centroid
        # along +n.
        #
        # The distance-to-palm-centroid test is kept and REPORTED and is
        # no longer the decider: every curl axis passes through its own
        # proximal head and the tip swings along n, nearly perpendicular
        # to the palm centroid's direction, so 15 degrees of real flexion
        # separated the two senses by 0.4-3.4 mm out of 10-17 mm of
        # travel. That is a coin toss wearing a measurement's clothes.
        sign = +1.0 if got[+1.0][2] > got[-1.0][2] else -1.0
        curl_sign[(side, d)] = sign
        sep = abs(got[+1.0][2] - got[-1.0][2]) * 1000.0
        probe_record.setdefault(side, {})[d] = {
            "rest_distal_to_palm_centroid_mm": round(rest_d * 1000.0, 4),
            "plus15_mm": round(got[+1.0][0] * 1000.0, 4),
            "minus15_mm": round(got[-1.0][0] * 1000.0, 4),
            "tip_travel_plus15_mm": round(got[+1.0][1] * 1000.0, 4),
            "tip_travel_minus15_mm": round(got[-1.0][1] * 1000.0, 4),
            "palmar_travel_plus15_mm": round(got[+1.0][2] * 1000.0, 4),
            "palmar_travel_minus15_mm": round(got[-1.0][2] * 1000.0, 4),
            "separation_mm": round(sep, 4),
            "separation_is": ("how far apart the two senses put the tip "
                              "ALONG THE PALM NORMAL; this is the quantity "
                              "the sign is read from, so a small number "
                              "here would mean the sign is not resolved"),
            "distance_test_separation_mm": round(
                abs(got[+1.0][0] - got[-1.0][0]) * 1000.0, 4),
            "distance_test_is": ("the superseded instrument, reported so "
                                 "its inadequacy stays visible: the tip "
                                 "rides a sphere about its own proximal "
                                 "head, so distance barely moves"),
            "curl_sign": sign,
            "rule": ("the sign kept is the one that carries this digit's "
                     "own distal region along +palm_normal, which the rig "
                     "signed by its own measured claw curl"),
        }
    # AN INDEPENDENT CHECK ON THE SAME SIGN, IN MILLIMETRES.
    #
    # The sculpt rests with a claw curl the rig measured at ~9.96 mm, so
    # each chain is already bowed the flexion way at rest. The bow is the
    # offset of the chain's middle joint from the straight line between
    # its own base and its own tip, and the part of that offset lying
    # along the palm normal is a flexion bow: positive means this digit
    # already leans palmar.
    #
    # A FIRST VERSION OF THIS CHECK USED cross(proximal, distal) AND ITS
    # COMPONENTS WERE 0.0129 TO 0.1066 -- a near-degenerate cross product
    # on chains that are nearly straight, whose SIGN is noise. It read as
    # a 3-of-5 disagreement with the probe and it was measuring rounding.
    # The bow in mm says how much evidence there is, not merely which way
    # it points, so a bow below the floor is reported UNRESOLVED instead
    # of voting.
    BOW_FLOOR_MM = 1.0
    for side in SIDES:
        nrm = np.asarray(a2m.to_3x3()
                         @ Vector(axes[side]["palm_normal_armature"]),
                         dtype=np.float64)
        nrm = nrm / np.linalg.norm(nrm)
        for d in DIGITS:
            base = np.asarray(a2m @ arm.data.bones["%s%sProximal"
                                                   % (side, d)].head_local,
                              dtype=np.float64)
            mid = np.asarray(a2m @ arm.data.bones["%s%sIntermediate"
                                                  % (side, d)].head_local,
                             dtype=np.float64)
            tip = np.asarray(a2m @ arm.data.bones["%s%sDistal"
                                                  % (side, d)].tail_local,
                             dtype=np.float64)
            span = tip - base
            L = float(np.linalg.norm(span))
            if L < 1e-9:
                raise SystemExit("%s %s has zero length" % (side, d))
            u = span / L
            r = mid - base
            off = r - np.dot(r, u) * u
            bow = float(np.dot(off, nrm)) * 1000.0
            row = probe_record[side][d]
            row["resting_bow_palmar_mm"] = round(bow, 4)
            row["resting_bow_total_mm"] = round(
                float(np.linalg.norm(off)) * 1000.0, 4)
            if abs(bow) < BOW_FLOOR_MM:
                row["resting_bow_predicts"] = "UNRESOLVED"
                row["prediction_agrees"] = "UNRESOLVED"
            else:
                pred = 1.0 if bow > 0 else -1.0
                row["resting_bow_predicts"] = pred
                row["prediction_agrees"] = bool(pred == row["curl_sign"])
            row["prediction_is"] = (
                "an independent check from this digit's own rest bow, in "
                "mm along the palm normal; reported beside the probe and "
                "never substituted for it. A bow under %.1f mm is "
                "UNRESOLVED, not a vote." % BOW_FLOOR_MM)
            row["bow_floor_mm"] = BOW_FLOOR_MM

    report["derivation"] = {"axes": axes, "probe_degrees": PROBE_DEG,
                            "curl_probe": probe_record}

    # ---- opposition sign: this thumb toward this hand's little finger ----
    opp_sign, opp_record, got = {}, {}, {}
    for sign in (+1.0, -1.0):
        clear_pose(arm)
        for side in SIDES:
            set_rotation(arm, "%sThumbProximal" % side,
                         axes[side]["digits"]["Thumb"]["abduct_axis"],
                         sign * PROBE_DEG)
        bpy.context.view_layer.update()
        pts = evaluated_points(body, nverts)
        for side in SIDES:
            got.setdefault(side, {})[sign] = float(np.linalg.norm(
                distal_centroid(pts, side, "Thumb")
                - distal_centroid(pts, side, "Little")))
    for side in SIDES:
        rest_d = float(np.linalg.norm(
            distal_centroid(rest, side, "Thumb")
            - distal_centroid(rest, side, "Little")))
        sign = +1.0 if got[side][+1.0] < got[side][-1.0] else -1.0
        opp_sign[side] = sign
        opp_record[side] = {
            "rest_thumb_to_little_mm": round(rest_d * 1000.0, 4),
            "plus15_mm": round(got[side][+1.0] * 1000.0, 4),
            "minus15_mm": round(got[side][-1.0] * 1000.0, 4),
            "oppose_sign": sign,
            "rule": ("the sign kept is the one that carries this hand's "
                     "own thumb toward its own little finger"),
        }
    report["derivation"]["opposition_probe"] = opp_record

    # ---- abduction sign: away from Middle --------------------------------
    abd_sign, abd_record, got = {}, {}, {}
    for sign in (+1.0, -1.0):
        clear_pose(arm)
        for side in SIDES:
            for d in ("Index", "Ring", "Little"):
                set_rotation(arm, "%s%sProximal" % (side, d),
                             axes[side]["digits"][d]["abduct_axis"],
                             sign * PROBE_DEG)
        bpy.context.view_layer.update()
        pts = evaluated_points(body, nverts)
        for side in SIDES:
            for d in ("Index", "Ring", "Little"):
                got.setdefault((side, d), {})[sign] = float(np.linalg.norm(
                    distal_centroid(pts, side, d)
                    - distal_centroid(pts, side, "Middle")))
    for (side, d), g in got.items():
        sign = +1.0 if g[+1.0] > g[-1.0] else -1.0
        abd_sign[(side, d)] = sign
        abd_record.setdefault(side, {})[d] = {
            "plus15_mm": round(g[+1.0] * 1000.0, 4),
            "minus15_mm": round(g[-1.0] * 1000.0, 4),
            "abduct_sign": sign,
            "rule": "the sign kept spreads this digit AWAY from Middle",
        }
    report["derivation"]["abduction_probe"] = abd_record

    clear_pose(arm)

    # ---- rest structures --------------------------------------------------
    mesh = body.data
    if hasattr(mesh, "calc_loop_triangles"):
        mesh.calc_loop_triangles()
    tris = np.empty((len(mesh.loop_triangles), 3), dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris.ravel())

    edges = np.empty((len(mesh.edges), 2), dtype=np.int64)
    mesh.edges.foreach_get("vertices", edges.ravel())

    claimed = set(owners)
    keep = np.array([(int(a) in claimed and int(b) in claimed)
                     for a, b in edges], dtype=bool)
    sel_edges = edges[keep]
    edge_side = np.array([owners[int(a)][0] for a, _ in sel_edges])
    rest_len = np.linalg.norm(rest[sel_edges[:, 0]] - rest[sel_edges[:, 1]],
                              axis=1)
    live = rest_len > 1e-9
    sel_edges, edge_side, rest_len = (sel_edges[live], edge_side[live],
                                      rest_len[live])

    # A RATIO NEEDS A DENOMINATOR WORTH DIVIDING BY.
    #
    # The first reading of this stage reported max_ratio 33.92 at
    # wrist_rotate and I was one step from calling it stretching. A ratio
    # of 34 on a 0.02 mm rest edge is 0.7 mm of movement and nobody can
    # see it; the same ratio on a 3 mm edge is a tear. So the strain
    # FINDING is scored on edges whose rest length clears a declared
    # floor, and the raw population is reported beside it, unfiltered,
    # with the worst edge's ACTUAL LENGTHS IN MM -- because the answer to
    # whether a ratio is real is a length, not another ratio.
    long_edge = rest_len >= STRAIN_MIN_EDGE_M
    # WHERE an edge fails is the actionable half of the finding. An edge
    # is named for the bone that owns its two ends -- one name when both
    # ends agree, "A|B" when it spans a boundary, which is where linear
    # blend skinning does its worst work and so where the answer usually
    # is.
    edge_where = []
    for a, b in sel_edges:
        na, nb = owners[int(a)][1], owners[int(b)][1]
        edge_where.append(na if na == nb else "|".join(sorted((na, nb))))
    edge_where = np.array(edge_where)

    # A COUNT LOCALISED TO A REGION STILL DOES NOT NAME AN EDGE.
    # `over_max_by_region` says 189 of the fist's failing edges have both
    # ends inside `LeftHand`, which is the palm -- and a palm edge cannot
    # stretch unless one of its two vertices is being carried by a digit
    # bone that the other is not. That is a WEIGHT fact and no ratio can
    # state it, so the worst failing edges are optionally listed with
    # both endpoints' full weight rows. It is off by default: it changes
    # no finding, no bound and no verdict, and every earlier run of this
    # stage reports exactly what it reported before.
    # `parse_args` keeps the flag spelling verbatim, hyphen and all.
    strain_examples = int(args.get("strain-examples")
                          or args.get("strain_examples") or 0)
    group_name = {g.index: g.name for g in body.vertex_groups}

    def weight_row(idx):
        return {group_name[el.group]: round(float(el.weight), 6)
                for el in mesh.vertices[int(idx)].groups
                if el.weight > 1.0e-4}
    report["strain_population"] = {
        "edges_total": int(rest_len.size),
        "edges_over_floor": int(long_edge.sum()),
        "floor_mm": round(STRAIN_MIN_EDGE_M * 1000.0, 4),
        "rest_length_mm": {
            "min": round(float(rest_len.min()) * 1000.0, 6),
            "p01": round(float(np.quantile(rest_len, 0.01)) * 1000.0, 4),
            "median": round(float(np.median(rest_len)) * 1000.0, 4),
            "max": round(float(rest_len.max()) * 1000.0, 4)},
        "why": ("edges under the floor stay in the reported statistics and "
                "are excluded from the finding, so a ratio standing on a "
                "sub-millimetre rest length can never become a defect on "
                "its own"),
    }

    slices = []
    for side in SIDES:
        for n in bone_names(side) + ["%sHand" % side]:
            idx = np.asarray(by_bone[(side, n)], dtype=np.int64)
            if idx.size < MIN_SLICE_VERTS * 2:
                continue
            b = arm.data.bones[n]
            head = np.asarray(b.head_local, dtype=np.float64)
            d = np.asarray(b.tail_local, dtype=np.float64) - head
            nd = float(np.linalg.norm(d))
            if nd < 1e-9:
                continue
            d = d / nd
            t = (rest[idx] - head) @ d
            lo, hi = float(t.min()), float(t.max())
            if hi - lo < 1e-9:
                continue
            bins = np.clip(((t - lo) / (hi - lo) * SLICES_PER_BONE
                            ).astype(int), 0, SLICES_PER_BONE - 1)
            for k in range(SLICES_PER_BONE):
                m = idx[bins == k]
                if m.size < MIN_SLICE_VERTS:
                    continue
                g0 = float(np.linalg.norm(
                    rest[m] - rest[m].mean(axis=0), axis=1).mean())
                if g0 < 1e-9:
                    continue
                slices.append({"side": side, "bone": n, "slice": k,
                               "verts": m, "rest_girth_mm": g0 * 1000.0})
    report["slices"] = {s: sum(1 for x in slices if x["side"] == s)
                        for s in SIDES}
    report["region_geometry_mm"] = {
        s: {n: {"count": len(by_bone[(s, n)]),
                "centroid_to_bone_head":
                    round(float(np.linalg.norm(
                        rest[by_bone[(s, n)]].mean(axis=0)
                        - np.asarray(a2m @ arm.data.bones[n].head_local,
                                     dtype=np.float64))) * 1000.0, 4),
                "bbox_diagonal":
                    round(float(np.linalg.norm(
                        rest[by_bone[(s, n)]].max(axis=0)
                        - rest[by_bone[(s, n)]].min(axis=0))) * 1000.0, 4)}
            for n in names_by_side[s]} for s in SIDES}
    report["region_geometry_is"] = (
        "a region whose vertices sit far from their own bone is a "
        "weighting statement, not a shape one, and it would move every "
        "girth and strain number below without moving any skin")

    nbr = defaultdict(set)
    for a, b in edges:
        nbr[int(a)].add(int(b))
        nbr[int(b)].add(int(a))
    seam, seam_edges = {}, {}
    for side in SIDES:
        hand_n, arm_n = "%sHand" % side, "%sLowerArm" % side
        ring = [vi for vi in by_bone[(side, hand_n)]
                if any(owners.get(j, (None, None))[1] == arm_n
                       for j in nbr[vi])]
        ring += [vi for vi in by_bone[(side, arm_n)]
                 if any(owners.get(j, (None, None))[1] == hand_n
                        for j in nbr[vi])]
        seam[side] = np.asarray(sorted(set(ring)), dtype=np.int64)
        cross = [(int(a), int(b)) for a, b in edges
                 if {owners.get(int(a), (None, None))[1],
                     owners.get(int(b), (None, None))[1]} == {hand_n, arm_n}]
        seam_edges[side] = np.asarray(cross, dtype=np.int64).reshape(-1, 2)
        if seam[side].size < 3 or seam_edges[side].shape[0] < 3:
            raise SystemExit(
                "%s has no wrist seam between %s and %s; there is nothing "
                "to measure and a silent zero would read as a pass"
                % (side, hand_n, arm_n))
    report["seam"] = {
        s: {"ring_vertices": int(seam[s].size),
            "crossing_edges": int(seam_edges[s].shape[0])} for s in SIDES}

    seam_rest = {}
    for side in SIDES:
        m = seam[side]
        seam_rest[side] = {
            "girth_mm": float(np.linalg.norm(
                rest[m] - rest[m].mean(axis=0), axis=1).mean()) * 1000.0,
            "edge_len": np.linalg.norm(
                rest[seam_edges[side][:, 0]] - rest[seam_edges[side][:, 1]],
                axis=1)}

    def coarse(name, side):
        if name == "%sHand" % side:
            return "palm"
        if name == "%sLowerArm" % side:
            return "cuff"
        for d in DIGITS:
            if name.startswith("%s%s" % (side, d)):
                return d
        return None

    face_region = {}
    for ti, tri in enumerate(tris):
        labs = [owners.get(int(v)) for v in tri]
        if any(l is None for l in labs):
            continue
        here = {l[0] for l in labs}
        if len(here) != 1:
            continue
        side = here.pop()
        counts = defaultdict(int)
        for l in labs:
            counts[coarse(l[1], side)] += 1
        best = max(counts.items(), key=lambda kv: kv[1])
        if best[1] < 2:
            continue
        face_region.setdefault((side, best[0]), []).append(ti)
    region_keys = sorted(face_region)
    report["clipping_regions"] = {"%s/%s" % k: len(v)
                                  for k, v in sorted(face_region.items())}

    def tri_tri_segment(A, B):
        """Length of the segment where two triangles cross, or 0.0.

        Moller's separating-plane test, kept because the quantity it
        yields is a LENGTH. Each triangle is cut by the other's plane
        into an interval along the line where the two planes meet; the
        triangles cross exactly where those intervals overlap, and the
        overlap's length is how deep the crossing is.
        """
        nA = np.cross(A[1] - A[0], A[2] - A[0])
        nB = np.cross(B[1] - B[0], B[2] - B[0])
        la, lb = np.linalg.norm(nA), np.linalg.norm(nB)
        if la < 1e-18 or lb < 1e-18:
            return 0.0                      # a degenerate triangle crosses
        nA, nB = nA / la, nB / lb           # nothing; it has no side
        dB = (B - A[0]) @ nA
        dA = (A - B[0]) @ nB
        if (dB > 0).all() or (dB < 0).all():
            return 0.0
        if (dA > 0).all() or (dA < 0).all():
            return 0.0
        D = np.cross(nA, nB)
        ld = np.linalg.norm(D)
        if ld < 1e-12:
            return 0.0                      # coplanar: no segment to give
        D = D / ld

        def interval(T, d):
            t = T @ D
            pos = [i for i in range(3) if d[i] > 0]
            neg = [i for i in range(3) if d[i] < 0]
            zer = [i for i in range(3) if d[i] == 0]
            if not pos or not neg:
                return None
            lone, other = (pos, neg) if len(pos) == 1 else (neg, pos)
            k = lone[0]
            out = [t[i] for i in zer]
            for j in other:
                out.append(t[k] + (t[j] - t[k]) * (d[k] / (d[k] - d[j])))
            return (min(out), max(out)) if len(out) >= 2 else None

        ia, ib = interval(A, dA), interval(B, dB)
        if ia is None or ib is None:
            return 0.0
        return max(0.0, min(ia[1], ib[1]) - max(ia[0], ib[0]))

    def overlaps(pts):
        vlist = [tuple(p) for p in pts]
        trees = {}
        for key, faces in face_region.items():
            polys = [[int(x) for x in tris[f]] for f in faces]
            trees[key] = (BVHTree.FromPolygons(vlist, polys,
                                               all_triangles=True), faces)
        found = set()
        for i, ka in enumerate(region_keys):
            for kb in region_keys[i + 1:]:
                if ka[0] != kb[0]:
                    continue
                ta, fa = trees[ka]
                tb, fb = trees[kb]
                for pa, pb in ta.overlap(tb):
                    found.add((ka[0], ka[1], kb[1], fa[pa], fb[pb]))
        return found

    rest_overlaps = overlaps(rest)
    report["clipping_baseline"] = {
        "rest_pairs": len(rest_overlaps),
        "why_subtracted": ("neighbouring regions share a border and their "
                           "triangles touch at rest, so a raw count would "
                           "report that shared border as a defect in "
                           "every pose"),
    }

    def _tally(names):
        t = {}
        for n in names:
            t[str(n)] = t.get(str(n), 0) + 1
        return dict(sorted(t.items(), key=lambda kv: -kv[1])[:10])

    def _clip_block(introduced, deep, side):
        mine = [r for r in introduced if r[0] == side]
        adj = [r for r in mine if deep[r][0] == "adjacent"]
        cross = [(r, deep[r][1]) for r in mine if deep[r][0] == "crossing"]
        over = [(r, L) for r, L in cross if L >= CLIP_DEPTH_MIN_M]
        over.sort(key=lambda x: -x[1])
        return {
            "introduced_triangle_pairs": len(mine),
            "share_a_vertex": len(adj),
            "crossing_pairs": len(cross),
            "over_depth_floor": len(over),
            "depth_floor_mm": round(CLIP_DEPTH_MIN_M * 1000.0, 4),
            "max_depth_mm": round(
                max([L for _, L in cross], default=0.0) * 1000.0, 4),
            "deepest": [{"regions": "%s/%s" % (r[1], r[2]),
                         "faces": [int(r[3]), int(r[4])],
                         "depth_mm": round(L * 1000.0, 4)}
                        for r, L in over[:8]],
            "region_pairs": sorted({"%s/%s" % (r[1], r[2]) for r, _ in over}),
            "region_pairs_all": sorted({"%s/%s" % (r[1], r[2])
                                        for r in mine}),
            "is": ("the finding is scored on crossings at or over the "
                   "depth floor; pairs that share a vertex are region "
                   "borders and pairs under the floor are surfaces "
                   "touching at a fold"),
        }

    # ---- poses ------------------------------------------------------------
    results = {}
    for pose_name in POSE_ORDER:
        spec = POSES[pose_name]
        clear_pose(arm)
        applied = {}
        for side in SIDES:
            sa = axes[side]
            if "wrist" in spec:
                flex, twist = spec["wrist"]
                set_rotation(arm, "%sHand" % side, sa["wrist_flex_axis"], flex)
                set_rotation(arm, "%sHand" % side, sa["wrist_twist_axis"],
                             twist)
                applied["%sHand" % side] = {"flex_deg": flex,
                                            "twist_deg": twist}
            for d in DIGITS:
                ang = spec.get("thumb" if d == "Thumb" else "fingers")
                if ang:
                    for link, a in zip(LINKS, ang):
                        name = "%s%s%s" % (side, d, link)
                        set_rotation(arm, name, sa["digits"][d]["curl_axis"],
                                     curl_sign[(side, d)] * a)
                        applied.setdefault(name, {})["curl_deg"] = \
                            curl_sign[(side, d)] * a
                if d == "Thumb" and spec.get("oppose"):
                    name = "%sThumbProximal" % side
                    set_rotation(arm, name, sa["digits"][d]["abduct_axis"],
                                 opp_sign[side] * spec["oppose"])
                    applied.setdefault(name, {})["oppose_deg"] = \
                        opp_sign[side] * spec["oppose"]
                if d in ("Index", "Ring", "Little") and spec.get("spread"):
                    name = "%s%sProximal" % (side, d)
                    set_rotation(arm, name, sa["digits"][d]["abduct_axis"],
                                 abd_sign[(side, d)] * spec["spread"])
                    applied.setdefault(name, {})["abduct_deg"] = \
                        abd_sign[(side, d)] * spec["spread"]
        bpy.context.view_layer.update()
        pts = evaluated_points(body, nverts)

        block = {"why": spec.get("why", "the unposed baseline"),
                 "applied_degrees": applied, "sides": {}}

        ratio = np.linalg.norm(pts[sel_edges[:, 0]] - pts[sel_edges[:, 1]],
                               axis=1) / rest_len
        girth_rows = []
        for sl in slices:
            m = sl["verts"]
            g = float(np.linalg.norm(
                pts[m] - pts[m].mean(axis=0), axis=1).mean()) * 1000.0
            girth_rows.append((sl["side"], sl["bone"], sl["slice"],
                               g / sl["rest_girth_mm"], sl["rest_girth_mm"],
                               g))
        introduced = overlaps(pts) - rest_overlaps

        # A PAIR THAT SHARES A VERTEX IS NOT A CROSSING.
        # Triangles either side of a region border meet along that border
        # by construction, and a bend slides that meeting from one
        # neighbour to the next, so the rest subtraction above does not
        # remove it. Adjacency is topology; clipping is depth. Both are
        # measured and only depth becomes a finding.
        deep = {}
        for rec in introduced:
            sd, ka, kb, fa, fb = rec
            ta, tb = tris[fa], tris[fb]
            if set(int(x) for x in ta) & set(int(x) for x in tb):
                deep[rec] = ("adjacent", 0.0)
                continue
            L = tri_tri_segment(pts[np.asarray(ta, dtype=np.int64)],
                                pts[np.asarray(tb, dtype=np.int64)])
            deep[rec] = ("crossing", L)

        for side in SIDES:
            sel = edge_side == side
            r, e = ratio[sel], sel_edges[sel]
            rl = rest_len[sel]
            long_sel = long_edge[sel]
            rL, eL, rlL = r[long_sel], e[long_sel], rl[long_sel]
            wL = edge_where[sel][long_sel]
            hi, lo = int(np.argmax(r)), int(np.argmin(r))
            hiL, loL = int(np.argmax(rL)), int(np.argmin(rL))
            grows = [g for g in girth_rows if g[0] == side]
            gmin = min(grows, key=lambda g: g[3])
            m = seam[side]
            sg = float(np.linalg.norm(
                pts[m] - pts[m].mean(axis=0), axis=1).mean()) * 1000.0
            se = seam_edges[side]
            sr = (np.linalg.norm(pts[se[:, 0]] - pts[se[:, 1]], axis=1)
                  / seam_rest[side]["edge_len"])
            tip = {d: round(float(np.linalg.norm(
                distal_centroid(pts, side, d) - palm_centroid[side]))
                * 1000.0, 4) for d in DIGITS}
            block["sides"][side] = {
                "strain": {
                    "edges": int(r.size),
                    "max_ratio": round(float(r.max()), 4),
                    "min_ratio": round(float(r.min()), 4),
                    "p999_ratio": round(float(np.quantile(r, 0.999)), 4),
                    "p001_ratio": round(float(np.quantile(r, 0.001)), 4),
                    "over_max": int((r > STRAIN_MAX).sum()),
                    "under_min": int((r < STRAIN_MIN).sum()),
                    "worst_stretch_edge": [int(e[hi][0]), int(e[hi][1])],
                    "worst_squeeze_edge": [int(e[lo][0]), int(e[lo][1])],
                    "worst_stretch_rest_mm": round(float(rl[hi]) * 1000.0, 4),
                    "worst_stretch_posed_mm": round(
                        float(rl[hi] * r[hi]) * 1000.0, 4),
                    "worst_squeeze_rest_mm": round(float(rl[lo]) * 1000.0, 4),
                    "worst_squeeze_posed_mm": round(
                        float(rl[lo] * r[lo]) * 1000.0, 4),
                    "over_floor": {
                        "edges": int(rL.size),
                        "max_ratio": round(float(rL.max()), 4),
                        "min_ratio": round(float(rL.min()), 4),
                        "over_max": int((rL > STRAIN_MAX).sum()),
                        "under_min": int((rL < STRAIN_MIN).sum()),
                        "worst_stretch_edge": [int(eL[hiL][0]),
                                               int(eL[hiL][1])],
                        "worst_stretch_rest_mm": round(
                            float(rlL[hiL]) * 1000.0, 4),
                        "worst_stretch_posed_mm": round(
                            float(rlL[hiL] * rL[hiL]) * 1000.0, 4),
                        "worst_squeeze_edge": [int(eL[loL][0]),
                                               int(eL[loL][1])],
                        "worst_squeeze_rest_mm": round(
                            float(rlL[loL]) * 1000.0, 4),
                        "worst_squeeze_posed_mm": round(
                            float(rlL[loL] * rL[loL]) * 1000.0, 4),
                        "change_mm": {
                            "over_max_visible": int(
                                ((rL > STRAIN_MAX) &
                                 (np.abs(rlL * rL - rlL) * 1000.0
                                  >= VISIBLE_CHANGE_MM)).sum()),
                            "under_min_visible": int(
                                ((rL < STRAIN_MIN) &
                                 (np.abs(rlL * rL - rlL) * 1000.0
                                  >= VISIBLE_CHANGE_MM)).sum()),
                            "floor_mm": VISIBLE_CHANGE_MM,
                            "max_lengthening_mm": round(float(
                                np.max(rlL * rL - rlL)) * 1000.0, 4),
                            "max_shortening_mm": round(float(
                                np.max(rlL - rlL * rL)) * 1000.0, 4),
                            "is": ("of the edges failing the ratio bounds, "
                                   "how many actually moved at least "
                                   "%.1f mm" % VISIBLE_CHANGE_MM)},
                        "over_max_by_region": _tally(
                            wL[rL > STRAIN_MAX]),
                        "under_min_by_region": _tally(
                            wL[rL < STRAIN_MIN]),
                        "worst_stretch_at": str(wL[hiL]),
                        "worst_squeeze_at": str(wL[loL]),
                        "is": ("the population the stretching finding is "
                               "scored on: rest edges at or over %.4f mm"
                               % (STRAIN_MIN_EDGE_M * 1000.0)),
                    },
                },
                "girth": {
                    "slices": len(grows),
                    "min_ratio": round(gmin[3], 4),
                    "min_at": {"bone": gmin[1], "slice": gmin[2],
                               "rest_mm": round(gmin[4], 4),
                               "posed_mm": round(gmin[5], 4)},
                    "below_threshold": sorted(
                        [{"bone": g[1], "slice": g[2],
                          "ratio": round(g[3], 4)}
                         for g in grows if g[3] < GIRTH_MIN_RATIO],
                        key=lambda x: x["ratio"]),
                },
                "seam": {
                    "girth_rest_mm": round(seam_rest[side]["girth_mm"], 4),
                    "girth_posed_mm": round(sg, 4),
                    "girth_ratio": round(sg / seam_rest[side]["girth_mm"], 4),
                    "edge_max_ratio": round(float(sr.max()), 4),
                    "edge_min_ratio": round(float(sr.min()), 4),
                },
                "clipping": _clip_block(introduced, deep, side),
                "distal_to_palm_centroid_mm": tip,
            }
            if strain_examples:
                bad = np.nonzero((rL > STRAIN_MAX) | (rL < STRAIN_MIN))[0]
                dmm = np.abs(rlL * rL - rlL) * 1000.0
                order = bad[np.argsort(-dmm[bad])][:strain_examples]
                block["sides"][side]["strain"]["over_floor"]["examples"] = [
                    {"edge": [int(eL[k][0]), int(eL[k][1])],
                     "where": str(wL[k]),
                     "ratio": round(float(rL[k]), 4),
                     "rest_mm": round(float(rlL[k]) * 1000.0, 4),
                     "posed_mm": round(float(rlL[k] * rL[k]) * 1000.0, 4),
                     "change_mm": round(float(dmm[k]), 4),
                     "rest_co_m": [[round(float(c), 6) for c in rest[int(x)]]
                                   for x in eL[k]],
                     "weights": [weight_row(eL[k][0]), weight_row(eL[k][1])]}
                    for k in order]
        results[pose_name] = block

    report["poses"] = results

    # AT WHAT ANGLE DOES THE SEAM ACTUALLY BREAK?
    #
    # `wrist_rotate` drives 80 degrees of twist through the Hand bone
    # alone. That is a deliberate stress test and it is NOT how a wrist
    # works: the wrist joint barely twists, the forearm pronates, and a
    # VRChat rig spends that rotation on the lower arm. A seam that fails
    # at 80 and holds at 40 is a different fact from a seam that fails at
    # 10, and reporting only the 80 leaves Gary unable to tell them
    # apart. So the twist is swept and the largest angle whose seam still
    # clears the floor is reported as a number, not an opinion.
    sweep = {}
    for side in SIDES:
        sweep[side] = []
    for deg in (10, 20, 30, 40, 50, 60, 70, 80):
        clear_pose(arm)
        for side in SIDES:
            set_rotation(arm, "%sHand" % side,
                         axes[side]["wrist_twist_axis"], float(deg))
        bpy.context.view_layer.update()
        pts = evaluated_points(body, nverts)
        for side in SIDES:
            m = seam[side]
            g = float(np.linalg.norm(
                pts[m] - pts[m].mean(axis=0), axis=1).mean()) * 1000.0
            sweep[side].append(
                {"twist_deg": deg,
                 "seam_girth_mm": round(g, 4),
                 "seam_girth_ratio": round(g / seam_rest[side]["girth_mm"],
                                           4)})
    holds = {}
    for side in SIDES:
        ok = [r["twist_deg"] for r in sweep[side]
              if r["seam_girth_ratio"] >= SEAM_GIRTH_MIN_RATIO]
        holds[side] = max(ok) if ok else 0
    report["wrist_twist_sweep"] = {
        "rows": sweep,
        "seam_holds_to_deg": holds,
        "floor": SEAM_GIRTH_MIN_RATIO,
        "why": ("the twist is applied to the Hand bone alone, which is "
                "the harshest place to put it; a rig that spends this "
                "rotation on the lower arm never reaches the angles at "
                "the bottom of this table"),
    }
    clear_pose(arm)

    # THE END-TO-END CHECK ON THE CURL SIGN.
    #
    # The +-15 degree probe rotates ONE link, so the chain swings rigidly
    # about its own proximal head and the tip rides a sphere: it cannot
    # tell a fist from a hyperextension by distance alone, which is why
    # the sign above is read along the palm normal instead.
    #
    # `fist` and `open` bend all THREE links, so the chain actually folds
    # and the tip genuinely travels toward or away from the palm. If the
    # sign were backwards, `fist` would extend the fingers backwards and
    # its tips would be FARTHER from the palm than `open`'s. This check
    # costs no extra pose and it RAISES, because every finding below a
    # backwards sign would be a finding about a nonsense pose.
    fold = {}
    for side in SIDES:
        fold[side] = {}
        for d in DIGITS:
            f = results["fist"]["sides"][side]["distal_to_palm_centroid_mm"][d]
            o = results["open"]["sides"][side]["distal_to_palm_centroid_mm"][d]
            fold[side][d] = {"fist_mm": f, "open_mm": o,
                             "fist_closer_by_mm": round(o - f, 4),
                             "folds_inward": bool(f < o)}
    backwards = [(s2, d) for s2 in SIDES for d in DIGITS
                 if not fold[s2][d]["folds_inward"]]
    report["curl_sign_end_to_end"] = {
        "rule": ("a fist must put each fingertip CLOSER to the palm than "
                 "an open hand does; all three links bend, so unlike the "
                 "15-degree probe this distance has a real lever"),
        "per_digit": fold,
        "backwards": ["%s %s" % (a, b) for a, b in backwards],
    }
    if backwards:
        raise SystemExit(
            "the derived curl sign folds these digits the wrong way, so "
            "every pose below them is meaningless: %s"
            % ["%s %s" % (a, b) for a, b in backwards])

    findings = []
    for pose_name in POSE_ORDER:
        if pose_name == "rest":
            continue
        for side in SIDES:
            s = results[pose_name]["sides"][side]
            if s["girth"]["min_ratio"] < GIRTH_MIN_RATIO:
                findings.append({
                    "defect": "collapsing or candy-wrapper twisting",
                    "pose": pose_name, "side": side,
                    "girth_min_ratio": s["girth"]["min_ratio"],
                    "at": s["girth"]["min_at"]})
            f = s["strain"]["over_floor"]
            if f["over_max"] or f["under_min"]:
                findings.append({
                    "defect": "stretching",
                    "pose": pose_name, "side": side,
                    "over_max": f["over_max"],
                    "under_min": f["under_min"],
                    "of_edges": f["edges"],
                    "max_ratio": f["max_ratio"],
                    "min_ratio": f["min_ratio"],
                    "worst_stretch_mm": [f["worst_stretch_rest_mm"],
                                         f["worst_stretch_posed_mm"]],
                    "worst_squeeze_mm": [f["worst_squeeze_rest_mm"],
                                         f["worst_squeeze_posed_mm"]],
                    "change_mm": f["change_mm"],
                    "worst_stretch_at": f["worst_stretch_at"],
                    "worst_squeeze_at": f["worst_squeeze_at"],
                    "over_max_by_region": f["over_max_by_region"],
                    "under_min_by_region": f["under_min_by_region"],
                    "scored_on": f["is"],
                    "unfiltered_max_ratio": s["strain"]["max_ratio"],
                    "unfiltered_min_ratio": s["strain"]["min_ratio"]})
            c = s["clipping"]
            if c["over_depth_floor"]:
                findings.append({
                    "defect": "clipping",
                    "pose": pose_name, "side": side,
                    "pairs_over_depth_floor": c["over_depth_floor"],
                    "max_depth_mm": c["max_depth_mm"],
                    "depth_floor_mm": c["depth_floor_mm"],
                    "region_pairs": c["region_pairs"],
                    "deepest": c["deepest"],
                    "introduced_triangle_pairs":
                        c["introduced_triangle_pairs"],
                    "of_which_share_a_vertex": c["share_a_vertex"],
                    "scored_on": c["is"]})
            if s["seam"]["girth_ratio"] < SEAM_GIRTH_MIN_RATIO:
                findings.append({
                    "defect": "broken wrist seam",
                    "pose": pose_name, "side": side,
                    "seam_girth_ratio": s["seam"]["girth_ratio"]})
    report["findings"] = findings

    # GARY NAMED FIVE DEFECTS. ANSWER EACH ONE BY NAME.
    #
    # A flat list of 20 findings does not say which of the five he asked
    # about actually happened, and three of them did not. Each row below
    # is the worst number measured for that defect across every pose and
    # both hands, beside the threshold it was judged against, so the
    # answer and its evidence cannot drift apart.
    posed = [pn for pn in POSE_ORDER if pn != "rest"]

    def worst(fn):
        return max((fn(results[pn]["sides"][sd]), pn, sd)
                   for pn in posed for sd in SIDES)

    g_worst = min((results[pn]["sides"][sd]["girth"]["min_ratio"], pn, sd)
                  for pn in posed for sd in SIDES)
    c_worst = worst(lambda b: b["clipping"]["over_depth_floor"])
    c_deep = worst(lambda b: b["clipping"]["max_depth_mm"])
    st_worst = worst(lambda b: b["strain"]["over_floor"]["over_max"]
                     + b["strain"]["over_floor"]["under_min"])
    se_worst = min((results[pn]["sides"][sd]["seam"]["girth_ratio"], pn, sd)
                   for pn in posed for sd in SIDES)
    report["summary"] = {
        "collapsing": {
            "happened": bool(g_worst[0] < GIRTH_MIN_RATIO),
            "worst_slice_girth_ratio": g_worst[0],
            "at": "%s %s" % (g_worst[1], g_worst[2]),
            "floor": GIRTH_MIN_RATIO},
        "candy_wrapper_twisting": {
            "happened": bool(g_worst[0] < GIRTH_MIN_RATIO),
            "note": ("the same instrument answers both: a candy wrapper "
                     "IS a slice whose girth collapses under twist, and "
                     "the twist poses are in the population above"),
            "worst_under_twist": min(
                (results[pn]["sides"][sd]["girth"]["min_ratio"], pn, sd)
                for pn in ("wrist_rotate", "wrist_rotate_back")
                for sd in SIDES)[0]},
        "clipping": {
            "happened": bool(c_worst[0] > 0),
            "pairs_over_depth_floor": c_worst[0],
            "deepest_crossing_mm": c_deep[0],
            "depth_floor_mm": round(CLIP_DEPTH_MIN_M * 1000.0, 4),
            "at": "%s %s" % (c_deep[1], c_deep[2])},
        "stretching": {
            "happened": bool(st_worst[0] > 0),
            "worst_pose_failing_edges": st_worst[0],
            "worst_pose_failing_edges_that_moved_a_visible_distance": max(
                (results[pn]["sides"][sd]["strain"]["over_floor"]["change_mm"]
                 ["over_max_visible"]
                 + results[pn]["sides"][sd]["strain"]["over_floor"]
                 ["change_mm"]["under_min_visible"], pn, sd)
                for pn in posed for sd in SIDES)[0],
            "largest_lengthening_mm": max(
                results[pn]["sides"][sd]["strain"]["over_floor"]["change_mm"]
                ["max_lengthening_mm"] for pn in posed for sd in SIDES),
            "largest_shortening_mm": max(
                results[pn]["sides"][sd]["strain"]["over_floor"]["change_mm"]
                ["max_shortening_mm"] for pn in posed for sd in SIDES),
            "visible_floor_mm": VISIBLE_CHANGE_MM,
            "of_edges": results["rest"]["sides"]["Left"][
                "strain"]["over_floor"]["edges"],
            "at": "%s %s" % (st_worst[1], st_worst[2]),
            "bounds": [STRAIN_MIN, STRAIN_MAX]},
        "broken_wrist_seam": {
            "happened": bool(se_worst[0] < SEAM_GIRTH_MIN_RATIO),
            "worst_seam_girth_ratio": se_worst[0],
            "at": "%s %s" % (se_worst[1], se_worst[2]),
            "floor": SEAM_GIRTH_MIN_RATIO,
            "hand_bone_twist_the_seam_holds_to_deg":
                report["wrist_twist_sweep"]["seam_holds_to_deg"]},
    }
    report["verdict"] = "CLEAN" if not findings else "DEFECTS_REPORTED"

    (out_dir / "deform.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8", newline="\n")
    print(json.dumps({"verdict": report["verdict"],
                      "findings": len(findings)}, indent=2))
    print("<<<DIGIT_DEFORM_OK>>>")


if __name__ == "__main__":
    main()
