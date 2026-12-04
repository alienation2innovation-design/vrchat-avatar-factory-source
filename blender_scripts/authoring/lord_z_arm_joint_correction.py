"""THE ELBOW IS A JOINT-PLACEMENT DEFECT, and this stage places the joint.

Gary wore `lord-z:Windows:LOCAL_BUILD_TEST:7f33522a3c39:9f1c0b4652b4`
and reported that the elbows bend around the biceps, the upper arms look
undersized, and the arms collapse, stretch and behave like rubber. The
z28-arm-divergence investigation (docs/r14/evidence/z28-arm-divergence/
FINDINGS.md, sections 6-13) established, with five instruments that share
no code:

  * the arm SURFACE is the Meshy source to under a millimetre of median
    deviation -- there is nothing to sculpt;
  * the armature elbow (the `LowerArm` head) sits at 0.4011 of the
    UpperArm->Hand chord on both sides, a bit-exact mirror, while the
    source's own visible elbow sits at 0.5177 (Left) and 0.5319 (Right)
    -- the bone is 49.110 / 55.110 mm PROXIMAL of the elbow the skin
    actually has, so the hinge is inside the biceps;
  * weights cannot move a hinge, so the category is neither sculpt nor
    weighting: it is JOINT PLACEMENT.

The correction has one clear direction and a source-measured magnitude
on each side, so this stage does exactly that and nothing wider.

WHAT IT DOES.

  1. Moves each `LowerArm` head -- and with it, because the chain is
     connected, the `UpperArm` tail -- to the centroid of the source's
     own elbow cross-section, `elbow_waist.centre_mm` in
     `source-arm-landmarks.json`, mapped into the candidate frame by the
     head-fitted registration recorded in `source-arm-centreline.json`.
     LEFT AND RIGHT ARE READ SEPARATELY from separately measured
     landmarks; nothing is mirrored. The `UpperArm` head (shoulder) and
     the `Hand` head (the approved wrist interface) do not move: the
     shoulder correction is unsized (FINDINGS section 13.7) and the hand
     is Gary-approved.
  2. Re-aligns each moved bone's roll so its rest Z axis stays as close
     as possible to what it was, so the flexion axis the deformation
     board derives from the chain is carried rather than reset.
  3. Redistributes the UpperArm/LowerArm weight along the arm's OWN
     centreline -- the committed source stations' `centre_mm`, `tangent`
     and `arc_mm`, in the candidate frame -- with a smoothstep centred on
     the new elbow whose half-width is a declared fraction of that side's
     measured elbow section radius. Only the mass the two arm bones
     already hold on a vertex is redistributed between them; every other
     group on every vertex (Shoulder, Chest, Hand, every digit) is left
     bit-identical. The mask is bounded by source landmarks: from the
     `proximal_waist` (the neck between deltoid and biceps) to the
     midpoint between `forearm_belly` and `wrist_waist`, which stops
     well short of the authored wrist seam.

WHAT IT PROVES, or refuses. Before and after, it digests every mesh's
coordinates, topology, UVs, shape keys and materials, every bone's rest
matrix, and every vertex group row. It REFUSES if anything changed
except the four arm bones and the four arm groups inside the mask -- a
moved vertex, a changed hand weight, a changed Hand bone or a changed
material is a refusal, not a warning.

    python -m tools.lb_qa lord_z_arm_joint_correction -- \
        --subject <rigged.blend> --out <dir> \
        --landmarks docs/r14/evidence/z28-arm-divergence/source-arm-landmarks.json \
        --centreline docs/r14/evidence/z28-arm-divergence/source-arm-centreline.json \
        [--blend-half-radii 0.5] [--mesh Beeruz_Body] [--armature Beeruz_Armature]

WHAT IT DOES NOT DO. It does not move the shoulder, add a twist bone,
change skinning method, sculpt, scale, retopologise or recolour
anything, and it does not touch the approved hands. It approves
nothing: the deformation is measured by `arm_deformation_board` on this
output against the same cameras as the worn candidate, and appearance
is Gary's.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction('lord_z_arm_joint_correction')


SCHEMA = "af-arm-joint-correction/1"
STAGE = "lord_z_arm_joint_correction"

#: The landmark whose section centroid becomes the elbow joint, and the
#: two landmarks that bound the re-weighted band. All three are rows of
#: `source-arm-landmarks.json`, measured on the Meshy source.
ELBOW_LANDMARK = "elbow_waist"
MASK_PROXIMAL = "proximal_waist"
MASK_DISTAL_PAIR = ("forearm_belly", "wrist_waist")

#: Blend half-width as a fraction of the elbow section's equivalent
#: radius. Declared, recorded, and the ONLY free parameter here. 1.0
#: makes the whole UpperArm->LowerArm transition ONE SECTION DIAMETER
#: wide, centred on the elbow. Measured on Lord Z with matched boards:
#: 0.5 (one radius) folds like paper and interpenetrates at 90 degrees
#: (max edge stretch 2.16, biceps rigid); 1.0 keeps the biceps rigid and
#: halves the peak (1.60); 1.25 gains little more (1.61) while its band
#: reaches the forearm belly; 1.5 is refused because it reaches the
#: authored wrist seam. The worn candidate's blend was ~170 mm wide and
#: centred 50 mm inside the biceps -- that width is the rubber.
DEFAULT_BLEND_HALF_RADII = 1.0

#: A vertex further than this many section radii from the local
#: centreline is not on the arm (the candidate carries a handful of
#: far strays with arm weight, at 800+ mm) and is left alone.
PERP_RADII = 1.5

#: Rows are checked to sum to one afterwards to this tolerance.
SUM_TOLERANCE = 1.0e-6
#: A weight below this is dropped from the row rather than written.
WEIGHT_FLOOR = 1.0e-6
#: A bone whose rest matrix moved by less than this (metres for the
#: translation column, unitless for the rotation block) is UNCHANGED.
#: Blender stores a child bone parent-relative in float32 and re-derives
#: its armature-space matrix when a parent is edited, so the Hand and
#: digit chains below a moved LowerArm come back different by ~3e-7 with
#: head, tail and roll bit-identical in edit space. That is float noise,
#: measured; a moved hand is four orders of magnitude larger.
BONE_TOLERANCE = 1.0e-6

NEWLINE = chr(10)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _refuse(message):
    raise SystemExit("REFUSED: %s" % message)


def smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ----------------------------------------------------------------------
# digests: what "nothing else changed" is measured with
# ----------------------------------------------------------------------

def mesh_digests():
    """Per mesh: coordinates, topology, UVs, shape keys, material slots."""
    out = {}
    for obj in sorted((o for o in bpy.data.objects if o.type == "MESH"),
                      key=lambda o: o.name):
        mesh = obj.data
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        loops = np.empty(len(mesh.loops), dtype=np.int32)
        mesh.loops.foreach_get("vertex_index", loops)
        h_topo = hashlib.sha256(loops.tobytes())
        h_topo.update(str(len(mesh.polygons)).encode("utf-8"))
        h_uv = hashlib.sha256()
        for layer in mesh.uv_layers:
            h_uv.update(layer.name.encode("utf-8"))
            uv = np.empty(len(layer.data) * 2, dtype=np.float64)
            layer.data.foreach_get("uv", uv)
            h_uv.update(uv.tobytes())
        h_keys = hashlib.sha256()
        if mesh.shape_keys:
            for block in mesh.shape_keys.key_blocks:
                h_keys.update(block.name.encode("utf-8"))
                pts = np.empty(len(block.data) * 3, dtype=np.float64)
                block.data.foreach_get("co", pts)
                h_keys.update(pts.tobytes())
        h_slots = hashlib.sha256()
        for slot in obj.material_slots:
            h_slots.update((slot.material.name if slot.material
                            else "-").encode("utf-8"))
        h_xf = hashlib.sha256(
            np.array(obj.matrix_world, dtype=np.float64).tobytes())
        out[obj.name] = {
            "coordinates": hashlib.sha256(co.tobytes()).hexdigest(),
            "topology": h_topo.hexdigest(),
            "uv": h_uv.hexdigest(),
            "shape_keys": h_keys.hexdigest(),
            "material_slots": h_slots.hexdigest(),
            "matrix_world": h_xf.hexdigest(),
        }
    return out


def material_digest():
    """Node names, node types and every link, for every material."""
    h = hashlib.sha256()
    for mat in sorted(bpy.data.materials, key=lambda m: m.name):
        h.update(mat.name.encode("utf-8"))
        if not mat.use_nodes:
            continue
        for node in sorted(mat.node_tree.nodes, key=lambda n: n.name):
            h.update(("%s|%s" % (node.name, node.type)).encode("utf-8"))
            for sock in node.inputs:
                val = getattr(sock, "default_value", None)
                if val is None:
                    continue
                try:
                    h.update(json.dumps(list(val)).encode("utf-8"))
                except TypeError:
                    h.update(repr(val).encode("utf-8"))
        for link in sorted(mat.node_tree.links,
                           key=lambda k: (k.from_node.name,
                                          k.from_socket.name,
                                          k.to_node.name,
                                          k.to_socket.name)):
            h.update(("%s.%s>%s.%s" % (link.from_node.name,
                                       link.from_socket.name,
                                       link.to_node.name,
                                       link.to_socket.name))
                     .encode("utf-8"))
    return h.hexdigest()


def bone_snapshot(arm):
    out = {}
    for bone in arm.data.bones:
        out[bone.name] = {
            "matrix_local": np.array(bone.matrix_local, dtype=np.float64),
            "head": [round(v, 9) for v in bone.head_local],
            "tail": [round(v, 9) for v in bone.tail_local],
            "parent": bone.parent.name if bone.parent else None,
            "use_connect": bone.use_connect,
            "use_deform": bone.use_deform,
        }
    return out


def weight_rows(body):
    """`{vertex_index: {group_name: weight}}` for every vertex."""
    name_of = {g.index: g.name for g in body.vertex_groups}
    rows = {}
    for vert in body.data.vertices:
        rows[vert.index] = {name_of[e.group]: float(e.weight)
                            for e in vert.groups}
    return rows


# ----------------------------------------------------------------------
# the source evidence, checked before it is used
# ----------------------------------------------------------------------

def load_evidence(landmarks_path, centreline_path, subject_sha):
    landmarks = json.loads(Path(landmarks_path).read_text(encoding="utf-8"))
    centreline = json.loads(Path(centreline_path).read_text(encoding="utf-8"))
    problems = []
    if not str(centreline.get("schema", "")).startswith(
            "af-source-arm-centreline/"):
        problems.append("centreline schema is %r" % centreline.get("schema"))
    cand = (centreline.get("candidate") or {})
    if cand.get("sha256") != subject_sha:
        problems.append(
            "the centreline evidence was measured against candidate %s, "
            "not this subject %s; the registration offset is not known to "
            "apply" % (str(cand.get("sha256"))[:12], subject_sha[:12]))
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
        needed = (ELBOW_LANDMARK, MASK_PROXIMAL) + MASK_DISTAL_PAIR
        for name in needed:
            row = rows.get(name)
            if row is None:
                problems.append("%s landmark %s is absent" % (side, name))
                continue
            key = tuple(row["centre_mm"])
            if key not in by_centre:
                # PROVENANCE: a landmark is a station of the provenanced
                # centreline, bit for bit, or it is not evidence.
                problems.append(
                    "%s landmark %s centre %s is not a station of the "
                    "centreline; its provenance is not established"
                    % (side, name, list(key)))
        sides[side] = {"stations": stations, "landmarks": rows}
    return landmarks, centreline, offset, sides, problems


class Centreline:
    """The source arm's own axis, in the candidate frame, in metres."""

    def __init__(self, stations, offset_mm, scale_mm):
        off = np.array(offset_mm, dtype=np.float64)
        self.centre = (np.array([s["centre_mm"] for s in stations],
                                dtype=np.float64) - off) / scale_mm
        self.tangent = np.array([s["tangent"] for s in stations],
                                dtype=np.float64)
        self.tangent /= np.linalg.norm(self.tangent, axis=1)[:, None]
        self.arc = np.array([s["arc_mm"] for s in stations],
                            dtype=np.float64) / scale_mm
        self.eqr = np.array([s["equivalent_radius_mm"] for s in stations],
                            dtype=np.float64) / scale_mm
        self.along = np.array([s["along_mm"] for s in stations],
                              dtype=np.float64)

    def locate(self, points):
        """Nearest station, local arc coordinate and perpendicular offset."""
        d = points[:, None, :] - self.centre[None, :, :]
        dist = np.linalg.norm(d, axis=2)
        idx = np.argmin(dist, axis=1)
        rel = points - self.centre[idx]
        t = self.tangent[idx]
        s = np.einsum("ij,ij->i", rel, t)
        perp = np.linalg.norm(rel - s[:, None] * t, axis=1)
        return idx, self.arc[idx] + s, perp

    def arc_of_landmark(self, row, offset_mm, scale_mm):
        c = (np.array(row["centre_mm"], dtype=np.float64)
             - np.array(offset_mm)) / scale_mm
        idx, arc, _ = self.locate(c[None, :])
        return float(arc[0]), int(idx[0])


# ----------------------------------------------------------------------
# main
# ----------------------------------------------------------------------

def main():
    args = _args()
    for required in ("subject", "out", "landmarks", "centreline"):
        if not args.get(required):
            _refuse("--%s is required" % required)
    subject = Path(args["subject"]).resolve()
    out_dir = Path(args["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once"
                % blend_out)
    half_radii = float(args.get("blend_half_radii", DEFAULT_BLEND_HALF_RADII))
    if not (0.0 < half_radii <= 2.0):
        _refuse("--blend-half-radii %r is outside (0, 2]" % half_radii)

    subject_sha = sha256_of(subject)
    landmarks, centreline, offset_mm, sides, problems = load_evidence(
        args["landmarks"], args["centreline"], subject_sha)
    if problems:
        _refuse("; ".join(problems))

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(args.get("mesh", "Beeruz_Body"))
    if body is None:
        _refuse("the subject carries no %s mesh" % args.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(args.get("armature", "Beeruz_Armature"))
    if arm is None:
        _refuse("the subject carries no %s armature"
                % args.get("armature", "Beeruz_Armature"))
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    if arm.matrix_world != arm.matrix_world.Identity(4) or \
            body.matrix_world != body.matrix_world.Identity(4):
        _refuse("armature or body carries a non-identity world transform; "
                "the landmark frame would not be the bone frame")

    # ---- before -----------------------------------------------------
    before = {"meshes": mesh_digests(), "materials": material_digest(),
              "bones": bone_snapshot(arm), "rows": weight_rows(body)}

    n = len(body.data.vertices)
    co = np.empty(n * 3, dtype=np.float64)
    body.data.vertices.foreach_get("co", co)
    co = co.reshape(n, 3)

    report = {
        "schema": SCHEMA,
        "stage": STAGE,
        "subject": str(subject),
        "subject_sha256": subject_sha,
        "mesh": body.name,
        "armature": arm.name,
        "vertices": n,
        "units": {"scale_length_mm_per_unit": scale_mm},
        "evidence": {
            "landmarks": {"path": str(Path(args["landmarks"])),
                          "sha256": sha256_of(args["landmarks"])},
            "centreline": {"path": str(Path(args["centreline"])),
                           "sha256": sha256_of(args["centreline"]),
                           "schema": centreline.get("schema"),
                           "producer": centreline.get("producer"),
                           "source": centreline.get("source"),
                           "registration_offset_mm": offset_mm},
        },
        "parameters": {"blend_half_radii": half_radii,
                       "perp_radii": PERP_RADII,
                       "elbow_landmark": ELBOW_LANDMARK,
                       "mask_proximal_landmark": MASK_PROXIMAL,
                       "mask_distal_landmarks": list(MASK_DISTAL_PAIR),
                       "sum_tolerance": SUM_TOLERANCE,
                       "weight_floor": WEIGHT_FLOOR},
        "sides": {},
        "refusals": [],
    }

    plan = {}
    for side in ("Left", "Right"):
        up, lo, hd = ("%s%s" % (side, k) for k in ("UpperArm", "LowerArm", "Hand"))
        for name in (up, lo, hd):
            if name not in arm.data.bones:
                _refuse("bone %s is absent" % name)
        b_up, b_lo, b_hd = (arm.data.bones[k] for k in (up, lo, hd))
        # `is` fails on bpy wrappers (each access is a new proxy); compare names.
        if not (b_lo.parent and b_lo.parent.name == up and b_lo.use_connect
                and b_hd.parent and b_hd.parent.name == lo and b_hd.use_connect):
            _refuse("%s chain is not UpperArm->LowerArm->Hand connected"
                    % side)
        rows = sides[side]["landmarks"]
        cl = Centreline(sides[side]["stations"], offset_mm, scale_mm)
        target = (np.array(rows[ELBOW_LANDMARK]["centre_mm"], dtype=np.float64)
                  - np.array(offset_mm)) / scale_mm
        elbow_arc, elbow_idx = cl.arc_of_landmark(rows[ELBOW_LANDMARK],
                                                  offset_mm, scale_mm)
        prox_arc, _ = cl.arc_of_landmark(rows[MASK_PROXIMAL], offset_mm, scale_mm)
        d0, _ = cl.arc_of_landmark(rows[MASK_DISTAL_PAIR[0]], offset_mm, scale_mm)
        d1, _ = cl.arc_of_landmark(rows[MASK_DISTAL_PAIR[1]], offset_mm, scale_mm)
        distal_arc = 0.5 * (d0 + d1)
        elbow_radius = float(cl.eqr[elbow_idx])
        half = half_radii * elbow_radius
        if not (prox_arc < elbow_arc - half and elbow_arc + half < distal_arc):
            _refuse("%s blend band [%.1f, %.1f] mm does not sit inside the "
                    "mask [%.1f, %.1f] mm" % (
                        side, (elbow_arc - half) * scale_mm,
                        (elbow_arc + half) * scale_mm,
                        prox_arc * scale_mm, distal_arc * scale_mm))
        old_head = np.array(b_lo.head_local, dtype=np.float64)
        plan[side] = {"up": up, "lo": lo, "hd": hd, "cl": cl,
                      "target": target, "elbow_arc": elbow_arc,
                      "prox_arc": prox_arc, "distal_arc": distal_arc,
                      "half": half, "elbow_radius": elbow_radius,
                      "old_head": old_head}
        shoulder = np.array(b_up.head_local, dtype=np.float64)
        wrist = np.array(b_hd.head_local, dtype=np.float64)
        chord = wrist - shoulder
        chord_len = float(np.linalg.norm(chord))
        unit = chord / chord_len
        report["sides"][side] = {
            "elbow": {
                "landmark": ELBOW_LANDMARK,
                "source_centre_mm": rows[ELBOW_LANDMARK]["centre_mm"],
                "source_along_mm": rows[ELBOW_LANDMARK]["along_mm"],
                "source_arc_mm": rows[ELBOW_LANDMARK]["arc_mm"],
                "section_equivalent_radius_mm": round(elbow_radius * scale_mm, 4),
                "target_candidate_mm": [round(v * scale_mm, 4) for v in target],
                "old_head_mm": [round(v * scale_mm, 4) for v in old_head],
                "move_mm": round(float(np.linalg.norm(target - old_head)) * scale_mm, 4),
                "old_chord_fraction": round(float((old_head - shoulder) @ unit) / chord_len, 5),
                "new_chord_fraction": round(float((target - shoulder) @ unit) / chord_len, 5),
                "along_chord_shift_mm": round(float((target - old_head) @ unit) * scale_mm, 4),
            },
            "band": {
                "mask_arc_mm": [round(prox_arc * scale_mm, 3),
                                round(distal_arc * scale_mm, 3)],
                "blend_arc_mm": [round((elbow_arc - half) * scale_mm, 3),
                                 round((elbow_arc + half) * scale_mm, 3)],
                "blend_half_width_mm": round(half * scale_mm, 3),
                "elbow_arc_mm": round(elbow_arc * scale_mm, 3),
            },
        }

    # ---- 1. move the elbow joints, per side -------------------------
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        ebs = arm.data.edit_bones
        for side, p in plan.items():
            e_up, e_lo, e_hd = ebs[p["up"]], ebs[p["lo"]], ebs[p["hd"]]
            old_axes = {name: (Vector(ebs[name].x_axis), Vector(ebs[name].z_axis))
                        for name in (p["up"], p["lo"])}
            hand_before = (Vector(e_hd.head), Vector(e_hd.tail), float(e_hd.roll))
            e_lo.head = Vector(p["target"].tolist())
            # connected: the UpperArm tail follows. Verify, do not assume.
            if (Vector(e_up.tail) - e_lo.head).length > 1e-9:
                _refuse("%s UpperArm tail did not follow the LowerArm head"
                        % side)
            for name in (p["up"], p["lo"]):
                _, old_z = old_axes[name]
                ebs[name].align_roll(old_z)
            hand_after = (Vector(e_hd.head), Vector(e_hd.tail), float(e_hd.roll))
            if any((a - b).length > 1e-12 for a, b in zip(hand_before[:2], hand_after[:2])) \
                    or abs(hand_before[2] - hand_after[2]) > 1e-12:
                _refuse("%s Hand bone moved; the wrist interface is approved "
                        "and fixed" % side)
            report["sides"][side]["bones"] = {
                name: {"head_mm": [round(v * scale_mm, 4) for v in ebs[name].head],
                       "tail_mm": [round(v * scale_mm, 4) for v in ebs[name].tail],
                       "length_mm": round(ebs[name].length * scale_mm, 4),
                       "roll_deg": round(np.degrees(ebs[name].roll), 4),
                       "x_axis": [round(v, 6) for v in ebs[name].x_axis],
                       "z_axis": [round(v, 6) for v in ebs[name].z_axis],
                       "z_axis_before": [round(v, 6) for v in old_axes[name][1]],
                       "z_axis_kept_deg": round(np.degrees(
                           Vector(ebs[name].z_axis).angle(old_axes[name][1])), 4)}
                for name in (p["up"], p["lo"])}
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")

    for side, p in plan.items():
        b_up, b_lo, b_hd = (arm.data.bones[p[k]] for k in ("up", "lo", "hd"))
        u = np.array(b_lo.head_local) - np.array(b_up.head_local)
        l_ = np.array(b_hd.head_local) - np.array(b_lo.head_local)
        bend = float(np.degrees(np.arccos(np.clip(
            (u @ l_) / (np.linalg.norm(u) * np.linalg.norm(l_)), -1.0, 1.0))))
        report["sides"][side]["chain"] = {
            "upper_mm": round(float(np.linalg.norm(u)) * scale_mm, 4),
            "lower_mm": round(float(np.linalg.norm(l_)) * scale_mm, 4),
            "chain_fraction": round(float(np.linalg.norm(u)
                                          / (np.linalg.norm(u) + np.linalg.norm(l_))), 5),
            "rest_bend_deg": round(bend, 4),
        }

    # ---- 2. redistribute the arm mass along the arm's own axis ------
    groups = {g.name: g for g in body.vertex_groups}
    rows_before = before["rows"]
    for side, p in plan.items():
        up, lo = p["up"], p["lo"]
        g_up, g_lo = groups[up], groups[lo]
        members = np.array(sorted(i for i, r in rows_before.items()
                                  if up in r or lo in r), dtype=np.int64)
        idx, arc, perp = p["cl"].locate(co[members])
        radius_at = p["cl"].eqr[idx]
        in_band = (arc >= p["prox_arc"]) & (arc <= p["distal_arc"])
        on_arm = perp <= PERP_RADII * radius_at
        mask = in_band & on_arm
        f = 1.0 - smoothstep((arc - (p["elbow_arc"] - p["half"])) / (2.0 * p["half"]))
        touched, changed = 0, 0
        profile = {}
        for k, vi in enumerate(members):
            if not mask[k]:
                continue
            row = rows_before[int(vi)]
            mass = row.get(up, 0.0) + row.get(lo, 0.0)
            if mass <= 0.0:
                continue
            w_up = mass * float(f[k])
            w_lo = mass - w_up
            touched += 1
            if abs(w_up - row.get(up, 0.0)) > 1e-12 or abs(w_lo - row.get(lo, 0.0)) > 1e-12:
                changed += 1
            for g, w in ((g_up, w_up), (g_lo, w_lo)):
                if w > WEIGHT_FLOOR:
                    g.add([int(vi)], float(w), "REPLACE")
                else:
                    g.remove([int(vi)])
            b = int(np.floor(arc[k] * scale_mm / 10.0)) * 10
            profile.setdefault(b, []).append((float(f[k]), mass))
        report["sides"][side]["weights"] = {
            "members_with_arm_mass": int(len(members)),
            "in_mask": int(mask.sum()),
            "rejected_off_arm": int((in_band & ~on_arm).sum()),
            "rows_rewritten": touched,
            "rows_changed": changed,
            "profile_upper_fraction_by_arc_bin_mm": {
                str(b): round(float(np.mean([v[0] for v in vals])), 4)
                for b, vals in sorted(profile.items())},
        }

    # ---- 3. prove nothing else changed --------------------------------
    after = {"meshes": mesh_digests(), "materials": material_digest(),
             "bones": bone_snapshot(arm), "rows": weight_rows(body)}
    unchanged = {"materials": before["materials"] == after["materials"],
                 "meshes": {}, "bones_changed": [], "bones_unchanged": 0,
                 "vertex_rows_changed_outside_mask": 0,
                 "protected_group_rows_changed": 0,
                 "rows_not_summing_to_one": 0}
    for name, d in before["meshes"].items():
        diff = [k for k, v in d.items() if after["meshes"].get(name, {}).get(k) != v]
        unchanged["meshes"][name] = "identical" if not diff else diff
        if diff:
            report["refusals"].append("mesh %s changed in %s" % (name, diff))
    if not unchanged["materials"]:
        report["refusals"].append("materials changed")
    expected_bones = {p["up"] for p in plan.values()} | {p["lo"] for p in plan.values()}
    noise_max = 0.0
    for name, d in before["bones"].items():
        delta = float(np.abs(after["bones"][name]["matrix_local"]
                             - d["matrix_local"]).max())
        if delta > BONE_TOLERANCE:
            unchanged["bones_changed"].append(name)
            if name not in expected_bones:
                report["refusals"].append(
                    "bone %s changed by %.3e" % (name, delta))
        else:
            unchanged["bones_unchanged"] += 1
            if name not in expected_bones:
                noise_max = max(noise_max, delta)
    unchanged["bones_float_noise_max"] = noise_max
    unchanged["bones_tolerance"] = BONE_TOLERANCE
    arm_groups = expected_bones
    touched_sets = {}
    for side, p in plan.items():
        members = np.array(sorted(i for i, r in rows_before.items()
                                  if p["up"] in r or p["lo"] in r), dtype=np.int64)
        idx, arc, perp = p["cl"].locate(co[members])
        mask = ((arc >= p["prox_arc"]) & (arc <= p["distal_arc"])
                & (perp <= PERP_RADII * p["cl"].eqr[idx]))
        touched_sets[side] = set(int(v) for v in members[mask])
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
    unchanged["rows_not_summing_to_one"] = sums_bad
    if unchanged["vertex_rows_changed_outside_mask"]:
        report["refusals"].append(
            "%d arm-group rows changed outside the mask"
            % unchanged["vertex_rows_changed_outside_mask"])
    if unchanged["protected_group_rows_changed"]:
        report["refusals"].append(
            "%d rows of a protected group changed"
            % unchanged["protected_group_rows_changed"])
    if sums_bad:
        report["refusals"].append(
            "%d rows stopped summing to one" % sums_bad)
    report["unchanged"] = unchanged
    # JOINT PROVENANCE, for `factory.qa.armgates.count_generic_joints`.
    # Only the two joints this stage placed from a hashed source landmark
    # are `source_measured`. The shoulder, upper-arm and hand joints were
    # NOT measured here: they are inherited from the subject, whose own
    # record is silent about them, and silence is recorded as silence
    # rather than promoted to a claim. Gate 3 will read them as generic
    # until a stage measures them.
    report["joint_provenance"] = {
        p["lo"]: "source_measured" for p in plan.values()}
    report["joint_provenance_inherited_unmeasured"] = sorted(
        {p[k] for p in plan.values() for k in ("up", "hd")}
        | {"%sShoulder" % side for side in plan})
    report["approves"] = ("NOTHING. It places two joints where the source "
                          "measures them and re-splits the arm mass along "
                          "the source's own axis; the deformation is "
                          "measured by arm_deformation_board on this output "
                          "against the worn candidate's cameras, and "
                          "appearance is Gary's.")

    if report["refusals"]:
        (out_dir).mkdir(parents=True, exist_ok=True)
        (out_dir / "arm_joint_correction.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
            encoding="utf-8", newline="\n")
        _refuse("; ".join(report["refusals"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA,
               "subject": report["subject"],
               "subject_sha256": report["subject_sha256"],
               "parameters": report["parameters"],
               "sides": {s: {"elbow": v["elbow"], "chain": v["chain"]}
                         for s, v in report["sides"].items()},
               "joint_provenance": report["joint_provenance"],
               "joint_provenance_inherited_unmeasured": report["joint_provenance_inherited_unmeasured"],
               "unchanged": unchanged}))
    (out_dir / "arm_joint_correction.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE,
        encoding="utf-8", newline="\n")
    print(json.dumps({s: {"elbow": v["elbow"], "chain": v["chain"],
                          "band": v["band"], "weights": v["weights"]}
                      for s, v in report["sides"].items()},
                     indent=2, sort_keys=True, default=float))
    print(json.dumps({"unchanged": unchanged, "output": report["output"]},
                     indent=2, sort_keys=True, default=float))
    print("<<<ARM_JOINT_CORRECTION_OK>>>")


if __name__ == "__main__":
    main()
