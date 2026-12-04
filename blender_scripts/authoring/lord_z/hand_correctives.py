# -*- coding: utf-8 -*-
"""CORRECTIVE SHAPES for the declared hand and wrist envelopes (Gary 2026-09-22,
HANDS REFUSED_V1: "every corrective shape used must be exported, driven and
verified in Unity -- not merely work inside Blender").

WHAT THE CROSSINGS ACTUALLY ARE, measured on the corrected candidate before a
single vertex was moved (probe 2026-09-22, recorded in the receipt): at the
lineage's DECLARED full curl -- 195 degrees across three joints, the figure
`factory/motion/hand.py:537` states -- there are ZERO digit-into-digit
crossings on either hand. Every crossing is one of three kinds:
  * a fingertip pressing INTO THE PALM at a full fist (the deepest class),
  * a digit creasing INTO ITSELF, which the same source calls what linear
    blend skinning does to a CORRECT surface at that angle,
  * the PALM creasing into itself at full wrist flexion.
So the finger-gap sculpt found nothing to open (rest gaps are 8.4-14.5 mm) and
this stage corrects what is there instead: the interpenetration itself.

HOW A CORRECTION IS MADE, per declared pose:
  1. evaluate the posed surface;
  2. find every vertex that lies INSIDE the surface it collides with (a ray
     along its own normal crosses an odd number of faces of the other part);
  3. push it out along the collided surface's normal to POST_CLEARANCE_M,
     smoothed over its k-ring so the correction is a surface, not a dent;
  4. back-transform the posed displacement into REST space through the inverse
     of that vertex's own linear-blend matrix, which is what a shape key is;
  5. store it as a shape key named for the pose, and PROVE it: re-evaluate the
     pose with the key at 1.0 and re-count crossings by class.
Rest is never changed (every key is 0.0 at rest, asserted). The driver is
declared for Unity in the receipt and carried into the manifest by the export
stage; a shape that is not exported and driven is not a correction, so the
receipt records the exact blendshape names the FBX must carry.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

# THIS MODULE'S OWN LEASE ASSERTION (the writer census reads this import).
from factory.supervisor.lease import assert_inherited_transaction

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common
from blender_scripts.authoring.lord_z import rig_correct_hands as RCH
from factory.motion.topology import DISTAL_FRACTION

RECEIPT_SCHEMA = "af-lord-z-hand-correctives/1"
INSTRUMENT = "hand_correctives"
INSTRUMENT_VERSION = "1"
ARMATURE_NAME = "Beeruz_Armature"
POST_CLEARANCE_M = 0.0015
SMOOTH_RINGS = 2
MAX_PUSH_M = 0.020
#: depenetration rounds; each one re-measures the crossings it has left
DEPEN_ROUNDS = 12
#: PALM ACCOMMODATION (Gary's round-2 ruling, item 1). At a full 195-degree
#: curl the fingers occupy the palm's VOLUME, and a local push cannot remove a
#: volume conflict: run 114042Z oscillated 39/29/30/27/27/25/30/32/32/30/30/36
#: over its twelve rounds and ended worse than it started. So the palm is
#: recessed ONCE, as a field, out of the posed finger capsules -- each phalanx
#: is a segment carrying its own digit's measured shaft radius -- and the
#: depenetration that follows has only the residual to clear.
PALM_CLEARANCE_M = 0.0015
#: the recession is DILATED into a skirt (max of itself and its smoothed self)
#: so the palm recedes over a wide area instead of denting at the contact.
ACCOM_DILATE_ROUNDS = 12
#: never take more than this share of the palm's own measured local thickness,
#: measured by raycast to the dorsal shell: a recession that eats the whole
#: hand is not an accommodation.
ACCOM_THICKNESS_FRACTION = 0.5
MAX_ACCOM_M = 0.012
AXIS_INDEX = {"X": 0, "Y": 1, "Z": 2}
#: the DECLARED envelopes. The full curl is 195 degrees across three joints --
#: `factory/motion/hand.py:537`, this lineage's own figure -- not a number chosen here.
DECLARED = {
    "LZ_Corrective_Fist": {"rot": {f"{s}{d}{g}": ("X", -65.0) for s in ("Left", "Right") for d in ("Index", "Middle", "Ring", "Little") for g in ("Proximal", "Intermediate", "Distal")},
                           "accommodate": True,
                           "driver": {"kind": "gesture", "parameter": "GestureLeftWeight/GestureRightWeight on Fist", "why": "VRChat drives a full fist from the hand gesture; the corrective rides its weight"}},
    "LZ_Corrective_Curl": {"rot": {f"{s}{d}{g}": ("X", -45.0) for s in ("Left", "Right") for d in ("Index", "Middle") for g in ("Proximal", "Intermediate", "Distal")},
                           "accommodate": True,
                           "driver": {"kind": "gesture", "parameter": "GestureLeftWeight/GestureRightWeight on HandGun/Point", "why": "a partial curl; the same weight at a lower threshold"}},
    "LZ_Corrective_ThumbOpp": {"rot": {f"{s}ThumbProximal": ("Z", 35.0) for s in ("Left", "Right")} | {f"{s}ThumbIntermediate": ("X", -30.0) for s in ("Left", "Right")} | {f"{s}ThumbDistal": ("X", -25.0) for s in ("Left", "Right")},
                               "driver": {"kind": "gesture", "parameter": "GestureLeft/Right on ThumbsUp..Victory", "why": "thumb opposition rides the gesture that produces it"}},
    "LZ_Corrective_WristFlex": {"rot": {"LeftHand": ("Z", 55.0), "RightHand": ("Z", -55.0)},
                                "driver": {"kind": "contact", "parameter": "proximity of {Side}WristContactU to {Side}WristContactL", "why": "wrist flexion has no avatar parameter; the elbow correctives on this lineage are driven the same way (manifest rig.correctives)"}},
}


def _coords(me):
    n = len(me.vertices); co = np.empty(n * 3); me.vertices.foreach_get("co", co); return co.reshape(-1, 3)


def _apply(rig, rot):
    import bpy
    for b in rig.pose.bones:
        b.rotation_mode = "XYZ"; b.rotation_euler = (0.0, 0.0, 0.0); b.location = (0.0, 0.0, 0.0); b.scale = (1.0, 1.0, 1.0)
    for name, (axis, deg) in rot.items():
        b = rig.pose.bones.get(name)
        if b is None:
            continue
        e = list(b.rotation_euler); e[AXIS_INDEX[axis]] = math.radians(deg); b.rotation_euler = e
    bpy.context.view_layer.update()


def _posed(obj):
    import bpy
    dg = bpy.context.evaluated_depsgraph_get(); ev = obj.evaluated_get(dg); me = ev.to_mesh()
    co = _coords(me); m = np.array(ev.matrix_world); pts = co @ m[:3, :3].T + m[:3, 3]
    me.calc_loop_triangles(); tris = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    ev.to_mesh_clear()
    return pts, tris


def _crossings(pts, tris, mask=None):
    from mathutils.bvhtree import BVHTree
    idx = np.nonzero(mask)[0] if mask is not None else np.arange(len(tris))
    sub = tris[idx]
    verts = np.unique(sub); remap = {int(v): i for i, v in enumerate(verts)}
    tree = BVHTree.FromPolygons([tuple(pts[v]) for v in verts], [[remap[int(x)] for x in t] for t in sub], all_triangles=True)
    return {(int(idx[a]), int(idx[b])) for a, b in tree.overlap(tree) if a < b and not (set(sub[a]) & set(sub[b]))}


def _classify(pairs, tris, label):
    out = {}
    for a, b in pairs:
        parts = sorted({label.get(int(v), "other") for v in tris[a]} | {label.get(int(v), "other") for v in tris[b]})
        real = sorted(set(parts) - {"other"})
        k = "outside the hands" if not real else ("within " + real[0] if len(real) == 1 else " + ".join(real))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _bone_matrices(rig, cand, group_names):
    """The linear-blend matrix per bone for the CURRENT pose, in the mesh's space."""
    M = {}
    obj_inv = np.linalg.inv(np.array(cand.matrix_world))
    for name in group_names:
        pb = rig.pose.bones.get(name); b = rig.data.bones.get(name)
        if pb is None or b is None:
            continue
        m = np.array(rig.matrix_world) @ np.array(pb.matrix) @ np.linalg.inv(np.array(b.matrix_local))
        M[name] = obj_inv @ m
    return M


def _vertex_normals(pts, tris):
    N = np.zeros_like(pts)
    v0, v1, v2 = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for k in range(3):
        np.add.at(N, tris[:, k], fn)
    ln = np.linalg.norm(N, axis=1); ln[ln < 1e-12] = 1.0
    return N / ln[:, None]


def _segment_distance(P, a, b):
    """Distance from each row of P to the segment ab, and the closest points."""
    ab = b - a; L2 = float(ab @ ab)
    t = np.clip(((P - a) @ ab) / max(L2, 1e-12), 0.0, 1.0)
    Q = a + t[:, None] * ab
    return np.linalg.norm(P - Q, axis=1), Q


def _posed_capsules(rig, side, named, moving):
    """Each posed phalanx of a MOVING digit as a segment plus that digit's own
    measured shaft radius. The radius is `segment_hand`'s `shaft_median_r` --
    the digit's own median, never a number chosen here."""
    caps = []
    for dg, d in (named or {}).items():
        if (side + ":" + dg) not in moving:
            continue
        r = float(d.get("shaft_median_r") or 0.0)
        if r <= 0.0:
            continue
        for sg in ("Proximal", "Intermediate", "Distal"):
            pb = rig.pose.bones.get(f"{side}{dg}{sg}")
            if pb is None:
                continue
            caps.append({"bone": f"{side}{dg}{sg}", "digit": dg, "radius_m": r,
                         "head": np.array(rig.matrix_world @ pb.head, dtype=np.float64),
                         "tail": np.array(rig.matrix_world @ pb.tail, dtype=np.float64)})
    return caps


def _local_thickness(pts, normals, tris, mask, rows):
    """How much palm there is to give: the distance from each palm vertex,
    along its own INWARD normal, to the far side of the hand shell."""
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    idx = np.nonzero(mask)[0]
    sub_t = tris[idx]
    verts = np.unique(sub_t); remap = {int(v): i for i, v in enumerate(verts)}
    tree = BVHTree.FromPolygons([tuple(pts[v]) for v in verts],
                                [[remap[int(x)] for x in t] for t in sub_t], all_triangles=True)
    out = {}
    for v in rows:
        d = -normals[v]
        hit = tree.ray_cast(Vector(tuple(pts[v] + d * 1e-4)), Vector(tuple(d)))
        out[int(v)] = float(hit[3]) if hit and hit[3] is not None else float("inf")
    return out


def _accommodate_palm(pts, tris, hand_mask, nbr, palm_rows, caps, report):
    """The palm recedes out of the posed finger capsules -- once, as a field.

    Returns a posed-space displacement for the palm rows only. The depth is
    what each capsule demands (its radius plus clearance, less the distance
    already there), dilated into a smooth skirt so the surface recedes rather
    than dents, then capped by the palm's own measured local thickness.
    """
    n = len(pts)
    disp = np.zeros((n, 3))
    if not caps or not palm_rows:
        report["skipped"] = "no capsules or no palm rows"
        return disp
    rows = np.array(sorted(palm_rows), dtype=np.int64)
    P = pts[rows]
    depth = np.zeros(len(rows))
    per_digit = {}
    for c in caps:
        d, _Q = _segment_distance(P, c["head"], c["tail"])
        need = (c["radius_m"] + PALM_CLEARANCE_M) - d
        hit = need > 0.0
        if hit.any():
            per_digit[c["digit"]] = per_digit.get(c["digit"], 0) + int(hit.sum())
            depth = np.maximum(depth, np.where(hit, need, 0.0))
    raw_max = float(depth.max()) if len(depth) else 0.0
    raw_hits = int((depth > 0).sum())
    if raw_hits == 0:
        report.update({"palm_rows": len(rows), "vertices_inside_a_capsule": 0,
                       "note": "no palm vertex lies inside a posed finger capsule"})
        return disp
    # DILATE into a skirt: max of itself and its smoothed self, so the depth
    # that is actually required is never reduced and the surround follows.
    pos = {int(v): i for i, v in enumerate(rows)}
    base = depth.copy()
    for _ in range(ACCOM_DILATE_ROUNDS):
        sm = depth.copy()
        for i, v in enumerate(rows):
            ns = [pos[w] for w in nbr[int(v)] if w in pos]
            if ns:
                sm[i] = 0.5 * depth[i] + 0.5 * float(np.mean(depth[ns]))
        depth = np.maximum(base, sm)
    normals = _vertex_normals(pts, tris)
    thick = _local_thickness(pts, normals, tris, hand_mask, rows)
    capped = 0
    for i, v in enumerate(rows):
        lim = min(MAX_ACCOM_M, ACCOM_THICKNESS_FRACTION * thick.get(int(v), float("inf")))
        if depth[i] > lim:
            depth[i] = lim; capped += 1
    disp[rows] = -normals[rows] * depth[:, None]
    report.update({
        "palm_rows": int(len(rows)), "vertices_inside_a_capsule": raw_hits,
        "vertices_inside_by_digit": dict(sorted(per_digit.items())),
        "required_depth_max_mm": round(raw_max * 1000, 3),
        "after_dilation_vertices_moved": int((depth > 1e-9).sum()),
        "applied_depth_max_mm": round(float(depth.max()) * 1000, 3),
        "capped_by_local_thickness": capped,
        "thickness_fraction": ACCOM_THICKNESS_FRACTION, "dilate_rounds": ACCOM_DILATE_ROUNDS,
        "clearance_mm": PALM_CLEARANCE_M * 1000,
        "capsules": [{"bone": c["bone"], "radius_mm": round(c["radius_m"] * 1000, 2)} for c in caps],
    })
    return disp


def _inverted_faces(before_pts, after_pts, tris, mask):
    """Faces whose normal reversed between two posed states -- a fold, not a recession."""
    idx = np.nonzero(mask)[0]
    t = tris[idx]
    def fn(p):
        return np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    a, b = fn(before_pts), fn(after_pts)
    la, lb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    ok = (la > 1e-14) & (lb > 1e-14)
    dot = np.einsum("ij,ij->i", a[ok], b[ok]) / (la[ok] * lb[ok])
    return int((dot < 0).sum())


def _breakthrough(pts, tris, pairs, label, side):
    """Has a fingertip come out through the EXTERIOR of the palm?

    MEASURED AT AN ACTUAL CROSSING, which is the correction. The first
    version asked, for every digit vertex, which point of the palm shell was
    nearest and which side of it the vertex lay on. For a finger that is
    nowhere near the palm the nearest palm point is a RIM point whose normal
    faces outward, so almost every digit vertex read as "outside": it
    reported 268 Left vertices and an identical worst of 52.608 mm at
    ThumbOpp, WristFlex and Curl alike -- three poses, one of which does not
    move the fingers at all. An identical number at unrelated poses is the
    instrument talking, not the hand.

    A breakthrough is a LOCAL event: a digit face that has crossed a palm
    face and come out on the palm's outward side. So only crossing pairs are
    examined, and the sign is taken against that palm face's own normal.
    """
    worst, count, examples = 0.0, 0, []
    for fa, fb in pairs:
        la = sorted({label.get(int(v), "other") for v in tris[fa]})
        lb = sorted({label.get(int(v), "other") for v in tris[fb]})
        def is_digit(ls):
            return [x for x in ls if x.startswith(side + ":") and not x.endswith(":palm")]
        def is_palm(ls):
            return (side + ":palm") in ls
        if is_digit(la) and is_palm(lb):
            df, pf = fa, fb
        elif is_digit(lb) and is_palm(la):
            df, pf = fb, fa
        else:
            continue
        pv = pts[tris[pf]]
        nrm = np.cross(pv[1] - pv[0], pv[2] - pv[0])
        ln = float(np.linalg.norm(nrm))
        if ln < 1e-14:
            continue
        nrm = nrm / ln
        signed = float((pts[tris[df]].mean(axis=0) - pv.mean(axis=0)) @ nrm)
        if signed > 0.0:
            count += 1
            if signed > worst:
                worst = signed
            if len(examples) < 6:
                examples.append({"digit_face": int(df), "palm_face": int(pf), "protrusion_mm": round(signed * 1000, 3)})
    return {"measured": True, "crossing_pairs_where_the_digit_is_outside_the_palm": count,
            "worst_protrusion_mm": round(worst * 1000, 3), "examples": examples,
            "rule": "measured only at a digit/palm crossing, against that palm face's own normal"}


def run_correctives(job: dict) -> dict:
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from blender_scripts.authoring import stage_report
    from factory.qa import writerprovenance

    owner = assert_inherited_transaction("lord_z hand_correctives")
    started = time.time(); operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]); boards_dir = out_dir / "boards"; boards_dir.mkdir(parents=True, exist_ok=True)
    problems, timeline = [], []
    def mark(what): timeline.append({"t_s": round(time.time() - started, 1), "step": what})
    subject = Path(job["subject"]["path"]); subject_sha, subject_bytes = common.sha256_file(subject)
    if job["subject"].get("sha256") and job["subject"]["sha256"] != subject_sha:
        raise common.JobError("the subject is not the named candidate")

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    rig = bpy.data.objects[ARMATURE_NAME]; cand = bpy.data.objects["af_candidate"]
    me = cand.data; n = len(me.vertices)
    rest = _coords(me)
    group_names = [b.name for b in rig.data.bones]
    W = RCH._weights_matrix(cand, group_names)
    ne = len(me.edges); ev = np.empty(ne * 2, dtype=np.int64); me.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    nbr = [[] for _ in range(n)]
    for a, b in ev:
        nbr[a].append(int(b)); nbr[b].append(int(a))
    # part labels, for classifying and for scoping
    Wm = np.array(cand.matrix_world); co_w = rest @ Wm[:3, :3].T + Wm[:3, 3]
    elen = np.linalg.norm(co_w[ev[:, 0]] - co_w[ev[:, 1]], axis=1)
    adj = [[] for _ in range(n)]
    for (a, b), L in zip(ev, elen):
        adj[a].append((b, L)); adj[b].append((a, L))
    A = np.array(rig.matrix_world)
    coord_hash_before = hashlib.sha256(np.round(rest, 7).tobytes()).hexdigest()
    W_before = W.copy()
    label = {}; hand_rows = set(); digit_named = {}; vertex_fraction = {}
    for side, sgn in (("Left", 1.0), ("Right", -1.0)):
        b = rig.data.bones[side + "Hand"]
        hh = np.array(b.head_local) @ A[:3, :3].T + A[:3, 3]; ht = np.array(b.tail_local) @ A[:3, :3].T + A[:3, 3]
        ax = (ht - hh) / np.linalg.norm(ht - hh); t = (co_w - hh) @ ax
        region = np.nonzero((t > -0.03) & (sgn * co_w[:, 0] > 0.45))[0]
        wrist = [int(v) for v in region if 0.0 < t[v] < 0.008]
        _rec, digits, geo = RCH.segment_hand(co_w, adj, np.array([v for v in region if t[v] > 0.0]), wrist)
        named = RCH.name_digits(digits, adj, np.array([v for v in region if t[v] > 0.0]))
        digit_named[side] = named
        # THE GATE'S OWN CUT. `topology.DISTAL_FRACTION` excludes crossings
        # below the crotch, where the digits are joined by construction. The
        # fraction is taken along each digit's OWN geodesic, root to tip --
        # the same geodesic the web cut used, not a re-derivation.
        if named:
            for dg, d in named.items():
                lo = float(d.get("root_g") or 0.0); hi = float(d.get("g_tip") or 0.0)
                span = max(hi - lo, 1e-9)
                for v in d["vertices"]:
                    vertex_fraction[int(v)] = float(np.clip((geo.get(int(v), lo) - lo) / span, 0.0, 1.0))
        for v in region:
            label[int(v)] = side + ":palm"; hand_rows.add(int(v))
        if named:
            for k, d in named.items():
                for v in d["vertices"]:
                    label[int(v)] = side + ":" + k
    me.calc_loop_triangles()
    tris0 = np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles], dtype=np.int64)
    hand_mask = np.array([any(int(v) in hand_rows for v in t) for t in tris0])
    _apply(rig, {})
    rest_pts, tris = _posed(cand)
    rest_cross = _crossings(rest_pts, tris, hand_mask)
    mark("rest hand crossings %d; hand faces %d" % (len(rest_cross), int(hand_mask.sum())))

    if me.shape_keys is None:
        cand.shape_key_add(name="Basis", from_mix=False)
    results = {}
    for key_name, spec in DECLARED.items():
        _apply(rig, spec["rot"])
        pts, _t = _posed(cand)
        before = _crossings(pts, tris, hand_mask) - rest_cross
        cls_before = _classify(before, tris, label)
        if not before:
            results[key_name] = {"declared": {k: list(v) for k, v in spec["rot"].items()}, "crossings_before": 0, "classes_before": {}, "shape_key": None, "note": "nothing to correct"}
            continue
        # DEPENETRATION, pair by pair and iterated: for each crossing pair the two faces
        # are separated along the OTHER face's own normal until every vertex clears its
        # plane by POST_CLEARANCE_M. Run 1030xxZ pushed along the nearest point of a set
        # that included the vertex's own faces, so it moved 1.3 mm of noise and the count
        # rose. The face that is pushed is the one whose part MOVES in this pose: a
        # fingertip is pushed out of the palm, the palm is not dented inward.
        def part_of(face):
            labs = {label.get(int(v), "other") for v in tris[face]}
            return sorted(labs)[0]
        moving = set()
        for bone in spec["rot"]:
            for side_ in ("Left", "Right"):
                if bone.startswith(side_):
                    rest_name = bone[len(side_):]
                    for dg in ("Thumb", "Index", "Middle", "Ring", "Little"):
                        if rest_name.startswith(dg):
                            moving.add(side_ + ":" + dg)
                    if rest_name == "Hand":
                        moving.add(side_ + ":palm")
        # ---- PALM ACCOMMODATION (authorised 2026-09-22, item 1) ----------------
        # The palm gives way to the fingers while the pose is active. This runs
        # ONCE, before any depenetration, because the conflict is a volume and
        # an iterated local push cannot remove a volume.
        accom = np.zeros((n, 3)); accom_report = {}
        if spec.get("accommodate"):
            for side_ in ("Left", "Right"):
                palm_rows_side = [v for v, lab in label.items() if lab == side_ + ":palm"]
                caps = _posed_capsules(rig, side_, digit_named.get(side_), moving)
                rep = {}
                accom = accom + _accommodate_palm(pts, tris, hand_mask, nbr, palm_rows_side, caps, rep)
                accom_report[side_] = rep
            accom_inverted = _inverted_faces(pts, pts + accom, tris, hand_mask)
            if accom_inverted:
                problems.append("%s: palm accommodation inverted %d hand faces" % (key_name, accom_inverted))
            accom_report["inverted_faces"] = accom_inverted
            accom_report["crossings_after_accommodation"] = len(_crossings(pts + accom, tris, hand_mask) - rest_cross)

        push = accom.copy()
        cur = pts + accom
        rounds = []
        for it in range(DEPEN_ROUNDS):
            pairs_now = _crossings(cur, tris, hand_mask) - rest_cross
            if not pairs_now:
                rounds.append(0); break
            rounds.append(len(pairs_now))
            step = np.zeros((n, 3)); count = np.zeros(n)
            for fa, fb in pairs_now:
                for src, dst in ((fa, fb), (fb, fa)):
                    pa = part_of(src); pb_ = part_of(dst)
                    # push the moving part out of the other; when both move, push both halves
                    if pa == "other" or pb_ == "other":
                        continue
                    # ONE-SIDED AND MONOTONE: only the part that MOVES in this pose is pushed.
                    # Letting both yield half each made the two surfaces chase each other --
                    # 18 rounds oscillated 255/258/238/.../216 and ended worse than 6 one-sided
                    # rounds (255 -> 182). Measured, not assumed.
                    if pa not in moving and pb_ in moving:
                        continue
                    va = cur[tris[src]]; vb = cur[tris[dst]]
                    nb = np.cross(vb[1] - vb[0], vb[2] - vb[0]); ln = np.linalg.norm(nb)
                    if ln < 1e-12:
                        continue
                    nb = nb / ln; cb = vb.mean(axis=0)
                    sign = 1.0 if float((va.mean(axis=0) - cb) @ nb) >= 0 else -1.0
                    share = 1.0 if pb_ not in moving else 0.5
                    for vi in tris[src]:
                        d = float((cur[vi] - cb) @ nb) * sign
                        if d < POST_CLEARANCE_M:
                            step[vi] += nb * sign * (POST_CLEARANCE_M - d) * share; count[vi] += 1
            nz = count > 0
            step[nz] /= count[nz, None]
            # smooth the step over the neighbourhood so it is a surface, not a dent
            for _ in range(SMOOTH_RINGS):
                acc = step.copy()
                for v in np.nonzero(nz)[0]:
                    ns = nbr[int(v)]
                    if ns:
                        acc[v] = 0.5 * step[v] + 0.5 * step[ns].mean(axis=0)
                step = acc
            cur = cur + step; push = push + step
        big = np.linalg.norm(push, axis=1) > MAX_PUSH_M
        push[big] = push[big] / np.linalg.norm(push[big], axis=1)[:, None] * MAX_PUSH_M
        moved = int((np.linalg.norm(push, axis=1) > 1e-9).sum())
        involved = [int(v) for v in np.nonzero(np.linalg.norm(push, axis=1) > 1e-9)[0]]
        # back-transform the posed push into rest space through each vertex's own LBS matrix
        M = _bone_matrices(rig, cand, group_names)
        delta_rest = np.zeros((n, 3))
        for v in np.nonzero(np.linalg.norm(push, axis=1) > 1e-9)[0]:
            acc = np.zeros((4, 4))
            for j, gname in enumerate(group_names):
                w = W[v, j]
                if w > 0 and gname in M:
                    acc += w * M[gname]
            if abs(np.linalg.det(acc[:3, :3])) < 1e-12:
                continue
            delta_rest[v] = np.linalg.inv(acc[:3, :3]) @ push[v]
        # CLAMPED TO THE HAND SCOPE BY CONSTRUCTION. Gary: "everything outside
        # the hand scope remains frozen". Detecting a leak afterwards is not
        # the same as being unable to leak: WristFlex moved five vertices
        # outside it on the first accommodation run.
        outside_rows = np.array([v for v in range(n) if v not in hand_rows], dtype=np.int64)
        if len(outside_rows):
            delta_rest[outside_rows] = 0.0
        key = cand.shape_key_add(name=key_name, from_mix=False)
        for v in np.nonzero(np.linalg.norm(delta_rest, axis=1) > 1e-9)[0]:
            key.data[int(v)].co = tuple(rest[v] + delta_rest[v])
        key.value = 1.0
        bpy.context.view_layer.update()
        pts2, _t2 = _posed(cand)
        after = _crossings(pts2, tris, hand_mask) - rest_cross
        breakthrough = {side_: _breakthrough(pts2, tris, after, label, side_) for side_ in ("Left", "Right")}
        inverted_after = _inverted_faces(pts, pts2, tris, hand_mask)
        key.value = 0.0
        bpy.context.view_layer.update()
        # rest must be untouched with the key off
        _apply(rig, {})
        rp, _ = _posed(cand)
        rest_ok = bool(np.allclose(rp, rest_pts, atol=1e-6))
        def cross_digit(pairs):
            """(mixed, distal) -- `cross_digit_self_intersections` and the fact
            the gate reads, `distal_cross_digit_self_intersections`. Mirrors
            `factory/motion/topology.py:620-681`: mixed = both faces owned by
            digits and the owner sets differ; distal = mixed AND every corner
            of BOTH faces sits at or above DISTAL_FRACTION of its own digit."""
            mixed = distal = 0
            for fa, fb in pairs:
                la = {label.get(int(v), "other") for v in tris[fa]}; lb = {label.get(int(v), "other") for v in tris[fb]}
                da = {x for x in la if ":" in x and not x.endswith(":palm")}; db = {x for x in lb if ":" in x and not x.endswith(":palm")}
                if not (da and db and da != db):
                    continue
                mixed += 1
                corners = list(tris[fa]) + list(tris[fb])
                if all(vertex_fraction.get(int(v), -1.0) >= DISTAL_FRACTION for v in corners):
                    distal += 1
            return mixed, distal
        cd_before, cdd_before = cross_digit(before)
        cd_after, cdd_after = cross_digit(after)
        if cdd_after:
            problems.append("%s leaves %d DISTAL digit-into-digit crossings; the gate fact "
                            "(distal_cross_digit_self_intersections) is zero" % (key_name, cdd_after))
        results[key_name] = {"declared": {k: list(v) for k, v in spec["rot"].items()}, "driver": spec["driver"],
                             "cross_digit": {"mixed_before": cd_before, "mixed_after": cd_after,
                                             "distal_before": cdd_before, "distal_after": cdd_after,
                                             "distal_fraction": DISTAL_FRACTION,
                                             "gate": "no_digit_interpenetration reads distal_cross_digit_self_intersections == 0 "
                                                     "(factory/motion/gates.py:738); the mixed count is the wider figure and is reported, not gated"},
                             "crossings_before": len(before), "classes_before": cls_before,
                             "crossings_after": len(after), "classes_after": _classify(after, tris, label),
                             "palm_accommodation": accom_report or {"declared": False},
                             "breakthrough_through_the_exterior_palm": breakthrough,
                             "inverted_hand_faces_at_the_pose": inverted_after,
                             "vertices_pushed": moved, "max_push_mm": round(float(np.linalg.norm(push, axis=1).max()) * 1000, 2), "depenetration_rounds": rounds, "moving_parts": sorted(moving),
                             "max_rest_delta_mm": round(float(np.linalg.norm(delta_rest, axis=1).max()) * 1000, 2),
                             "shape_key": key_name, "rest_unchanged_with_key_off": rest_ok}
        if not rest_ok:
            problems.append("%s changes the rest pose with its key at 0" % key_name)
        if inverted_after:
            problems.append("%s inverts %d hand faces at its own pose" % (key_name, inverted_after))
        for side_, bt in breakthrough.items():
            if bt.get("crossing_pairs_where_the_digit_is_outside_the_palm"):
                problems.append("%s: %d %s digit/palm crossings put the digit OUTSIDE the palm (worst %.3f mm)"
                                % (key_name, bt["crossing_pairs_where_the_digit_is_outside_the_palm"], side_, bt["worst_protrusion_mm"]))
        mark("%s: %d -> %d crossings, %d vertices pushed" % (key_name, len(before), len(after), moved))

    # ---- boards: palm and back at each declared pose, key on ----
    # MATCHED CLAY **AND** TEXTURED: Gary's round-2 acceptance names both, and
    # each reveals what the other hides -- clay shows form, textured shows the
    # material the form is wearing.
    boards = {}
    for treatment in ("clay", "textured"):
        render_common.configure_scene(treatment=treatment, resolution=render_common.BOARD_RESOLUTION)
        render_common.colour_management(bpy.context.scene)
        for side, sgn in (("Left", 1.0), ("Right", -1.0)):
            rows = [v for v, lab in label.items() if lab.startswith(side)]
            aim = co_w[rows].mean(axis=0)
            for key_name, spec in list(DECLARED.items()) + [("rest", {"rot": {}})]:
                _apply(rig, spec["rot"] if isinstance(spec, dict) else {})
                k = me.shape_keys.key_blocks.get(key_name) if me.shape_keys else None
                if k is not None:
                    k.value = 1.0
                bpy.context.view_layer.update()
                for view, d in (("palm", (0.0, 0.0, -1.0)), ("back", (0.0, 0.0, 1.0)), ("side", (sgn, -0.4, 0.1))):
                    eye = np.asarray(d, dtype=np.float64); eye /= np.linalg.norm(eye)
                    spec_cam = {"position_m": (aim + eye * 0.25).tolist(), "look_at_m": aim.tolist(), "focal_mm": 85.0}
                    cam = render_common.place_camera("af-hc-%s-%s-%s-%s" % (treatment, side, key_name, view), spec_cam)
                    bpy.context.view_layer.update()
                    image = boards_dir / f"corrective-{key_name}-{side}-{view}-{treatment}.png"
                    boards[f"{key_name}|{side}|{view}|{treatment}"] = {"path": str(image), "treatment": treatment,
                        "block": render_common.render_to(image, cam, treatment=treatment, allow_list=[cand.name], subject="candidate", tile="whole-character", subject_of={cand.name: "candidate"})}
                if k is not None:
                    k.value = 0.0
    _apply(rig, {})
    boards["lighting"] = render_common.lighting_block(bpy.context.scene)

    # ---- FREEZE PROOF ------------------------------------------------------
    # Gary: "everything outside the hand scope remains frozen" and "rest
    # geometry at weight 0 must remain byte/coordinate-identical". This stage
    # never proved either; it does now.
    rest_after = _coords(me)
    coord_hash_after = hashlib.sha256(np.round(rest_after, 7).tobytes()).hexdigest()
    W_after = RCH._weights_matrix(cand, group_names)
    outside = np.array(sorted(set(range(n)) - hand_rows), dtype=np.int64)
    weights_same = bool(W_after.shape == W_before.shape and np.allclose(W_after, W_before, atol=1e-9))
    key_leak = {}
    if me.shape_keys:
        basis = np.array([list(v.co) for v in me.shape_keys.key_blocks["Basis"].data])
        for kb in me.shape_keys.key_blocks:
            if kb.name == "Basis":
                continue
            kco = np.array([list(v.co) for v in kb.data])
            d = np.linalg.norm(kco - basis, axis=1)
            leaked = int((d[outside] > 1e-9).sum()) if len(outside) else 0
            key_leak[kb.name] = {"moved_vertices": int((d > 1e-9).sum()),
                                 "moved_outside_the_hand_scope": leaked,
                                 "max_delta_mm": round(float(d.max()) * 1000, 4) if len(d) else 0.0}
            if leaked:
                problems.append("%s moves %d vertices outside the hand scope" % (kb.name, leaked))
    freeze = {
        "base_coordinates_unchanged": coord_hash_before == coord_hash_after,
        "coord_sha256_before": coord_hash_before, "coord_sha256_after": coord_hash_after,
        "weights_unchanged": weights_same,
        "hand_scope_vertices": len(hand_rows), "outside_vertices": int(len(outside)),
        "per_key": key_leak,
        "rule": "a corrective adds shape keys only: base coordinates and every weight row stay identical, and no key may move a vertex outside the hand scope",
    }
    if not freeze["base_coordinates_unchanged"]:
        problems.append("the base coordinates changed")
    if not weights_same:
        problems.append("weights changed")

    blend = out_dir / "candidate.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=False, compress=True)
    verdict = "CORRECTIVES_AUTHORED_AWAITING_UNITY" if not problems else "CORRECTIVES_REFUSED"
    report_path = stage_report.write_stage_report(blend, "lord_z hand_correctives", extra={"operation_id": operation, "verdict": verdict})
    blend_sha, blend_bytes = common.sha256_file(blend)
    receipt = {
        "schema": RECEIPT_SCHEMA, "action": "hand-correctives", "instrument": INSTRUMENT, "instrument_version": INSTRUMENT_VERSION,
        "operation_id": operation, "avatar_id": job.get("avatar_id"), "lineage_id": job.get("lineage_id"), "blender_version": common.blender_version(),
        "transaction_owner_sha256": hashlib.sha256(owner.encode("utf-8")).hexdigest(), "writer_provenance": writerprovenance.survey(job["repo_root"]),
        "input": {"blend": str(subject), "sha256": subject_sha, "bytes": subject_bytes},
        "declared_envelope_source": "factory/motion/hand.py:537 -- a full curl is 195 degrees across three joints on this lineage",
        "policy": {"post_clearance_m": POST_CLEARANCE_M, "smooth_rings": SMOOTH_RINGS, "max_push_m": MAX_PUSH_M, "depenetration_rounds": DEPEN_ROUNDS,
                   "palm_accommodation": {"clearance_m": PALM_CLEARANCE_M, "dilate_rounds": ACCOM_DILATE_ROUNDS,
                                          "thickness_fraction": ACCOM_THICKNESS_FRACTION, "max_accommodation_m": MAX_ACCOM_M,
                                          "radius_source": "segment_hand shaft_median_r -- each digit's own median shaft radius"}},
        "freeze": freeze, "results": results, "shape_keys": [k for k in results if results[k].get("shape_key")],
        "unity": {"must_export_blendshapes": [k for k in results if results[k].get("shape_key")],
                  "drivers": {k: results[k].get("driver") for k in results if results[k].get("shape_key")},
                  "status": "DECLARED, NOT YET VERIFIED IN UNITY"},
        "boards": boards, "timeline": timeline, "problems": problems, "verdict": verdict,
        "output": {"blend": str(blend), "sha256": blend_sha, "bytes": blend_bytes, "stage_report": str(report_path), "object": "af_candidate", "armature": rig.name},
        "approves": "NOTHING.", "seconds": round(time.time() - started, 3), "wrote_blend": True, "mutated_sources": False,
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
