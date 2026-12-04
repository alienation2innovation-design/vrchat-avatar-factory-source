"""CLEAN THE CUFF AND ARMBAND RIMS: the garments' skirts and the hem ridges the body carries under them.

Gary (2026-09-15, after 4.1): "Clean the visibly jagged cuff and armband
apron edges without changing the approved arm anatomy."

WHAT THE JAGGED EDGE IS (measured here, 4.3.x, FINDINGS section 21).
Each garment is a separate object. Outside its cloth edge it carries a
three-row APRON (2.5.3: `apron_rings 3, ring_mm 8, apron_lift_mm 0.4`),
a skirt of copied skin lofted from the cloth down to the arm so no gap
shows. Under the garment the body is the 2.5.3 RECONSTRUCTION: the source
garment's own surface copied inward (`displacement p50 5 mm`, `vertices
clamped under the garment 1238`), rolled hem, buckle underside and gold
texture included. So beside every cloth edge the SKIN rises 2-3 mm over
~6 mm and drops again (the band's hem), with 8-10 mm bumps under the
buckle -- a ridge standing outside the cloth, gold-textured, cut into
10-15 mm triangles. The "jagged apron edge" in every close-up is that
ridge seen through the apron, and every apron vertex placed "over the
nearest skin" beside it lands on or inside it.

WHAT THIS STAGE DOES, per garment, in the garment's own cylindrical
frame (the PCA axis about which its radius is most nearly constant,
signed by the bone it sits on), against a BVH of the arm's own body
faces (mean arm-chain mass >= --arm-mass; on the inner upper arm the
nearest body surface is otherwise the chest):

  1. BODY HEM RIDGES FLATTENED. Within --hem-zone-mm of the cloth edge
     (-8 mm under it to +16 mm outside) the skin's radial profile at
     each angle is OPENED -- a running minimum then maximum over
     --hem-open-mm -- which removes any ridge narrower than twice that
     and keeps every broader shape; body vertices standing above the
     opened profile are lowered radially onto it (+--hem-keep-mm). A move
     above --hem-max-mm is refused as not-a-hem and counted; hand rows are
     never touched; the count and maximum are reported and carried by the
     custody chain. THIS MOVES BODY VERTICES: 369 of them on 4.1.0, at
     most 11.9 mm (the buckle-underside bumps), all inside the hem zones.
     It is the reconstruction's copy of the garment, not anatomy, but it
     changes the approved Basis by hash and is declared as such.
  2. THE SKIRT IS ONE STRIP, REMAPPED MONOTONICALLY. The BFS "rings" are
     not concentric rows on this triangulation, so moving rings to
     separate smooth curves turned faces over (4.3.12-4.3.16). Every
     skirt vertex (rings 0-2) keeps its own angle and its fraction t of
     the way from the cloth edge (ring 3, never moved) to the boundary;
     only the boundary's station profile is replaced -- its Hann-smoothed
     self over --smooth-deg, pushed outward where a radial ray walk from
     the cloth edge finds the skin stepping down by --step-mm (the
     requirement taken as a running maximum and smoothed, never below any
     vertex's own). A vertex at t lands at edge + t (foot - edge) in
     station and at lift edge_lift (1 - t) + --ring-lift-mm[0] t over its
     nearest skin point, never under --ring-lift-mm[1] except the foot
     itself, which sits --ring-lift-mm[0] above the skin: nothing
     crosses the skin, so no saw-tooth.
  3. ORNAMENT IS LEFT ALONE: around rim vertices standing more than
     --feature-lift-mm off the skin (the band's strap end where it
     crosses the edge; source geometry Gary has seen) the smoothing fades
     out over --feature-margin-deg. The buckle in the band's middle is
     not at the rim and protects nothing.
  4. POKE RELIEF: cloth corners are raised along the face normal where a
     body vertex still stands outside a cloth face, while the count falls;
     then, on the garments named by --apron-relief-objects, the apron's own
     corners re-seated along the skin normal (the foot rides 0.1 mm over
     its nearest skin point, and a wrinkled wrist rises between two feet).
  5. Every other garment vertex under --min-lift-mm is raised to it.

No triangle is added or removed; bones, weights and materials are proven
untouched; faces turned over by the stage are listed (boundary slivers
along the foot and skirt rows by the strap end -- the bands carried
43 / 63 inward-facing faces in the buckle before this stage) and refused
above --flips-allowed.

    python -m tools.lb_qa lord_z_garment_rims -- --subject <rigged.blend> --out <dir>
        [--smooth-deg 40] [--ring-lift-mm 0.1,0.4] [--min-lift-mm 0.8] [--nest-mm 0.5] [--apron-lift-max-mm 4] [--apron-relief-objects Beeruz_ArmCuff_Left,...]
        [--feature-lift-mm 8] [--feature-margin-deg 10] [--feature-rings 2]
        [--step-mm 1.5] [--foot-reach-mm 12] [--clearance-mm 2] [--ray-start-mm 15]
        [--hem-zone-mm -8,12] [--hem-open-mm 6] [--hem-max-mm 6] [--hem-keep-mm 1.0]
        [--arm-mass 0.5] [--flips-allowed 80] [--sliver-mm2 15] [--connectors <arm-connectors.json>] [--objects Beeruz_ArmCuff_Left,...]

It approves nothing; the matched rim close-ups and the boards are the measurement.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy                                               # noqa: E402
import numpy as np                                       # noqa: E402
from mathutils import Vector                             # noqa: E402
from mathutils.bvhtree import BVHTree                    # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import stage_report       # noqa: E402
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402

assert_inherited_transaction("lord_z_garment_rims")

from blender_scripts.authoring import lord_z_arm_joint_correction as joint  # noqa: E402
from blender_scripts.authoring import lord_z_shoulder_joint_correction as shoulder  # noqa: E402

SCHEMA = "af-garment-rims/2"
STAGE = "lord_z_garment_rims"
NEWLINE = chr(10)
#: which bone segment each garment sits on
SEGMENT = {"Beeruz_ArmCuff_Left": ("LeftLowerArm", "LeftHand"), "Beeruz_ArmCuff_Right": ("RightLowerArm", "RightHand"),
           "Beeruz_ArmBand_Left": ("LeftUpperArm", "LeftLowerArm"), "Beeruz_ArmBand_Right": ("RightUpperArm", "RightLowerArm")}
SMOOTHED_RINGS = 3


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


def boundary_loops(mesh):
    """Ordered vertex loops of the mesh's boundary edges."""
    edge_count = {}
    for p in mesh.polygons:
        for e in p.edge_keys:
            edge_count[e] = edge_count.get(e, 0) + 1
    boundary = [e for e, c in edge_count.items() if c == 1]
    adj = {}
    for a, b in boundary:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen, loops = set(), []
    for start in adj:
        if start in seen:
            continue
        loop, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nxt = [v for v in adj[cur] if v != prev and v not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(loop)
    return loops


def angular_distance(a, b):
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)


def circular_smooth(values, angles, width_rad, weights=None):
    """A Hann-weighted circular mean of `values` over an angular window."""
    n = len(values)
    out = np.empty(n)
    half = width_rad / 2.0
    for i in range(n):
        d = angular_distance(angles, angles[i])
        w = np.where(d <= half, 0.5 * (1.0 + np.cos(np.pi * d / half)), 0.0)
        if weights is not None:
            w = w * weights
        out[i] = float((w * values).sum() / w.sum()) if w.sum() > 0 else values[i]
    return out


def jaggedness_mm(s, theta, width_rad, scale_mm):
    return float(np.std(s - circular_smooth(s, theta, width_rad)) * scale_mm)


def main():
    a = _args()
    for k in ("subject", "out"):
        if not a.get(k):
            _refuse("--%s is required" % k)
    subject = Path(a["subject"]).resolve()
    out_dir = Path(a["out"]).resolve()
    blend_out = out_dir / "rigged.blend"
    if blend_out.exists():
        _refuse("%s already exists; a stage directory is written once" % blend_out)
    P = {"smooth_deg": float(a.get("smooth_deg", 40.0)),
         "ring_lift_mm": [float(x) for x in str(a.get("ring_lift_mm", "0.1,0.4")).split(",")],
         "min_lift_mm": float(a.get("min_lift_mm", 0.8)), "nest_mm": float(a.get("nest_mm", 0.5)),
         "feature_lift_mm": float(a.get("feature_lift_mm", 8.0)),
         "feature_margin_deg": float(a.get("feature_margin_deg", 10.0)), "feature_rings": int(a.get("feature_rings", 2)),
         "step_mm": float(a.get("step_mm", 1.5)), "foot_reach_mm": float(a.get("foot_reach_mm", 12.0)),
         "clearance_mm": float(a.get("clearance_mm", 2.0)), "ray_start_mm": float(a.get("ray_start_mm", 15.0)),
         "hem_zone_mm": [float(x) for x in str(a.get("hem_zone_mm", "-8,12")).split(",")],
         "hem_open_mm": float(a.get("hem_open_mm", 6.0)), "hem_max_mm": float(a.get("hem_max_mm", 6.0)),
         "apron_lift_max_mm": float(a.get("apron_lift_max_mm", 4.0)),
         "apron_relief_objects": [x for x in str(a.get("apron_relief_objects") or "").split(",") if x],
         "hem_keep_mm": float(a.get("hem_keep_mm", 1.0)), "arm_mass": float(a.get("arm_mass", 0.5)),
         "flips_allowed": int(a.get("flips_allowed", 80)), "sliver_mm2": float(a.get("sliver_mm2", 15.0))}
    if len(P["ring_lift_mm"]) != 2:
        _refuse("--ring-lift-mm names ring 0 and ring 1, two values")
    names = [n for n in str(a.get("objects", ",".join(SEGMENT))).split(",") if n]
    subject_sha = sha256_of(subject)
    width = np.radians(P["smooth_deg"])

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(a.get("mesh", "Beeruz_Body"))
    arm = bpy.data.objects.get(a.get("armature", "Beeruz_Armature"))
    if body is None or arm is None:
        _refuse("the subject lacks the body mesh or the armature")
    scale_mm = float(bpy.context.scene.unit_settings.scale_length or 1.0) * 1000.0
    before = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(),
              "bones": joint.bone_snapshot(arm), "rows": joint.weight_rows(body)}
    report = {"schema": SCHEMA, "stage": STAGE, "subject": str(subject), "subject_sha256": subject_sha,
              "parameters": P, "garments": {}, "body": {"hem_zones": [], "vertices_moved": 0, "max_move_mm": 0.0,
                                                         "moves_capped": 0, "hand_vertices_excluded": 0},
              "refusals": []}
    body_n = len(body.data.vertices)
    body_co = np.empty(body_n * 3)
    body.data.vertices.foreach_get("co", body_co)
    body_co = body_co.reshape(body_n, 3)
    body_mw = np.array(body.matrix_world)
    body_world = body_co @ body_mw[:3, :3].T + body_mw[:3, 3]
    body_world0 = body_world.copy()
    hand_groups = {g.index for g in body.vertex_groups if g.name.endswith("Hand")}
    hand_vertex = np.array([any(e.group in hand_groups and e.weight > 0.0 for e in vtx.groups) for vtx in body.data.vertices])
    # and their one-ring: a lowered neighbour of a frozen collar row folds the
    # face between them (4.4.3: four rest crossings at the right wrist)
    body_adjacency = {}
    for e in body.data.edges:
        a_, b_ = int(e.vertices[0]), int(e.vertices[1])
        body_adjacency.setdefault(a_, set()).add(b_)
        body_adjacency.setdefault(b_, set()).add(a_)
    hand_or_touching = hand_vertex.copy()
    for i in np.where(hand_vertex)[0]:
        for j in body_adjacency.get(int(i), ()):
            hand_or_touching[j] = True
    # ... and, when the wrist connectors are given, every row at or past
    # the wrist seam: the hand4-a stub is approved hand geometry, and with
    # the cuffs moved onto it (4.8) its rows would otherwise be in a hem zone
    if a.get("connectors"):
        connectors_doc = json.loads(Path(a["connectors"]).read_text(encoding="utf-8"))
        frozen_past_seam = 0
        for side_, blk in connectors_doc["sides"].items():
            fr_ = blk["wrist"]["frame"]
            seam_ = np.array(fr_["origin_m"], dtype=float)
            nrm_ = np.array(fr_["normal"], dtype=float)
            if nrm_ @ np.array([1.0 if side_ == "Left" else -1.0, 0.0, 0.0]) < 0:
                nrm_ = -nrm_
            near_ = np.linalg.norm(body_world0 - seam_, axis=1) < 0.15
            past_ = ((body_world0 - seam_) @ nrm_) >= -0.001
            sel_ = near_ & past_ & ~hand_or_touching
            hand_or_touching[sel_] = True
            frozen_past_seam += int(sel_.sum())
        report["body"]["rows_frozen_at_or_past_the_seam"] = frozen_past_seam
    body_polys = [tuple(pg.vertices) for pg in body.data.polygons]
    body_vertex_faces = {}
    for k, pg in enumerate(body_polys):
        for v in pg:
            body_vertex_faces.setdefault(int(v), []).append(k)
    edge_faces = {}
    for k, pg in enumerate(body_polys):
        for q in range(len(pg)):
            edge_faces.setdefault(tuple(sorted((pg[q], pg[(q + 1) % len(pg)]))), []).append(k)

    def face_normals(W):
        out = np.zeros((len(body_polys), 3))
        for k, pg in enumerate(body_polys):
            nn = np.cross(W[pg[1]] - W[pg[0]], W[pg[2]] - W[pg[0]])
            ln = np.linalg.norm(nn)
            if ln > 1e-15:
                out[k] = nn / ln
        return out

    def is_folded(N, k):
        pg = body_polys[k]
        nb = set()
        for q in range(len(pg)):
            for j in edge_faces.get(tuple(sorted((pg[q], pg[(q + 1) % len(pg)]))), ()):
                if j != k:
                    nb.add(j)
        if not nb:
            return False
        return float(N[k] @ sum(N[j] for j in nb)) < 0.0

    # THE SKIN IS THE ARM'S SKIN. On the inner upper arm the nearest body
    # surface to a band vertex is the chest, so "lift over the nearest skin"
    # read the torso and every move aimed at it. Each garment measures
    # against a BVH of the body faces its own arm owns (mean arm-bone mass
    # over the face's vertices >= --arm-mass), rebuilt after any body move.
    group_index = {g.name: g.index for g in body.vertex_groups}

    def arm_mass(side):
        # every arm-chain group of that side, helpers included (ElbowSupport,
        # LowerArmTwist...); fingers carry no "Arm"/"Hand"/"Shoulder"/"Elbow"
        ids = {gi for nm, gi in group_index.items() if nm.startswith(side)
               and any(k in nm for k in ("Arm", "Hand", "Shoulder", "Elbow"))}
        return np.array([sum(e.weight for e in vtx.groups if e.group in ids) for vtx in body.data.vertices])

    def arm_bvh(side):
        mass = arm_mass(side)
        faces = [pg for pg in body_polys if mass[list(pg)].mean() >= P["arm_mass"]]
        return BVHTree.FromPolygons([tuple(w) for w in body_world], faces, all_triangles=False), mass

    skin_bvh = None

    # WHERE THE SKIN IS ALREADY FOLDED, NOTHING IS MOVED. The inner upper
    # arm at the armpit and the copy under the buckle carry faces folded
    # against their neighbours in the subject; lowering a corner of such a
    # face by a millimetre folds the next one. Every vertex of an already
    # folded face, and its one-ring, is left where it is and counted.
    n_before = face_normals(body_world0)
    sliver_vertex = np.zeros(body_n, dtype=bool)
    for k, pg in enumerate(body_polys):
        nn = np.cross(body_world0[pg[1]] - body_world0[pg[0]], body_world0[pg[2]] - body_world0[pg[0]])
        if 0.5 * np.linalg.norm(nn) * scale_mm * scale_mm < P["sliver_mm2"]:
            for v in pg:
                sliver_vertex[v] = True
    folded_before = np.zeros(body_n, dtype=bool)
    for k, pg in enumerate(body_polys):
        if is_folded(n_before, k):
            for v in pg:
                folded_before[v] = True
                for j in body_adjacency.get(int(v), ()):
                    folded_before[j] = True
    # ... and where the skin already crosses itself (the inner upper arm
    # against the vest at the armpit): overlapping face pairs sharing no
    # vertex, on the arm faces of either side, with their one-ring
    for side_ in ("Left", "Right"):
        mass_ = arm_mass(side_)
        arm_faces_ = [k for k, pg in enumerate(body_polys) if mass_[list(pg)].mean() >= P["arm_mass"]]
        tree_ = BVHTree.FromPolygons([tuple(w) for w in body_world0], [body_polys[k] for k in arm_faces_], all_triangles=False)
        for a_, b_ in tree_.overlap(tree_):
            if a_ == b_ or set(body_polys[arm_faces_[a_]]) & set(body_polys[arm_faces_[b_]]):
                continue
            for v in body_polys[arm_faces_[a_]] + body_polys[arm_faces_[b_]]:
                folded_before[v] = True
                for j in body_adjacency.get(int(v), ()):
                    folded_before[j] = True

    def on_skin(point, lift_mm):
        loc, nrm, _i, _d = skin_bvh.find_nearest(Vector(point))
        if loc is None:
            return None
        return np.array(loc) + np.array(nrm) * (lift_mm / scale_mm)

    def lift_of(point):
        loc, nrm, _i, _d = skin_bvh.find_nearest(Vector(point))
        if loc is None:
            return None
        return float((Vector(point) - loc).dot(nrm)) * scale_mm

    for name in names:
        ob = bpy.data.objects.get(name)
        if ob is None or name not in SEGMENT:
            _refuse("garment %s is absent or has no declared segment" % name)
        mesh = ob.data
        n = len(mesh.vertices)
        co = np.empty(n * 3)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(n, 3)
        mw = np.array(ob.matrix_world)
        world = co @ mw[:3, :3].T + mw[:3, 3]
        head_b, tail_b = SEGMENT[name]
        side = "Left" if name.endswith("Left") else "Right"
        skin_bvh, body_arm_mass = arm_bvh(side)
        # THE GARMENT'S OWN AXIS, not the bone's. The band sits over the humeral
        # head where the UpperArm bone leaves the arm's own cylinder: measured
        # against the bone, its rim read radii from 1 to 119 mm and a station
        # spread of 47 mm, and the envelope moved vertices 105 mm. Of the three
        # principal directions of the garment's vertices, the axis is the one
        # about which the vertices' radius is most nearly constant; the bone
        # only orients its sign (station increases toward the tail bone).
        centre_g = world.mean(axis=0)
        evals, evecs = np.linalg.eigh(np.cov((world - centre_g).T))
        best, axis = None, None
        for k in range(3):
            d = evecs[:, k]
            rel_ = world - centre_g
            sk = rel_ @ d
            rr = np.linalg.norm(rel_ - sk[:, None] * d, axis=1)
            score = float(rr.std() / max(rr.mean(), 1e-9))
            if best is None or score < best:
                best, axis = score, d
        b0 = np.array(arm.matrix_world @ arm.data.bones[head_b].head_local)
        b1 = np.array(arm.matrix_world @ arm.data.bones[tail_b].head_local)
        if axis @ (b1 - b0) < 0:
            axis = -axis
        p0 = centre_g
        ref = np.cross(axis, [0.0, 0.0, 1.0])
        if np.linalg.norm(ref) < 1e-6:
            ref = np.cross(axis, [1.0, 0.0, 0.0])
        u = ref / np.linalg.norm(ref)
        v = np.cross(axis, u)
        rel = world - p0
        station = rel @ axis
        perp = rel - station[:, None] * axis
        theta = np.arctan2(perp @ v, perp @ u)
        radius = np.linalg.norm(perp, axis=1)
        lifts = np.array([lift_of(world[i]) for i in range(n)], dtype=float)

        loops = [lp for lp in boundary_loops(mesh) if len(lp) >= 12]
        adjacency = {}
        for e in mesh.edges:
            a_, b_ = int(e.vertices[0]), int(e.vertices[1])
            adjacency.setdefault(a_, set()).add(b_)
            adjacency.setdefault(b_, set()).add(a_)
        # rings outward-in from each rim: 0 = apron boundary, 1 = apron inner
        # ring, 2 = the cloth edge, 3 = the first cloth ring behind it
        ring_of, rim_of = {}, {}
        frontier = []
        for r_i, lp in enumerate(loops):
            for i in lp:
                ring_of[i], rim_of[i] = 0, r_i
                frontier.append(i)
        for k in range(1, SMOOTHED_RINGS + 1):
            nxt = []
            for i in frontier:
                for j in adjacency.get(i, ()):
                    if j not in ring_of:
                        ring_of[j], rim_of[j] = k, rim_of[i]
                        nxt.append(j)
            frontier = nxt
        # THE BODY CARRIES THE BAND'S HEM. Under each garment the 2.5.3
        # reconstruction copied the source garment's surface inward, rolled
        # hem and all, so beside every cloth edge the skin rises 2-3 mm over
        # ~6 mm and drops again -- a ridge, gold-textured, standing outside
        # the cloth edge; every "jagged apron edge" close-up is that ridge
        # seen through its coarse triangles, and every garment vertex placed
        # "over the nearest skin" beside it lands inside it. The ridge is
        # garment, not anatomy: within --hem-zone-mm of the cloth edge the
        # skin's radial profile is opened (a running minimum then maximum
        # over --hem-open-mm), which removes any ridge narrower than twice
        # that and keeps every broader shape, and body vertices standing
        # above the opened profile are lowered radially onto it. Moves are
        # capped at --hem-max-mm (anything larger is not a hem and is left,
        # counted), hand rows are never touched, and the count and maximum
        # are reported and carried by the custody chain.
        s2_profile = {}
        for r_i, lp in enumerate(loops):
            idx2 = np.array([i for i, rk in ring_of.items() if rk == 2 and rim_of[i] == r_i])
            if len(idx2) < 6:
                continue
            outward = 1.0 if station[np.array(lp)].mean() > 0 else -1.0
            s2_profile[r_i] = (outward, idx2, circular_smooth(station[idx2], theta[idx2], width))
        body_rel = body_world - p0
        body_s = body_rel @ axis
        body_perp = body_rel - body_s[:, None] * axis
        body_theta = np.arctan2(body_perp @ v, body_perp @ u)
        body_radius = np.linalg.norm(body_perp, axis=1)
        garment_r_max = float(radius.max())
        zone_lo, zone_hi = P["hem_zone_mm"]
        half_open = int(round(P["hem_open_mm"]))
        for r_i, (outward, idx2, s2_at) in s2_profile.items():
            zone = {"garment": name, "rim": r_i, "vertices": 0, "moved": 0, "capped": 0, "max_move_mm": 0.0, "hand_excluded": 0}
            candidates = np.where((np.abs(body_s) < (np.abs(station[idx2]).max() + (zone_hi + 6.0) / scale_mm))
                                  & (body_radius < garment_r_max + 0.02) & (body_arm_mass >= P["arm_mass"]))[0]
            profiles = {}
            for i in candidates:
                d2 = angular_distance(theta[idx2], body_theta[i])
                s2 = float(s2_at[np.argmin(d2)])
                off = outward * (body_s[i] - s2) * scale_mm
                if off < zone_lo or off > zone_hi:
                    continue
                zone["vertices"] += 1
                if hand_or_touching[i]:
                    zone["hand_excluded"] += 1
                    continue
                if folded_before[i]:
                    zone["already_folded_excluded"] = zone.get("already_folded_excluded", 0) + 1
                    continue
                if sliver_vertex[i]:
                    # a corner of a sliver (< --sliver-mm2) folds under abduction
                    # after a move of 1.5 mm (face 40577 at the Left band's
                    # distal rim, 11 mm^2, on 4.5); slivers keep their corners
                    zone["sliver_excluded"] = zone.get("sliver_excluded", 0) + 1
                    continue
                key = int(round(np.degrees(body_theta[i]) / 2.0))
                if key not in profiles:
                    th = np.radians(key * 2.0)
                    direction = np.cos(th) * u + np.sin(th) * v
                    prof = []
                    lo_mm = int(zone_lo) - half_open - 2
                    hi_mm = int(zone_hi) + half_open + 2
                    for step_mm in range(lo_mm, hi_mm + 1):
                        s_probe = s2 + outward * step_mm / scale_mm
                        origin = p0 + s_probe * axis + direction * (garment_r_max + P["ray_start_mm"] / scale_mm)
                        loc, _n, _i, _d = skin_bvh.ray_cast(Vector(origin), Vector(-direction), garment_r_max + P["ray_start_mm"] / scale_mm)
                        prof.append(float(np.linalg.norm(np.array(loc) - (p0 + s_probe * axis))) * scale_mm if loc is not None else np.nan)
                    prof = np.array(prof)
                    eroded = np.array([np.nanmin(prof[max(0, j - half_open):j + half_open + 1]) for j in range(len(prof))])
                    opened = np.array([np.nanmax(eroded[max(0, j - half_open):j + half_open + 1]) for j in range(len(prof))])
                    profiles[key] = (lo_mm, opened)
                lo_mm, opened = profiles[key]
                j = off - lo_mm
                j0 = int(np.clip(np.floor(j), 0, len(opened) - 2))
                r_open = opened[j0] + (opened[j0 + 1] - opened[j0]) * (j - j0)
                if not np.isfinite(r_open):
                    continue
                excess = body_radius[i] * scale_mm - (r_open + P["hem_keep_mm"])
                if excess <= 0.0:
                    continue
                if excess > P["hem_max_mm"]:
                    zone["capped"] += 1
                    continue
                direction = body_perp[i] / max(body_radius[i], 1e-9)
                # A MOVE THAT CRUSHES A FACE IS NOT TAKEN. A sliver across a
                # weight gradient at the band's distal rim (face 40577, 11 mm^2,
                # Shoulder 0.80 beside UpperArm 0.86) folded under abduction
                # after its corner moved 5.9 mm; every incident face must keep
                # half its area and turn less than 60 degrees, else the move is
                # halved, quartered, or dropped and counted.
                taken = None
                for fraction in (1.0, 0.5, 0.25):
                    trial = body_world[i] - direction * (fraction * excess / scale_mm)
                    ok = True
                    for k in body_vertex_faces.get(int(i), ()):
                        pg = body_polys[k]
                        pts0 = [body_world[v] for v in pg]
                        pts1 = [trial if v == i else body_world[v] for v in pg]
                        n0 = np.cross(pts0[1] - pts0[0], pts0[2] - pts0[0])
                        n1 = np.cross(pts1[1] - pts1[0], pts1[2] - pts1[0])
                        a0, a1 = np.linalg.norm(n0), np.linalg.norm(n1)
                        if a0 > 1e-15 and (a1 < 0.5 * a0 or float(n0 @ n1) < 0.5 * a0 * a1):
                            ok = False
                            break
                    if ok:
                        taken = fraction
                        body_world[i] = trial
                        break
                if taken is None:
                    zone["dropped_would_crush_a_face"] = zone.get("dropped_would_crush_a_face", 0) + 1
                    continue
                if taken < 1.0:
                    zone["limited_to_keep_faces"] = zone.get("limited_to_keep_faces", 0) + 1
                zone["moved"] += 1
                zone["max_move_mm"] = max(zone["max_move_mm"], float(taken * excess))
            zone["max_move_mm"] = round(zone["max_move_mm"], 3)
            report["body"]["hem_zones"].append(zone)
        if any(z["moved"] for z in report["body"]["hem_zones"] if z["garment"] == name):
            body_local = (body_world - body_mw[:3, 3]) @ np.linalg.inv(body_mw[:3, :3]).T
            body.data.vertices.foreach_set("co", body_local.reshape(-1))
            if body.data.shape_keys:
                for kb in body.data.shape_keys.key_blocks:
                    kb.data.foreach_set("co", body_local.reshape(-1))
            body.data.update()
            skin_bvh, body_arm_mass = arm_bvh(side)
            lifts = np.array([lift_of(world[i]) for i in range(n)], dtype=float)

        # ornament: anything AT THE RIM standing well off the skin is source
        # geometry (the band's strap end where it crosses the edge); the
        # smoothing fades out around it. The buckle in the band's middle is
        # not at the rim and protects nothing.
        feature = np.array([i for i in range(n) if lifts[i] > P["feature_lift_mm"]
                            and ring_of.get(i, SMOOTHED_RINGS + 1) <= P["feature_rings"]], dtype=int)
        margin = np.radians(P["feature_margin_deg"])
        if len(feature):
            nearest_feature = np.array([angular_distance(theta[feature], theta[i]).min() for i in range(n)])
            fade = np.clip((nearest_feature - margin) / margin, 0.0, 1.0)
            fade = fade * fade * (3.0 - 2.0 * fade)
        else:
            fade = np.ones(n)
        feature_sectors = []
        if len(feature):
            degs = np.sort(np.degrees(theta[feature]))
            start = prev = degs[0]
            for dgs in degs[1:]:
                if dgs - prev > 2.0 * P["feature_margin_deg"]:
                    feature_sectors.append([round(float(start), 1), round(float(prev), 1)])
                    start = dgs
                prev = dgs
            feature_sectors.append([round(float(start), 1), round(float(prev), 1)])

        rec = {"vertices": n, "triangles_before": sum(len(p.vertices) - 2 for p in mesh.polygons),
               "median_lift_over_skin_mm": round(float(np.median(lifts)), 3),
               "axis": [round(float(x), 5) for x in axis], "axis_radius_spread": round(best, 4),
               "feature_vertices": int(len(feature)), "feature_sectors_deg": feature_sectors, "rims": []}

        # THE SKIRT IS ONE STRIP, REMAPPED MONOTONICALLY. The BFS "rings"
        # are not concentric rows on this triangulation (a face can have all
        # three corners in one ring), so moving rings to separate smooth
        # curves turned faces over. Instead every skirt vertex (rings 0-2)
        # keeps its own angle and its own fraction t of the way from the
        # cloth edge (ring 3, never moved; t = 0) to the boundary (t = 1),
        # and only the boundary's station profile is replaced: by its
        # Hann-smoothed self, pushed outward where a radial ray walk finds
        # the skin stepping down (the reconstruction's plateau edge) so the
        # straight skirt clears the step. A vertex at fraction t lands at
        # edge + t * (foot - edge) in station and at lift
        # edge_lift * (1 - t) + foot_lift * t, over its nearest skin point.
        # The map is monotone in t at every angle, so no face inverts.
        new_station = station.copy()
        new_lift = lifts.copy()
        for r_i, lp in enumerate(loops):
            outward = 1.0 if station[np.array(lp)].mean() > 0 else -1.0
            rim = {"outward": outward, "rings": {}}
            ring_idx = {}
            for k in range(SMOOTHED_RINGS + 1):
                idx = np.array([i for i, rk in ring_of.items() if rk == k and rim_of[i] == r_i])
                if len(idx) < 6:
                    continue
                ring_idx[k] = idx
                if k < SMOOTHED_RINGS:
                    rim["rings"][str(k)] = {"vertices": int(len(idx)),
                                            "station_jaggedness_mm_before": round(jaggedness_mm(station[idx], theta[idx], width, scale_mm), 3)}
            if not all(k in ring_idx for k in range(SMOOTHED_RINGS + 1)):
                rim["skipped"] = "rim lacks a full ring structure"
                rec["rims"].append(rim)
                continue
            idx0, idx3 = ring_idx[0], ring_idx[3]
            strip = np.concatenate([ring_idx[k] for k in range(SMOOTHED_RINGS)])

            def profile_at(values, angles, query):
                """Hann mean of `values` (at `angles`) around each query angle."""
                out = np.empty(len(query))
                half = width / 2.0
                for q, th in enumerate(query):
                    d = angular_distance(angles, th)
                    w = np.where(d <= half, 0.5 * (1.0 + np.cos(np.pi * d / half)), 0.0)
                    out[q] = float((w * values).sum() / w.sum()) if w.sum() > 0 else float(values[np.argmin(d)])
                return out

            # the cloth edge profile (unmoved) and its lift; the boundary profile smoothed
            s_edge_strip = profile_at(station[idx3], theta[idx3], theta[strip])
            lift_edge_strip = np.maximum(profile_at(lifts[idx3], theta[idx3], theta[strip]), P["min_lift_mm"])
            s0_smooth = circular_smooth(station[idx0], theta[idx0], width)
            s0_new = fade[idx0] * s0_smooth + (1.0 - fade[idx0]) * station[idx0]
            s_edge_0 = profile_at(station[idx3], theta[idx3], theta[idx0])
            # THE FOOT CLEARS THE PLATEAU: a radial ray walk outward from the
            # cloth edge; where the skin drops by more than --step-mm within
            # 2 mm, the foot must stand far enough past the step for the
            # straight skirt to clear its top; the requirement is taken as a
            # running maximum over the window and Hann-smoothed, which is
            # never below any single vertex's requirement
            pushed = 0
            floors = np.full(len(idx0), -np.inf)
            for q, i in enumerate(idx0):
                s2 = float(s_edge_0[q])
                direction = np.cos(theta[i]) * u + np.sin(theta[i]) * v
                profile = []
                for step_mm in range(0, int(P["foot_reach_mm"]) + 1):
                    s_probe = s2 + outward * step_mm / scale_mm
                    origin = p0 + s_probe * axis + direction * (radius[i] + P["ray_start_mm"] / scale_mm)
                    loc, _n, _i, _d = skin_bvh.ray_cast(Vector(origin), Vector(-direction), (radius[i] + P["ray_start_mm"]) / scale_mm)
                    profile.append(float(np.linalg.norm(np.array(loc) - (p0 + s_probe * axis))) * scale_mm if loc is not None else np.nan)
                profile = np.array(profile)
                edge = None
                for j in range(len(profile) - 2):
                    if np.isfinite(profile[j]) and np.isfinite(profile[j + 2]) and profile[j] - profile[j + 2] > P["step_mm"]:
                        edge = j + 2
                        break
                if edge is not None:
                    drop = float(profile[edge - 2] - profile[edge])
                    lift2 = float(np.median(lift_edge_strip))
                    need = edge + P["clearance_mm"] + edge * drop / max(lift2 + drop, 1e-6)
                    floors[q] = outward * (s2 + outward * need / scale_mm)
            if np.isfinite(floors).any():
                env = np.array([floors[angular_distance(theta[idx0], theta[i]) <= width / 2.0].max() for i in idx0])
                finite = np.isfinite(env)
                env[~finite] = (outward * s0_new)[~finite]
                env = circular_smooth(env, theta[idx0], width)
                for q in range(len(idx0)):
                    if outward * s0_new[q] < env[q]:
                        s0_new[q] = outward * env[q]
                        pushed += 1
            rim["foot_pushed_past_a_step"] = pushed
            # the foot never inside the cloth edge
            s0_new = outward * np.maximum(outward * s0_new, outward * s_edge_0 + 2.0 * P["nest_mm"] / scale_mm)
            s_foot_strip = profile_at(s0_new, theta[idx0], theta[strip])
            s_foot_strip = outward * np.maximum(outward * s_foot_strip, outward * s_edge_strip + 2.0 * P["nest_mm"] / scale_mm)
            # each strip vertex's fraction, from its ORIGINAL position between the
            # original edge and boundary profiles at its angle
            s_bnd_orig_strip = profile_at(station[idx0], theta[idx0], theta[strip])
            span = outward * (s_bnd_orig_strip - s_edge_strip)
            frac = np.where(np.abs(span) > 1e-9, outward * (station[strip] - s_edge_strip) / np.where(np.abs(span) > 1e-9, span, 1.0), 0.5)
            frac = np.clip(frac, 0.0, 1.0)
            is_ring0 = np.isin(strip, idx0)
            frac[is_ring0] = 1.0
            # a vertex touching the cloth edge stays outward of its actual ring-3 neighbours
            for q, i in enumerate(strip):
                behind = [j for j in adjacency.get(i, ()) if ring_of.get(j) == 3]
                if behind:
                    need_s = max(outward * station[j] for j in behind) + P["nest_mm"] / scale_mm
                    need_t = (need_s - outward * s_edge_strip[q]) / max(outward * (s_foot_strip[q] - s_edge_strip[q]), 1e-9)
                    frac[q] = max(frac[q], min(need_t, 1.0))
            s_new = s_edge_strip + frac * (s_foot_strip - s_edge_strip)
            lift_new = lift_edge_strip * (1.0 - frac) + P["ring_lift_mm"][0] * frac
            lift_new = np.where(is_ring0, P["ring_lift_mm"][0], np.maximum(lift_new, P["ring_lift_mm"][1]))
            new_station[strip] = s_new
            new_lift[strip] = lift_new
            rim["strip_vertices"] = int(len(strip))
            rim["fraction_p10_p50_p90"] = [round(float(x), 3) for x in np.percentile(frac, [10, 50, 90])]
            rec["rims"].append(rim)

        new_world = world.copy()
        raised = 0
        for i in range(n):
            k = ring_of.get(i)
            if k is not None and k < SMOOTHED_RINGS:
                target = p0 + new_station[i] * axis + radius[i] * (np.cos(theta[i]) * u + np.sin(theta[i]) * v)
                placed = on_skin(target, new_lift[i])
                if placed is not None:
                    new_world[i] = placed
            elif k is None and lifts[i] < P["min_lift_mm"]:
                placed = on_skin(world[i], P["min_lift_mm"])
                if placed is not None:
                    new_world[i] = placed
                    raised += 1
        # POKE RELIEF. A cloth face can still dip under a body vertex between
        # its own lifted corners (the plateau is coarser than the cloth). Body
        # arm vertices found outside a cloth face whose corners are all cloth
        # (ring >= 2) raise that face's corners along its normal by the
        # intrusion plus --min-lift-mm; up to four passes, garment vertices only.
        polys = [tuple(pg.vertices) for pg in mesh.polygons]
        cloth_faces = [pg for pg in polys if min(ring_of.get(vi, SMOOTHED_RINGS + 1) for vi in pg) >= 2]
        apron_faces = [pg for pg in polys if min(ring_of.get(vi, SMOOTHED_RINGS + 1) for vi in pg) < 2]
        apron_relief_objects = set(P["apron_relief_objects"])
        arm_body = np.where(body_arm_mass >= P["arm_mass"])[0]

        def relieve(faces):
            relief = {"passes": 0, "vertices_raised": 0, "max_mm": 0.0, "pokes_before": None, "pokes_after": None}
            last_pokes = None
            for _pass in range(4):
                face_bvh = BVHTree.FromPolygons([tuple(w) for w in new_world], faces, all_triangles=False)
                raise_by = {}
                pokes = 0
                for bi in arm_body:
                    loc, nrm, fi, _d = face_bvh.find_nearest(Vector(body_world[bi]), 0.004)
                    if loc is None:
                        continue
                    d = float((Vector(body_world[bi]) - loc).dot(nrm)) * scale_mm
                    if d <= 0.05:
                        continue
                    pokes += 1
                    for vi in faces[fi]:
                        raise_by[vi] = max(raise_by.get(vi, 0.0), d + P["min_lift_mm"])
                if relief["pokes_before"] is None:
                    relief["pokes_before"] = pokes
                elif pokes >= last_pokes:
                    break                                # a body vertex seen through a buckle opening; raising nothing
                last_pokes = pokes
                if not raise_by:
                    break
                relief["passes"] += 1
                normals = np.zeros((n, 3))
                for pg in faces:
                    a_, b_, c_ = new_world[pg[0]], new_world[pg[1]], new_world[pg[2]]
                    fn = np.cross(b_ - a_, c_ - a_)
                    for vi in pg:
                        normals[vi] += fn
                for vi, mm in raise_by.items():
                    nv = normals[vi] / max(np.linalg.norm(normals[vi]), 1e-12)
                    new_world[vi] = new_world[vi] + nv * (mm / scale_mm)
                    relief["vertices_raised"] += 1
                    relief["max_mm"] = max(relief["max_mm"], mm)
            face_bvh = BVHTree.FromPolygons([tuple(w) for w in new_world], faces, all_triangles=False)
            relief["pokes_after"] = 0
            for bi in arm_body:
                loc, nrm, fi, _d = face_bvh.find_nearest(Vector(body_world[bi]), 0.004)
                if loc is not None and float((Vector(body_world[bi]) - loc).dot(nrm)) * scale_mm > 0.05:
                    relief["pokes_after"] += 1
            relief["max_mm"] = round(relief["max_mm"], 3)
            return relief

        rec["poke_relief"] = relieve(cloth_faces)
        # THE APRON IS RELIEVED TOO, BUT ALONG THE SKIN'S NORMAL. The foot
        # sits --ring-lift-mm[0] over its own nearest skin point, and between
        # two foot vertices the skin can still rise through the face: on the
        # hand4-a wrist the cuffs now sit on (4.8), 174 / 169 skin vertices
        # stood up to 2.97 mm through the gold foot faces and read as purple
        # teeth in the rim (4.10.3); the smooth forearm carried 48 / 57 at
        # 1.8 mm under 4.7's feet. A boundary sliver's face normal is not a
        # direction to move along (raised that way, 4.11.0 grew 4 mm spikes
        # at the rim), so an apron corner is re-seated by on_skin at a lift
        # of the intrusion plus --ring-lift-mm[1], at that spot and nowhere else.
        apron_relief = {"passes": 0, "vertices_reseated": 0, "max_lift_mm": 0.0, "pokes_before": None, "pokes_after": None}
        apron_lift = {}
        last_pokes = None
        # only on the garments named by --apron-relief-objects: the cuffs sit on
        # the hand now, and the bands keep the rims Gary has already seen
        for _pass in range(4 if name in apron_relief_objects else 0):
            face_bvh = BVHTree.FromPolygons([tuple(w) for w in new_world], apron_faces, all_triangles=False)
            need = {}
            pokes = 0
            for bi in arm_body:
                loc, nrm, fi, _d = face_bvh.find_nearest(Vector(body_world[bi]), 0.004)
                if loc is None:
                    continue
                d = float((Vector(body_world[bi]) - loc).dot(nrm)) * scale_mm
                if d <= 0.05:
                    continue
                pokes += 1
                for vi in apron_faces[fi]:
                    need[vi] = max(need.get(vi, 0.0), d + P["ring_lift_mm"][1])
            if apron_relief["pokes_before"] is None:
                apron_relief["pokes_before"] = pokes
            elif pokes >= last_pokes:
                break
            last_pokes = pokes
            if not need:
                break
            apron_relief["passes"] += 1
            for vi, mm in need.items():
                current = apron_lift.get(vi)
                if current is None:
                    current = lift_of(new_world[vi])
                    if current is None:
                        continue
                # the intrusion is measured against the face as it stands, so the
                # corner rises by it on top of its present lift, never past
                # --apron-lift-max-mm (uncapped, four passes compounded a 3 mm
                # intrusion into an 11 mm lift on the band, 4.11.0 first run)
                lift = min(current + mm, P["apron_lift_max_mm"])
                if lift <= current + 1e-6:
                    continue
                placed = on_skin(new_world[vi], lift)
                if placed is None:
                    continue
                new_world[vi] = placed
                apron_lift[vi] = lift
                apron_relief["vertices_reseated"] += 1
                apron_relief["max_lift_mm"] = max(apron_relief["max_lift_mm"], lift)
        face_bvh = BVHTree.FromPolygons([tuple(w) for w in new_world], apron_faces, all_triangles=False)
        apron_relief["applied"] = name in apron_relief_objects
        apron_relief["pokes_after"] = 0
        for bi in arm_body:
            loc, nrm, fi, _d = face_bvh.find_nearest(Vector(body_world[bi]), 0.004)
            if loc is not None and float((Vector(body_world[bi]) - loc).dot(nrm)) * scale_mm > 0.05:
                apron_relief["pokes_after"] += 1
        apron_relief["max_lift_mm"] = round(apron_relief["max_lift_mm"], 3)
        rec["apron_relief"] = apron_relief
        # faces turned over by the stage (normal reversed against the subject),
        # degenerate slivers under 0.2 mm^2 excluded; listed with their rings
        # and a refusal above --flips-allowed. Measured on 4.3.17: 37 / 54 on
        # the bands, 5 / 3 on the cuffs, nearly all boundary slivers along the
        # foot (rings 0,0,1 / 0,1,1: the old boundary zigzagged wider than a
        # row, so a sliver beside it crosses the smoothed foot line) and skirt
        # rows around the strap end; the bands already carried 43 / 63
        # inward-facing faces in the buckle before this stage.
        flipped = []
        for fi, pg in enumerate(polys):
            if len(pg) < 3:
                continue
            n0 = np.cross(world[pg[1]] - world[pg[0]], world[pg[2]] - world[pg[0]])
            n1 = np.cross(new_world[pg[1]] - new_world[pg[0]], new_world[pg[2]] - new_world[pg[0]])
            if np.linalg.norm(n0) * scale_mm * scale_mm < 0.2 or np.linalg.norm(n1) * scale_mm * scale_mm < 0.2:
                continue
            if float(n0 @ n1) < 0.0:
                flipped.append({"face": fi, "rings": [ring_of.get(vi, 9) for vi in pg],
                                "centre_mm": [round(float(x), 1) for x in new_world[list(pg)].mean(axis=0) * scale_mm]})
        rec["faces_turned_over"] = len(flipped)
        rec["faces_turned_over_list"] = flipped[:40]
        if len(flipped) > P["flips_allowed"]:
            report["refusals"].append("garment %s: %d faces turned over (allowed %d)" % (name, len(flipped), P["flips_allowed"]))
        move = np.linalg.norm(new_world - world, axis=1) * scale_mm
        for r_i, lp in enumerate(loops):
            for k in range(SMOOTHED_RINGS):
                idx = np.array([i for i, rk in ring_of.items() if rk == k and rim_of[i] == r_i])
                if len(idx) < 6:
                    continue
                rel2 = new_world[idx] - p0
                s2 = rel2 @ axis
                ring = rec["rims"][r_i]["rings"].get(str(k))
                if ring is None:
                    continue
                after_lifts = [lift_of(new_world[i]) for i in idx]
                ring["station_jaggedness_mm_after"] = round(jaggedness_mm(s2, theta[idx], width, scale_mm), 3)
                ring["lift_mm_after"] = {"p10": round(float(np.percentile(after_lifts, 10)), 3),
                                         "p50": round(float(np.percentile(after_lifts, 50)), 3)}
                ring["move_mm"] = {"p50": round(float(np.percentile(move[idx], 50)), 3), "max": round(float(move[idx].max()), 3)}
        rec["interior_vertices_raised_to_min_lift"] = raised
        rec["vertices_moved"] = int((move > 1e-6).sum())
        rec["max_move_mm"] = round(float(move.max()), 3)
        inv = np.linalg.inv(mw[:3, :3])
        local = (new_world - mw[:3, 3]) @ inv.T
        mesh.vertices.foreach_set("co", local.reshape(-1))
        if mesh.shape_keys:
            for kb in mesh.shape_keys.key_blocks:
                kb.data.foreach_set("co", local.reshape(-1))
        mesh.update()
        rec["triangles_after"] = sum(len(p.vertices) - 2 for p in mesh.polygons)
        if rec["triangles_after"] != rec["triangles_before"]:
            report["refusals"].append("garment %s changed its triangle count" % name)
        report["garments"][name] = rec

    body_move = np.linalg.norm(body_world - body_world0, axis=1) * scale_mm
    # body faces FOLDED by the flattening, by the board's definition (a face
    # whose normal opposes the mean normal of its edge neighbours), counted
    # only where a corner moved and only where the face was not folded before
    moved_set = set(np.where(body_move > 1e-6)[0].tolist())
    n_after = face_normals(body_world)
    folded = [k for k, pg in enumerate(body_polys) if any(v in moved_set for v in pg)
              and is_folded(n_after, k) and not is_folded(n_before, k)]
    report["body"]["faces_folded_by_flattening"] = len(folded)
    report["body"]["faces_folded_at_mm"] = [[round(float(x), 1) for x in body_world[list(body_polys[k])].mean(axis=0) * scale_mm] for k in folded[:20]]
    report["body"]["vertices_moved"] = int((body_move > 1e-6).sum())
    report["body"]["max_move_mm"] = round(float(body_move.max()), 3)
    report["body"]["moves_capped"] = int(sum(z["capped"] for z in report["body"]["hem_zones"]))
    report["body"]["hand_vertices_excluded"] = int(sum(z["hand_excluded"] for z in report["body"]["hem_zones"]))
    report["body"]["hand_vertices_moved"] = int(((body_move > 1e-6) & hand_vertex).sum())
    if report["body"]["hand_vertices_moved"]:
        report["refusals"].append("%d hand vertices moved" % report["body"]["hand_vertices_moved"])
    after = {"meshes": joint.mesh_digests(), "materials": joint.material_digest(), "bones": joint.bone_snapshot(arm),
             "rows": joint.weight_rows(body)}
    unchanged = {"meshes": {}, "bones_changed": [], "body_rows_changed": 0,
                 "body_hem_vertices_moved": report["body"]["vertices_moved"],
                 "body_hem_vertices_moved_max_mm": report["body"]["max_move_mm"],
                 "body_hem_max_allowed_mm": P["hem_max_mm"], "hand_vertices_moved": report["body"]["hand_vertices_moved"]}
    for mname, dgs in before["meshes"].items():
        diff = [k for k, val in dgs.items() if after["meshes"].get(mname, {}).get(k) != val]
        if mname in names:
            unchanged["meshes"][mname] = "rims smoothed" if set(diff) <= {"coordinates", "shape_keys"} else diff
            if not set(diff) <= {"coordinates", "shape_keys"}:
                report["refusals"].append("garment %s changed in %s" % (mname, diff))
        elif mname == body.name and report["body"]["vertices_moved"]:
            unchanged["meshes"][mname] = "hem ridges flattened" if set(diff) <= {"coordinates", "shape_keys"} else diff
            if not set(diff) <= {"coordinates", "shape_keys"}:
                report["refusals"].append("body changed in %s" % diff)
        else:
            unchanged["meshes"][mname] = "identical" if not diff else diff
            if diff:
                report["refusals"].append("mesh %s changed in %s" % (mname, diff))
    for bname, dgs in before["bones"].items():
        if float(np.abs(after["bones"][bname]["matrix_local"] - dgs["matrix_local"]).max()) > joint.BONE_TOLERANCE:
            unchanged["bones_changed"].append(bname)
    for i, r in before["rows"].items():
        if after["rows"][i] != r:
            unchanged["body_rows_changed"] += 1
    if unchanged["bones_changed"] or unchanged["body_rows_changed"] or before["materials"] != after["materials"]:
        report["refusals"].append("bones, body weights or materials changed: %s" % unchanged)
    report["unchanged"] = unchanged
    provenance, unmeasured = shoulder.parent_provenance(subject)
    report["joint_provenance"] = provenance
    report["joint_provenance_inherited_unmeasured"] = sorted(unmeasured - set(provenance))
    citation = shoulder.parent_citation(subject)
    if citation:
        report["joint_provenance_citation"] = citation

    out_dir.mkdir(parents=True, exist_ok=True)
    if report["refusals"]:
        (out_dir / "garment_rims.REFUSED.json").write_text(
            json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
        _refuse("; ".join(report["refusals"]))
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
    report["output"] = stage_report.output_record(blend_out)
    report["stage_report"] = str(stage_report.write_stage_report(
        blend_out, stage=STAGE,
        extra={"schema": SCHEMA, "subject": report["subject"], "subject_sha256": subject_sha,
               "garments": report["garments"], "body": report["body"], "unchanged": unchanged, "parameters": P,
               "joint_provenance": provenance}))
    (out_dir / "garment_rims.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + NEWLINE, encoding="utf-8", newline=NEWLINE)
    print(json.dumps({"garments": report["garments"], "body": report["body"], "unchanged": unchanged}, indent=1, default=float))
    print("<<<GARMENT_RIMS_OK>>>")


if __name__ == "__main__":
    main()
