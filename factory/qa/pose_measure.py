"""Pose measurements computed OUTSIDE the application from a pose snapshot (factory/avatar/pose_snapshot.py): pure numpy / scipy, no bpy.

Hang review 2026-11-18: the session steps m04_measure_pose and h02_hand_orientation did their calculations inside the application's timer callback (up to 6.5 s of
ray casting in Python for one pose).  The application now only EXTRACTS a snapshot of the pose it is in; this module does what those steps calculated, with the same
definitions, from that snapshot:

  measure_pose(snapshot)       what m04 reported: per figure and side, arm angles, joint and wrist positions, and CONTACT of the arm's skin with head, torso, the other
                               arm and the collar (inside by the majority of five ray parities; depth / clearance = distance to the nearest surface point; region = that
                               face's region).  Arm and target sets are defined by the ORIGINAL figure's weights for both figures, as before.
  measure_hands(snapshot)      what h02 reported: bone ancestry, cross-side weights, handedness, palm / thumb / finger directions from the posed bones and from the posed
                               skin, candidate against original and left against mirrored right.

A snapshot is a dict of arrays (see pose_snapshot.SNAPSHOT_KEYS).  Nothing here reads the scene, so a pose that changes after the snapshot cannot change a result."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

RAYS = np.array([(0.31, 0.2, 0.93), (-0.4, 0.83, -0.39), (0.77, -0.6, 0.2), (-0.12, -0.5, -0.86), (-0.9, 0.1, 0.42)], float)
RAYS = RAYS / np.linalg.norm(RAYS, axis=1, keepdims=True)
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Little")
POSE_SCHEMA, HANDS_SCHEMA = "lead-arm-candidate-pose-measure/5", "lead-arm-candidate-hand-orientation/2"
FIGURES = ("original", "candidate")


# ------------------------------------------------------------------------------------------------------------------------------------------------ geometry
def _closest_on_triangles(p, a, b, c):
    """closest points on triangles (a, b, c) [n, 3] to points p [n, 3] (Ericson, Real-Time Collision Detection 5.1.5), vectorised"""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(1), (ac * ap).sum(1)
    bp = p - b
    d3, d4 = (ab * bp).sum(1), (ac * bp).sum(1)
    cp = p - c
    d5, d6 = (ab * cp).sum(1), (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    out = np.empty_like(p)
    done = np.zeros(len(p), bool)

    def put(mask, val):
        m = mask & ~done
        out[m] = val[m]
        done[m] = True
    put((d1 <= 0) & (d2 <= 0), a)
    put((d3 >= 0) & (d4 <= d3), b)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = d1 / (d1 - d3)
        put((vc <= 0) & (d1 >= 0) & (d3 <= 0), a + ab * np.nan_to_num(v)[:, None])
        put((d6 >= 0) & (d5 <= d6), c)
        w = d2 / (d2 - d6)
        put((vb <= 0) & (d2 >= 0) & (d6 <= 0), a + ac * np.nan_to_num(w)[:, None])
        w2 = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        put((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), b + (c - b) * np.nan_to_num(w2)[:, None])
        den = 1.0 / (va + vb + vc)
        put(np.ones(len(p), bool), a + ab * np.nan_to_num(vb * den)[:, None] + ac * np.nan_to_num(vc * den)[:, None])
    return out


def nearest_on_mesh(co, tri, pts, k=48):
    """(distance, face index) of the nearest surface point of the triangle mesh for every point.  Candidate triangles come from a KD tree over triangle centroids; the
    exact point-to-triangle distance is then taken over them.  `k` is raised until the k-th centroid is farther than the best exact distance plus the largest triangle
    radius, so the answer is exact (no nearer triangle can exist), not approximate."""
    pts = np.asarray(pts, float)
    A, B, C = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    cen = (A + B + C) / 3.0
    rad = float(np.max(np.linalg.norm(np.stack([A - cen, B - cen, C - cen]), axis=2)))
    tree = cKDTree(cen)
    best_d = np.full(len(pts), np.inf)
    best_f = np.full(len(pts), -1, int)
    todo = np.arange(len(pts))
    kk = min(k, len(tri))
    while len(todo):
        dist, idx = tree.query(pts[todo], k=kk)
        if kk == 1:
            dist, idx = dist[:, None], idx[:, None]
        P = np.repeat(pts[todo], kk, axis=0)
        F = idx.reshape(-1)
        Q = _closest_on_triangles(P, A[F], B[F], C[F])
        dd = np.linalg.norm(P - Q, axis=1).reshape(len(todo), kk)
        j = dd.argmin(1)
        d_ = dd[np.arange(len(todo)), j]
        best_d[todo], best_f[todo] = d_, idx[np.arange(len(todo)), j]
        if kk >= len(tri):
            break
        unsure = dist[:, -1] <= d_ + rad                                 # a triangle beyond the k-th centroid could still be nearer
        todo = todo[unsure]
        kk = min(kk * 4, len(tri))
    return best_d, best_f


def ray_parity(co, tri, pts, direction):
    """for every point: is the number of triangles a ray from it in `direction` crosses odd?  Triangles are projected on the plane across the ray and looked up through a
    KD tree of their projected centroids, so only triangles whose projection can contain the point are tested."""
    pts = np.asarray(pts, float)
    d = direction / np.linalg.norm(direction)
    h = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(d, h); u /= np.linalg.norm(u)
    v = np.cross(d, u)
    M = np.stack([u, v])
    A, B, C = co[tri[:, 0]], co[tri[:, 1]], co[tri[:, 2]]
    a2, b2, c2 = A @ M.T, B @ M.T, C @ M.T
    az, bz, cz = A @ d, B @ d, C @ d
    cen = (a2 + b2 + c2) / 3.0
    rad = float(np.max(np.linalg.norm(np.stack([a2 - cen, b2 - cen, c2 - cen]), axis=2)))
    p2, pz = pts @ M.T, pts @ d
    lists = cKDTree(cen).query_ball_point(p2, rad * 1.0000001)
    n = np.fromiter((len(x) for x in lists), int, len(lists))
    if not n.sum():
        return np.zeros(len(pts), bool)
    pi = np.repeat(np.arange(len(pts)), n)
    ti = np.fromiter((t for x in lists for t in x), int, int(n.sum()))
    P = p2[pi]
    e0, e1, e2 = b2[ti] - a2[ti], c2[ti] - b2[ti], a2[ti] - c2[ti]
    w0 = e0[:, 0] * (P[:, 1] - a2[ti][:, 1]) - e0[:, 1] * (P[:, 0] - a2[ti][:, 0])
    w1 = e1[:, 0] * (P[:, 1] - b2[ti][:, 1]) - e1[:, 1] * (P[:, 0] - b2[ti][:, 0])
    w2 = e2[:, 0] * (P[:, 1] - c2[ti][:, 1]) - e2[:, 1] * (P[:, 0] - c2[ti][:, 0])
    area = w0 + w1 + w2
    inside = ((w0 > 0) & (w1 > 0) & (w2 > 0)) | ((w0 < 0) & (w1 < 0) & (w2 < 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (w1 * az[ti] + w2 * bz[ti] + w0 * cz[ti]) / area              # barycentric: w1 belongs to a, w2 to b, w0 to c
    hit = inside & (np.abs(area) > 1e-18) & (z > pz[pi])
    return (np.bincount(pi[hit], minlength=len(pts)) % 2) == 1


def contact(tco, ttri, region_of_face, pts) -> dict:
    """pts against a (nearly closed) surface: inside by the majority of five ray parities; depth / clearance = distance to the nearest surface point; region = that face's
    region.  The same definition and the same five rays as the in-application version it replaces."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    res = {"tested": int(len(pts))}
    if len(pts) == 0 or len(ttri) == 0:
        return res
    votes = np.zeros(len(pts), int)
    for d in RAYS:
        votes += ray_parity(tco, ttri, pts, d)
    dist, face = nearest_on_mesh(tco, ttri, pts)
    by = {}
    region_of_face = np.asarray(region_of_face)
    for reg in dict.fromkeys(region_of_face[face].tolist()):
        m = region_of_face[face] == reg
        ins = m & (votes >= 3)
        out = m & (votes < 3)
        by[str(reg)] = {"inside": int(ins.sum()), "deepest_mm": round(float(dist[ins].max()) * 1000, 1) if ins.any() else 0.0,
                        "min_clearance_mm": round(float(dist[out].min()) * 1000, 1) if out.any() else None}
    res["by_nearest_region"] = by
    return res


# ------------------------------------------------------------------------------------------------------------------------------------------------ snapshot access
class Figure:
    """one figure of a snapshot: posed and rest skin, triangles, weights by bone name, posed and rest bones"""

    def __init__(self, snap, fig):
        g = lambda k: snap["%s_%s" % (fig, k)]
        self.name = fig
        self.rest, self.co, self.tri = np.asarray(g("body_rest"), float), np.asarray(g("body_posed"), float), np.asarray(g("body_tri"), int)
        self.gco, self.gtri = np.asarray(g("garments_posed"), float), np.asarray(g("garments_tri"), int)
        self.bones = [str(x) for x in g("bone_names")]
        self.bi = {n: i for i, n in enumerate(self.bones)}
        self.parent = [int(x) for x in g("bone_parent")]
        self.rest_head, self.rest_tail = np.asarray(g("bone_rest_head"), float), np.asarray(g("bone_rest_tail"), float)
        self.pose_head, self.pose_tail = np.asarray(g("bone_pose_head"), float), np.asarray(g("bone_pose_tail"), float)
        self.pose_quat = np.asarray(g("bone_pose_quat"), float)
        self._w = {"body": (np.asarray(g("body_w_vertex"), int), np.asarray(g("body_w_bone"), int), np.asarray(g("body_w_value"), float), len(self.rest)),
                   "garments": (np.asarray(g("garments_w_vertex"), int), np.asarray(g("garments_w_bone"), int), np.asarray(g("garments_w_value"), float), len(self.gco))}
        self.groups = {"body": [str(x) for x in g("body_groups")], "garments": [str(x) for x in g("garments_groups")]}

    def weight(self, name, mesh="body"):
        vi, bi_, val, n = self._w[mesh]
        out = np.zeros(n)
        if name in self.groups[mesh]:
            m = bi_ == self.groups[mesh].index(name)
            out[vi[m]] = val[m]
        return out

    def has(self, name):
        return name in self.bi

    def ph(self, name):
        return self.pose_head[self.bi[name]]

    def pt(self, name):
        return self.pose_tail[self.bi[name]]

    def rh(self, name):
        return self.rest_head[self.bi[name]]

    def ancestry(self, name):
        out, i = [], self.parent[self.bi[name]]
        while i >= 0:
            out.append(self.bones[i])
            i = self.parent[i]
        return out


def figures(snap) -> dict:
    present = [str(x) for x in snap["figures"]]
    return {f: Figure(snap, f) for f in FIGURES if f in present}


def _unit(v):
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _ang(a, b):
    return round(float(np.degrees(np.arccos(np.clip(_unit(np.asarray(a, float)) @ _unit(np.asarray(b, float)), -1, 1)))), 1)


# ------------------------------------------------------------------------------------------------------------------------------------------------ m04
def measure_pose(snap) -> dict:
    figs = figures(snap)
    out = {}
    orig = figs.get("original")
    for fig, F in figs.items():
        finger_names = [b for b in F.bones if any(k in b for k in FINGERS)]
        names = ["Head", "Neck", "Chest", "UpperChest", "Spine", "Hips"] + [s + k for s in ("Left", "Right") for k in ("UpperArm", "LowerArm", "Hand", "Shoulder")] + finger_names
        src = orig if orig is not None else F                             # set definitions come from the ORIGINAL's weights, for both figures
        W = {n: src.weight(n) for n in names}
        npar, nv = len(src.rest), len(F.rest)
        if nv > npar:                                                     # the candidate's added vertices are all on the two forearms
            W = {k: np.concatenate([v, np.zeros(nv - npar)]) for k, v in W.items()}
            for sd_, sg_ in (("Left", 1.0), ("Right", -1.0)):
                W[sd_ + "LowerArm"][npar:] = (sg_ * F.rest[npar:, 0] > 0).astype(float)
        elif nv < npar:
            raise ValueError("the figure %s has fewer vertices than the original the sets are defined on" % fig)
        co, tri, rest = F.co, F.tri, F.rest
        head_v = W["Head"] > 0.6
        gW = sum(F.weight(n, "garments") for n in ("Neck", "UpperChest", "Chest", "LeftShoulder", "RightShoulder"))
        collar_v = (gW > 0.6) & (F.gco[:, 2] > 1.25) if len(F.gco) else np.zeros(0, bool)
        collar_tri = F.gtri[collar_v[F.gtri].all(1)] if len(F.gtri) else F.gtri
        head_top = float(co[head_v][:, 2].max()) if head_v.any() else None
        f = {"head_top_z_m": None if head_top is None else round(head_top, 4),
             "shoulder_joint_span_mm": round(float(np.linalg.norm(F.ph("LeftUpperArm") - F.ph("RightUpperArm"))) * 1000, 1),
             "rest_shoulder_joint_span_mm": round(float(np.linalg.norm(F.rh("LeftUpperArm") - F.rh("RightUpperArm"))) * 1000, 1), "sides": {}}
        for side, sg in (("Left", 1.0), ("Right", -1.0)):
            u = _unit(F.ph(side + "LowerArm") - F.ph(side + "UpperArm"))
            fo = _unit(F.ph(side + "Hand") - F.ph(side + "LowerArm"))
            fing = sum((W[n] for n in names if n.startswith(side) and any(k in n for k in FINGERS)), np.zeros(nv))
            chain_w = W[side + "UpperArm"] + W[side + "LowerArm"] + W[side + "Hand"] + fing
            lower_v = (W[side + "LowerArm"] + W[side + "Hand"] + fing) > 0.9
            upper_v = (chain_w >= 0.5) & (W[side + "UpperArm"] > 0.45)
            Js, Je = F.rh(side + "UpperArm"), F.rh(side + "LowerArm")
            _u = (Je - Js) / np.linalg.norm(Je - Js)
            ts = (rest - Js) @ _u
            upper_geo = (ts > 0.07) & (ts < np.linalg.norm(Je - Js) - 0.03) & (np.linalg.norm((rest - Js) - np.outer(ts, _u), axis=1) < 0.095) & (sg * rest[:, 0] > 0.1) & (chain_w > 0.2)
            own = chain_w > 0.2
            ttri = tri[~own[tri].any(1)]
            oth = "Right" if side == "Left" else "Left"
            o_arm = W[oth + "UpperArm"] + W[oth + "LowerArm"] + W[oth + "Hand"]
            vreg = np.where(W["Head"] > 0.5, 0, np.where(o_arm > 0.5, 2, 1))
            regname = np.array(["head", "torso_neck_legs", "other_arm"])
            counts = np.stack([(vreg[ttri] == r).sum(1) for r in range(3)], 1) if len(ttri) else np.zeros((0, 3), int)
            freg = regname[counts.argmax(1)] if len(ttri) else np.array([], str)
            c_lower = contact(co, ttri, freg, co[lower_v]); c_upper = contact(co, ttri, freg, co[upper_v]); c_geo = contact(co, ttri, freg, co[upper_geo])
            c_collar = contact(F.gco, collar_tri, np.array(["collar"] * len(collar_tri)), co[lower_v | upper_v]) if len(collar_tri) else {}
            tips = np.array([F.pt(side + k + "Distal") for k in ("Index", "Middle", "Ring", "Little")])
            q = lambda k: [round(float(x), 6) for x in F.pose_quat[F.bi[side + k]]]
            f["sides"][side] = {
                "upper_arm_elevation_from_hanging_deg": round(float(np.degrees(np.arccos(np.clip(-u[2], -1, 1)))), 1), "upper_arm_forward_component": round(float(-u[1]), 3),
                "upper_arm_outward_component": round(float(sg * u[0]), 3), "elbow_angle_between_shafts_deg": round(float(np.degrees(np.arccos(np.clip(u @ fo, -1, 1)))), 1),
                "shoulder_joint_xyz_m": [round(float(x), 4) for x in F.ph(side + "UpperArm")], "wrist_xyz_m": [round(float(x), 4) for x in F.ph(side + "Hand")],
                "wrist_above_head_top_mm": None if head_top is None else round(float(F.ph(side + "Hand")[2] - head_top) * 1000, 1),
                "wrist_from_midline_mm (positive = own side)": round(float(sg * F.ph(side + "Hand")[0]) * 1000, 1),
                "fingertips_from_midline_mm (min, positive = own side)": round(float((sg * tips[:, 0]).min()) * 1000, 1),
                "pose_rotations_wxyz": {k: q(k) for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")},
                "contact_of_forearm_and_hand_with_the_rest_of_the_body": c_lower, "contact_of_upper_arm_with_the_rest_of_the_body": c_upper,
                "contact_of_upper_arm_BY_GEOMETRY_with_the_rest_of_the_body": c_geo,
                "arm_skin_vs_collar_surface (open surface: inside counts are indicative only)": c_collar}
        out[fig] = f
    return {"schema": POSE_SCHEMA, "figures": out}


# ------------------------------------------------------------------------------------------------------------------------------------------------ h02
def measure_hands(snap) -> dict:
    figs = figures(snap)
    rep = {"schema": HANDS_SCHEMA, "figures": {}}
    rest_skin = {}
    for fig, F in figs.items():
        nv = len(F.rest)
        out = {}
        for side, sg in (("Left", 1.0), ("Right", -1.0)):
            other = "Right" if side == "Left" else "Left"
            chain = {}
            for n in ["Hand"] + [f + s for f in FINGERS for s in ("Proximal", "Intermediate", "Distal")]:
                chain[n] = F.ancestry(side + n) if F.has(side + n) else "MISSING"
            upto = lambda c: c[:c.index(side + "Shoulder") + 1] if (side + "Shoulder") in c else c
            bad = {n: c for n, c in chain.items() if c == "MISSING" or (side + "Shoulder") not in c or any(not x.startswith(side) for x in upto(c))}
            hand_names = [side + "Hand"] + [side + f + s for f in FINGERS for s in ("Proximal", "Intermediate", "Distal")]
            own = sum((F.weight(n) for n in hand_names), np.zeros(nv))
            oth = sum((F.weight(n) for n in F.groups["body"] if n.startswith(other)), np.zeros(nv))
            hand = (own > 0.5) & (sg * F.rest[:, 0] > 0)
            rest_skin[(fig, side)] = (hand, F.rest)
            wide0 = F.rh(side + "IndexProximal") - F.rh(side + "LittleProximal"); f0 = F.rh(side + "MiddleProximal") - F.rh(side + "Hand"); t0 = F.rh(side + "ThumbProximal") - F.rh(side + "Hand")
            chir = float(np.linalg.det(np.stack([_unit(wide0), _unit(f0), _unit(t0)])))
            psign = 1.0 if chir > 0 else -1.0
            wide = F.ph(side + "IndexProximal") - F.ph(side + "LittleProximal"); fdir = F.ph(side + "MiddleProximal") - F.ph(side + "Hand")
            palm = _unit(np.cross(wide, fdir)) * psign
            fore = F.ph(side + "Hand") - F.ph(side + "LowerArm"); upper = F.ph(side + "LowerArm") - F.ph(side + "UpperArm")
            hinge = _unit(np.cross(upper, fore)) if np.linalg.norm(np.cross(_unit(upper), _unit(fore))) > 0.05 else None
            w_perp = _unit(wide - _unit(fore) * (wide @ _unit(fore)))
            roll = None if hinge is None else round(float(np.degrees(np.arctan2(np.cross(hinge, w_perp) @ _unit(fore), hinge @ w_perp))), 1)

            def cen(names_):
                m = sum((F.weight(side + n) for n in names_), np.zeros(nv))
                sel = m > 0.5
                return F.co[sel].mean(0) if sel.any() else None
            ci, cl, cm, ct, ch = cen(["IndexProximal"]), cen(["LittleProximal"]), cen(["MiddleProximal", "MiddleIntermediate"]), cen(["ThumbProximal", "ThumbIntermediate", "ThumbDistal"]), cen(["Hand"])
            skin = None
            if all(x is not None for x in (ci, cl, cm, ct, ch)):
                sw, sf = ci - cl, cm - ch
                sp = _unit(np.cross(sw, sf)) * psign
                skin = {"palm_normal": sp.round(3).tolist(), "thumb_side": _unit(sw).round(3).tolist(), "angle_to_bone_palm_normal_deg": _ang(sp, palm), "angle_to_bone_thumb_side_deg": _ang(sw, wide),
                        "thumb_skin_is_on_the_palm_side_of_the_knuckle_line": bool((ct - ch) @ sp > 0)}
            out[side] = {"ancestry_hand": chain["Hand"], "ancestry_problems (a link below the Shoulder that is not this side's)": bad,
                         "hand_skin_vertices": int(hand.sum()), "hand_skin_on_the_wrong_side_of_the_body": int(((own > 0.5) & (sg * F.rest[:, 0] <= 0)).sum()),
                         "hand_skin_max_weight_on_the_other_sides_bones": round(float(oth[hand].max()) if hand.any() else 0.0, 6),
                         "rest_chirality_det": round(chir, 3), "palm_normal": palm.round(3).tolist(), "thumb_side": _unit(wide).round(3).tolist(), "finger_direction": _unit(fdir).round(3).tolist(),
                         "forearm_direction": _unit(fore).round(3).tolist(), "hand_roll_about_the_forearm_from_the_elbow_hinge_deg": roll, "from_posed_skin": skin,
                         "pose_rotation_wxyz": {k: [round(float(x), 5) for x in F.pose_quat[F.bi[side + k]]] for k in ("Shoulder", "UpperArm", "LowerArm", "Hand")}}
        rep["figures"][fig] = out
    if "original" in rep["figures"] and "candidate" in rep["figures"]:
        cmp_ = {}
        for side in ("Left", "Right"):
            o, c = rep["figures"]["original"][side], rep["figures"]["candidate"][side]
            d = {"palm_normal_angle_deg": _ang(o["palm_normal"], c["palm_normal"]), "thumb_side_angle_deg": _ang(o["thumb_side"], c["thumb_side"]),
                 "finger_direction_angle_deg": _ang(o["finger_direction"], c["finger_direction"]), "forearm_direction_angle_deg": _ang(o["forearm_direction"], c["forearm_direction"]),
                 "same_rest_chirality_sign": bool(o["rest_chirality_det"] * c["rest_chirality_det"] > 0)}
            ro_, rc_ = o["hand_roll_about_the_forearm_from_the_elbow_hinge_deg"], c["hand_roll_about_the_forearm_from_the_elbow_hinge_deg"]
            if ro_ is not None and rc_ is not None:
                d["hand_roll_difference_deg"] = round((rc_ - ro_ + 180) % 360 - 180, 1)
            (ho, ro), (hc, rc) = rest_skin[("original", side)], rest_skin[("candidate", side)]
            both = ho & hc[:len(ho)] if len(hc) >= len(ho) else None
            if both is not None and both.sum() >= 4:
                A, B = ro[both], rc[:len(ho)][both]
                a0, b0 = A.mean(0), B.mean(0)
                U, S_, Vt = np.linalg.svd((A - a0).T @ (B - b0))
                dsign = float(np.sign(np.linalg.det(Vt.T @ U.T)))
                R = Vt.T @ np.diag([1, 1, dsign]) @ U.T
                res = np.linalg.norm((A - a0) @ R.T + b0 - B, axis=1)
                d["rest_hand_skin_original_to_candidate"] = {"vertices": int(both.sum()), "best_fit_is_a_rotation_not_a_mirror": bool(dsign > 0),
                                                             "rotation_angle_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))), 2), "max_residual_mm": round(float(res.max()) * 1000, 3)}
            cmp_[side] = d
        rep["candidate_against_original"] = cmp_
    mir = lambda v: np.array([-v[0], v[1], v[2]])
    for fig in rep["figures"]:
        L, R_ = rep["figures"][fig]["Left"], rep["figures"][fig]["Right"]
        rep["%s_left_against_mirrored_right" % fig] = {"palm_normal_angle_deg": _ang(L["palm_normal"], mir(R_["palm_normal"])), "thumb_side_angle_deg": _ang(L["thumb_side"], mir(R_["thumb_side"])),
                                                       "finger_direction_angle_deg": _ang(L["finger_direction"], mir(R_["finger_direction"])), "opposite_chirality": bool(L["rest_chirality_det"] * R_["rest_chirality_det"] < 0)}
    return rep
