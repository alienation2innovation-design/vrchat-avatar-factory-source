"""Shared deterministic region selection for the explicit-retopology writers (interface preparation and the region retopology itself select identically).  Requires bpy/bmesh."""
import math

import numpy as np


def select_region(bm, R, info, origin, axis, u, w, log=print):
    """Faces of the declared region and the protected (clean lower-loop) vertices.  Raises SystemExit on a refusal."""
    name = R["name"]
    lo, hi = np.array(R["box"][0]), np.array(R["box"][1])

    def inbox(p):
        return bool(np.all(p >= lo - 1e-9) and np.all(p <= hi + 1e-9))

    bm.normal_update()

    def fcentre(f):
        return np.array(f.calc_center_median()[:])

    t1_pts = R.get("t1_by_angle")                                # [[angle_deg, t1], ...]: the head-side limit may vary around the axis (low at the sides and chin, higher where the surface is near-horizontal)
    if t1_pts:
        ang_x = np.array([p[0] for p in t1_pts], float)
        ang_y = np.array([p[1] for p in t1_pts], float)
        order_ = np.argsort(ang_x)
        ang_x, ang_y = ang_x[order_], ang_y[order_]
    ref_u = np.cross(axis, np.array([0, 0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0, 0]))
    ref_u /= np.linalg.norm(ref_u)
    ref_w = np.cross(axis, ref_u)

    def in_mask(f):
        c = fcentre(f)
        t = (c - origin) @ axis
        rv = c - origin - t * axis
        r = np.linalg.norm(rv)
        t1 = R["t1"]
        if t1_pts:
            t1 = float(np.interp(math.degrees(math.atan2(rv @ ref_w, rv @ ref_u)) % 360.0, ang_x, ang_y, period=360.0))
        return R["t0"] <= t <= t1 and r < R["rmax"] and (not R.get("side") or c[0] * R["side"] > R.get("xmin", 0.0))

    def edge_loop_through(e0):
        """closed EDGE LOOP through e0: at every valence-4 vertex continue to the edge that shares no face with the incoming one; None if it meets a pole or does not close"""
        a, b = e0.verts
        loop_v, loop_e, cur_e, cur_v = [a], [e0], e0, b
        while len(loop_v) < 700:
            if cur_v is loop_v[0]:
                return loop_v, loop_e
            loop_v.append(cur_v)
            if len(cur_v.link_edges) != 4:
                return None
            fs = set(cur_e.link_faces)
            nxt = [e for e in cur_v.link_edges if e is not cur_e and not (set(e.link_faces) & fs)]
            if len(nxt) != 1:
                return None
            cur_e = nxt[0]
            loop_e.append(cur_e)
            cur_v = cur_e.other_vert(cur_v)
        return None

    sel = []
    protected_verts = set()
    if R.get("lower_loop_mean_z") is not None:
        # CLEAN LOWER INTERFACE: cut along an existing regular edge loop of the neck instead of a plane that stair-steps across tilted rows.  Candidates are closed regular loops winding the axis;
        # the one whose mean height is nearest `lower_loop_mean_z` is the interface, and the region is everything above it (inside the declared mask), flooded across non-loop edges only.
        tz = R["lower_loop_mean_z"]
        cands, seen_e = [], set()
        tried = closed = 0
        for e in bm.edges:
            if e in seen_e or len(e.link_faces) != 2:
                continue
            m = (np.array(e.verts[0].co[:]) + np.array(e.verts[1].co[:])) / 2
            tm = (m - origin) @ axis
            if abs(tm - tz) > R.get("lower_loop_search", 0.02) or np.linalg.norm(m - origin - tm * axis) > R["rmax"]:
                continue
            got = edge_loop_through(e)
            tried += 1
            if got is None:
                continue
            closed += 1
            lv, le = got
            seen_e.update(le)
            P = np.array([v.co[:] for v in lv])
            ang = np.arctan2((P - origin) @ w, (P - origin) @ u)
            wind = abs(np.diff(np.unwrap(np.r_[ang, ang[0]])).sum()) / (2 * math.pi)
            if wind > 0.9 and 60 <= len(lv) <= 500:
                cands.append((abs(float(((P - origin) @ axis).mean()) - tz), lv, le))
        log("edge-loop search", {"tried": tried, "closed": closed, "winding_candidates": len(cands)})
        if not cands:
            raise SystemExit(f"REFUSED region {name}: no closed regular edge loop winds the axis near {tz}")
        cands.sort(key=lambda c: c[0])
        _, lv, le = cands[0]
        barrier = set(le)
        protected_verts = set(lv)
        zloop = float(np.mean([((np.array(v.co[:]) - origin) @ axis) for v in lv]))
        info["lower_edge_loop"] = {"vertices": len(lv), "mean_axial": round(zloop, 5), "candidates": len(cands)}
        seeds = []
        for e in le:
            hi_f = max(e.link_faces, key=lambda f: float((fcentre(f) - origin) @ axis))
            seeds.append(hi_f)
        sel_set, stack = set(), list(seeds)
        while stack:
            f = stack.pop()
            if f in sel_set or not in_mask(f):
                continue
            sel_set.add(f)
            for e in f.edges:
                if e in barrier:
                    continue
                for g in e.link_faces:
                    if g is not f and g not in sel_set:
                        stack.append(g)
        if any(float((fcentre(f) - origin) @ axis) < zloop - 0.03 for f in sel_set):
            raise SystemExit(f"REFUSED region {name}: the flood below the lower edge loop leaked")
        sel = list(sel_set)
    else:
        sel = [f for f in bm.faces if in_mask(f)]
    # grow the deleted set over DEFECTIVE survivor faces next to the interface (slivers / folded faces): the interface must sit on clean surviving surface
    for pass_ in range(int(R.get("grow_over_defects", 0))):
        sel_set = set(sel)
        bv = {v for f in sel_set for v in f.verts if any(g not in sel_set for g in v.link_faces)}
        ring = {g for v in bv for g in v.link_faces if g not in sel_set}
        bad = set()
        for g in ring:
            ns = [h for e in g.edges for h in e.link_faces if h is not g and h not in sel_set]
            if any(math.degrees(math.acos(max(-1.0, min(1.0, g.normal.dot(h.normal))))) > R.get("defect_dihedral_deg", 45.0) for h in ns):
                bad.add(g)
        if not bad:
            break
        info.setdefault("grown_over_defects", []).append(len(bad))
        sel = list(sel_set | bad)
    # PRUNE TEETH: a surviving face that pokes into the removed region (three of its edges border the selection, or two opposite ones) makes the interface loop double back, and no ring can
    # meet it without folding over the survivor.  Remove such faces from the survivors until the boundary is a simple stair.
    pruned_total = 0
    for _ in range(int(R.get("prune_teeth", 0))):
        sel_set = set(sel)
        ring = {g for f in sel_set for e in f.edges for g in e.link_faces if g not in sel_set}
        tooth = set()
        for g in ring:
            flags = [any(h in sel_set for h in e.link_faces if h is not g) for e in g.edges]
            n_in = sum(flags)
            if (len(flags) == 4 and (n_in >= 3 or (n_in == 2 and flags[0] == flags[2]))) or (len(flags) == 3 and n_in >= 2) or (len(flags) > 4 and n_in >= len(flags) - 1):
                tooth.add(g)
            elif any(lp.calc_angle() < math.radians(R.get("min_corner_deg", 60.0)) and any(h in sel_set for h in lp.vert.link_faces) for lp in g.loops):
                tooth.add(g)                                   # an ACUTE survivor corner at the interface leaves the new region wrapping more than 270 degrees there: the new faces fold over it
        tooth = {g for g in tooth if not (set(g.verts) & protected_verts)}                  # the clean lower edge loop is never eroded
        tooth = {g for g in tooth if all(inbox(np.array(v.co[:])) for v in g.verts)}          # never prune out of the declared box
        if not tooth:
            break
        info.setdefault("teeth_per_pass", []).append(len(tooth))
        pruned_total += len(tooth)
        sel = list(sel_set | tooth)
    if pruned_total:
        info["teeth_removed_from_survivors"] = pruned_total
    if [f for f in sel if not all(inbox(np.array(v.co[:])) for v in f.verts)]:
        raise SystemExit(f"REFUSED region {name}: selected faces leave the declared box")
    return sel, protected_verts
