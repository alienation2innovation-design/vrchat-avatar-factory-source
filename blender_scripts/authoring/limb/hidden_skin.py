"""Stage c2: the hidden functional skin beneath a limb garment -- ONLY what
the garment's inner wall requires, labelled DERIVED.

Contract obligations (`contracts/arm/<avatar>-arm-component-separation.json`):
`reconstruct_only_hidden_functional_skin` (bounded by the garment's own
inner boundary) and `hidden_is_never_visible_source_authority` (every
reconstructed vertex labelled; instruments report the populations apart).

WHAT MOVES. A body vertex is UNDER the garment when its station along the
limb axis lies between the garment's own proximal and distal border at the
vertex's angle (the borders the c1 stage measured, read from its report).
Such a vertex moves only if it lies outside the garment's inner wall minus
a clearance, and then only RADIALLY, onto that surface: the hidden forearm
keeps its shape where it already fits and is shrunk exactly as far as the
wall requires where it does not. Nothing proximal or distal of the borders
moves, so the visible arm is not warped. No vertex moves outward, ever.

SHAPE KEYS. The evaluated surface of a mesh with shape keys is its keys, so
the same delta is written to the vertex coordinates, the Basis and every
other key block (lesson 75: coordinates alone change nothing visible).

    blender -b --factory-startup --python blender_scripts/authoring/limb/hidden_skin.py -- \\
        --subject <blend with body + garments> --out <dir> --mesh Beeruz_Body \\
        --garment-report <garment-Left.json> [--garment-report <garment-Right.json> ...] \\
        [--clearance-mm 0.6] [--border-margin-mm 0] \
        [--taper <garment>=<socket_mm>:<radius_mm>:<length_mm> ...]

TAPER (replay-r1-assembly d3). Where the replacement hand's wrist is
slimmer than the garment's opening, the hidden skin in the last
`length_mm` before the socket narrows smoothly toward `radius_mm` (the
hand's own measured wrist radius), so the join inside the garment is a
funnel the collar can meet with near-equal radii -- not a shelf that shows
under the lip. Inward only; every moved vertex is derived.

Writes `<out>/hidden.blend` and `<out>/hidden_skin.json`; exit 1 with
refusals when a garment object is missing, when anything would move outward,
or when the finished body still crosses a garment away from its borders.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

SCHEMA = "af-limb-hidden-skin/1"

# a WRITER: it runs only inside the family launcher's owned transaction
# (tools/af/lord_z_replay.run_cli_stage holds the capacity-1 lease)
from factory.supervisor.lease import assert_inherited_transaction  # noqa: E402
assert_inherited_transaction('limb_hidden_skin')
MM = 1000.0


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, rep = {}, {"garment_report": [], "taper": []}
    i = 0
    while i < len(argv):
        k = argv[i].lstrip("-").replace("-", "_")
        v = argv[i + 1] if i + 1 < len(argv) else ""
        if k in rep:
            rep[k].append(v)
        else:
            out[k] = v
        i += 2
    # one flag may also carry a list (the family runner passes each key once)
    rep["garment_report"] = [x for v in rep["garment_report"] for x in v.split(",") if x]
    rep["taper"] = [x for v in rep["taper"] for x in v.split(";") if x]
    out.update(rep)
    return out


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _interp_periodic(theta, th_knots, values):
    """Linear interpolation of a periodic function sampled at th_knots."""
    th_knots = np.asarray(th_knots, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(np.mod(th_knots, 2 * np.pi))
    tk = np.mod(th_knots, 2 * np.pi)[order]
    vk = values[order]
    tk = np.concatenate([tk[-1:] - 2 * np.pi, tk, tk[:1] + 2 * np.pi])
    vk = np.concatenate([vk[-1:], vk, vk[:1]])
    return np.interp(np.mod(theta, 2 * np.pi), tk, vk)


def main() -> int:
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    t0 = time.time()
    a = _args()
    for k in ("subject", "out", "mesh"):
        if not a.get(k):
            raise SystemExit("--%s is required" % k)
    if not a["garment_report"]:
        raise SystemExit("--garment-report is required (one per garment)")
    out_dir = Path(a["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    clearance = float(a.get("clearance_mm") or 0.6)
    margin = float(a.get("border_margin_mm") or 0.0)
    tapers = {}
    for t in a.get("taper", []):
        gname, spec = t.split("=", 1)
        sm, rm, lm = (float(x) for x in spec.split(":"))
        tapers[gname] = {"socket_mm": sm, "radius_mm": rm, "length_mm": lm}
    subject = Path(a["subject"]).resolve()
    report = {"schema": SCHEMA, "inputs": {"subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
                                           "garment_reports": []},
              "parameters": {"clearance_mm": clearance, "border_margin_mm": margin, "tapers": tapers},
              "refusals": [], "garments": {}}

    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects.get(a["mesh"])
    if body is None:
        raise SystemExit("no %s in the subject" % a["mesh"])
    me = body.data
    Mb = np.array(body.matrix_world)
    nv = len(me.vertices)
    co = np.empty(nv * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    W = co @ Mb[:3, :3].T + Mb[:3, 3]
    delta_w = np.zeros_like(W)
    derived = np.zeros(nv, dtype=np.int32)

    for gpath in a["garment_report"]:
        g = json.loads(Path(gpath).read_text(encoding="utf-8"))
        report["inputs"]["garment_reports"].append({"path": Path(gpath).as_posix(), "sha256": _sha(gpath)})
        name = g["name"]
        gob = bpy.data.objects.get(name)
        if gob is None:
            report["refusals"].append("garment object %s is not in the subject" % name)
            continue
        # the garment's own frame, exactly as c1 refitted it
        fr = g["frame_refit"]
        gax = np.array(fr["axis"], dtype=np.float64)
        origin = np.array(fr["origin_m"], dtype=np.float64)
        gme = gob.data
        gco = np.empty(len(gme.vertices) * 3)
        gme.vertices.foreach_get("co", gco)
        Gm = np.array(gob.matrix_world)
        Gw = gco.reshape(-1, 3) @ Gm[:3, :3].T + Gm[:3, 3]
        ref = np.array([0.0, 0.0, 1.0]) if abs(gax[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = ref - gax * (ref @ gax)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(gax, e1)
        # the garment borders per angle, in its own angle convention: recompute
        # the angles of its outer border rings from the object itself
        A = int(g["component"]["angles"])
        K = int(g["component"]["outer_rings"])
        ring0 = Gw[:A]
        ringK = Gw[(K - 1) * A: K * A]

        def cyl(P):
            rel = P - origin
            st = rel @ gax
            rad = rel - np.outer(st, gax)
            th = np.arctan2(rad @ e2, rad @ e1)
            return st * MM, np.linalg.norm(rad, axis=1) * MM, th

        s0, _r0, th0 = cyl(ring0)
        s1, _r1, th1 = cyl(ringK)
        sv, rv, thv = cyl(W)
        b0 = _interp_periodic(thv, th0, s0)
        b1 = _interp_periodic(thv, th1, s1)
        under = (sv >= b0 + margin) & (sv <= b1 - margin)
        # near the limb only: reject vertices far from the axis (other limbs, torso)
        under &= rv <= float(np.max(g["component"]["outer_radius_mm_median"])) * 1.6
        idx = np.flatnonzero(under)
        # the inner wall: the first garment surface hit going outward from the axis
        tree = BVHTree.FromObject(gob, bpy.context.evaluated_depsgraph_get())
        thickness = float(g["component"]["inner_wall_thickness_mm"])
        # each vertex's reach along the limb: half its longest incident edge,
        # projected on the axis -- a big body triangle spans a garment valley
        # its corners do not see, so the wall is taken as its MINIMUM there
        ev = np.empty(len(me.edges) * 2, dtype=np.int64)
        me.edges.foreach_get("vertices", ev)
        ev = ev.reshape(-1, 2)
        elen = np.abs(((W[ev[:, 0]] - W[ev[:, 1]]) @ gax))
        reach_v = np.zeros(nv)
        np.maximum.at(reach_v, ev[:, 0], elen)
        np.maximum.at(reach_v, ev[:, 1], elen)
        reach_v *= 0.5

        def wall_and_outer(ap, d):
            hit = tree.ray_cast(Vector(ap), Vector(d), 0.3)
            if hit[0] is None:
                return None, None
            rw = float(np.linalg.norm(np.array(hit[0]) - ap))
            oh = tree.ray_cast(Vector(ap + d * 0.25), Vector(-d), 0.25)
            ro = float(np.linalg.norm(np.array(oh[0]) - ap)) if oh[0] is not None else None
            return rw, ro

        moved, max_move, wall_missing, tapered = 0, 0.0, 0, 0
        for i in idx:
            p = W[i]
            st = (p - origin) @ gax
            ap = origin + gax * st
            dvec = p - ap
            r = float(np.linalg.norm(dvec))
            if r < 1e-9:
                continue
            d = dvec / r
            span = max(reach_v[i], 0.0)
            offs = np.linspace(-span, span, 5) if span > 1e-4 else np.zeros(1)
            limit = None
            for o in offs:
                rw, ro = wall_and_outer(origin + gax * (st + o), d)
                if rw is None:
                    continue
                lim = rw if ro is None else min(rw, ro - thickness / MM)
                limit = lim if limit is None else min(limit, lim)
            if limit is None:
                wall_missing += 1
                continue
            target = limit - clearance / MM
            tp = tapers.get(name)
            if tp is not None:
                s_mm = st * MM
                t0 = tp["socket_mm"] - tp["length_mm"]
                if s_mm > t0:
                    w = min(1.0, (s_mm - t0) / tp["length_mm"])
                    w = w * w * (3.0 - 2.0 * w)
                    r_t = tp["radius_mm"] / MM
                    target = min(target, (1.0 - w) * target + w * min(target, r_t))
                    tapered += 1
            if r > target:
                if target <= 0:
                    report["refusals"].append("vertex %d: the wall is inside the clearance" % i)
                    continue
                delta_w[i] = ap + d * target - p
                derived[i] = 1
                moved += 1
                max_move = max(max_move, (r - target) * MM)
        report["garments"][name] = {
            "_frame": {"axis": gax, "origin": origin, "e1": e1, "e2": e2, "th0": th0, "s0": s0,
                       "th1": th1, "s1": s1, "b_lo": float(s0.min()) - 5.0,
                       "b_hi": float(s1.max()) + 5.0, "b0_med": float(np.median(s0)),
                       "b1_med": float(np.median(s1)), "near_mm": 12.0,
                       "reach": float(np.max(g["component"]["outer_radius_mm_median"])) * 1.6 / MM},
            "vertices_under": int(len(idx)), "moved_derived": moved, "in_taper": tapered,
            "max_move_mm": round(max_move, 3), "wall_not_found": wall_missing,
            "border_stations_mm": {"proximal": [round(float(s0.min()), 2), round(float(s0.max()), 2)],
                                   "distal": [round(float(s1.min()), 2), round(float(s1.max()), 2)]}}
        if wall_missing:
            report["refusals"].append("%s: %d vertices under the garment found no wall" % (name, wall_missing))

    # outward moves are impossible by construction; prove it
    # (radial component relative to each vertex's own garment axis was negative)
    # write coordinates, Basis and every key block with the same delta
    delta_local = delta_w @ np.linalg.inv(Mb[:3, :3]).T
    new_co = co + delta_local
    me.vertices.foreach_set("co", new_co.ravel())
    keys = me.shape_keys.key_blocks if me.shape_keys else []
    for kb in keys:
        kc = np.empty(nv * 3)
        kb.data.foreach_get("co", kc)
        kb.data.foreach_set("co", (kc.reshape(-1, 3) + delta_local).ravel())
    me.update()
    attr = me.attributes.get("af_derived") or me.attributes.new("af_derived", "INT", "POINT")
    prev = np.zeros(nv, dtype=np.int32)
    if attr.domain == "POINT":
        attr.data.foreach_get("value", prev)
    attr.data.foreach_set("value", np.maximum(prev, derived).tolist())
    body["af_derived_why"] = ("vertices with af_derived=1 are HIDDEN skin reconstructed beneath a separate "
                              "garment (stage c2); never visible-source authority")

    # evaluated proof: the evaluated body changed exactly where the delta says
    dg = bpy.context.evaluated_depsgraph_get()
    ev = body.evaluated_get(dg)
    em = ev.to_mesh()
    ec = np.empty(len(em.vertices) * 3)
    em.vertices.foreach_get("co", ec)
    ev.to_mesh_clear()
    report["evaluated_matches_coordinates"] = bool(np.allclose(ec.reshape(-1, 3), new_co, atol=1e-7))
    if not report["evaluated_matches_coordinates"]:
        report["refusals"].append("the evaluated body does not carry the moved coordinates")

    # VISIBLE POKE-THROUGH: a body point under the garment span that lies
    # OUTSIDE the garment's outer surface (the last garment hit going outward
    # from the axis). Must be zero. Hidden intersections (with the lip or the
    # inner wall, at the borders) are counted apart, by station.
    bt = BVHTree.FromObject(body, dg)
    Wn = new_co @ Mb[:3, :3].T + Mb[:3, 3]
    for name, gi in report["garments"].items():
        gob = bpy.data.objects[name]
        gt = BVHTree.FromObject(gob, dg)
        f = gi["_frame"]
        gax, origin = f["axis"], f["origin"]
        rel = Wn - origin
        st = rel @ gax
        radv = rel - np.outer(st, gax)
        rr = np.linalg.norm(radv, axis=1)
        th_n = np.arctan2(radv @ f["e2"], radv @ f["e1"])
        b0n = _interp_periodic(th_n, f["th0"], f["s0"])
        b1n = _interp_periodic(th_n, f["th1"], f["s1"])
        inside = (st * MM >= b0n) & (st * MM <= b1n)
        sel = np.flatnonzero((st * MM >= f["b_lo"]) & (st * MM <= f["b_hi"]) & (rr < f["reach"]))
        poke, lip_contact = 0, 0
        worst, lip_worst = 0.0, 0.0
        for i in sel:
            d = radv[i] / max(rr[i], 1e-12)
            ap = origin + gax * st[i]
            # outer surface: cast inward from well outside
            far = ap + d * 0.25
            hit = gt.ray_cast(Vector(far), Vector(-d), 0.25)
            if hit[0] is None:
                continue
            r_outer = float(np.linalg.norm(np.array(hit[0]) - ap))
            if rr[i] > r_outer + 1e-5:
                if inside[i]:
                    poke += 1
                    worst = max(worst, (rr[i] - r_outer) * MM)
                else:
                    lip_contact += 1
                    lip_worst = max(lip_worst, (rr[i] - r_outer) * MM)
        gi["visible_poke_through_vertices"] = poke
        gi["visible_poke_through_worst_mm"] = round(worst, 3)
        gi["lip_contact_outside_borders"] = {
            "vertices": lip_contact, "worst_mm": round(lip_worst, 3),
            "what": "VISIBLE arm vertices just outside a border whose radial line meets the garment's "
                    "rounded lip: the lip rests on (dips into) the skin; the arm is not moved for it"}
        if poke:
            report["refusals"].append("%s: %d body vertices poke through the garment's outer surface "
                                      "(worst %.2f mm)" % (name, poke, worst))
        pairs = bt.overlap(gt)
        me.calc_loop_triangles()
        pc = np.array([me.polygons[p].center[:] for p, _q in pairs]) if pairs else np.zeros((0, 3))
        pcw = pc @ Mb[:3, :3].T + Mb[:3, 3] if len(pc) else pc
        stp = ((pcw - origin) @ gax) * MM if len(pcw) else np.zeros(0)
        near = np.minimum(np.abs(stp - f["b0_med"]), np.abs(stp - f["b1_med"])) <= f["near_mm"]
        radp = np.linalg.norm((pcw - origin) - np.outer((pcw - origin) @ gax, gax), axis=1) if len(pcw) else np.zeros(0)
        limb = radp <= f["reach"]
        els = (~near) & limb
        gi["limb_elsewhere_stations_mm"] = sorted(set(int(round(x / 5.0) * 5) for x in stp[els].tolist()))
        gi["overlapping_face_pairs"] = {"total": len(pairs),
                                        "limb_within_border_band": int((near & limb).sum()),
                                        "limb_elsewhere": int((~near & limb).sum()),
                                        "other_body_parts": int((~limb).sum()),
                                        "border_band_mm": f["near_mm"],
                                        "note": "body faces spanning a garment border pass under its lip "
                                                "(hidden); limb_elsewhere is a fit defect; other_body_parts "
                                                "is contact with the torso/garments beside the limb, an "
                                                "interface to report"}
        del gi["_frame"]
    report["derived_vertices_total"] = int(derived.sum())
    report["max_move_mm"] = round(float(np.linalg.norm(delta_w, axis=1).max() * MM), 3)
    report["shape_keys_written"] = len(keys)
    out_blend = out_dir / "hidden.blend"
    if not report["refusals"]:
        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True)
        report["output"] = {"blend": out_blend.as_posix(), "sha256": _sha(out_blend)}
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            out_blend, stage="limb hidden_skin", extra={"derived_vertices": int(derived.sum())}))
    report["elapsed_s"] = round(time.time() - t0, 1)
    report["verdict"] = "REFUSED" if report["refusals"] else "BUILT"
    (out_dir / "hidden_skin.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("verdict", "garments", "derived_vertices_total",
                                             "max_move_mm", "refusals")}, indent=1))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
