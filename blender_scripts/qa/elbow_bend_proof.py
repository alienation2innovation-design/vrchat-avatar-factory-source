"""Blender bend proof for an elbow relocation: matched BEFORE / AFTER bends at
EQUAL ABSOLUTE FLEXION, on the evaluated skinned surface.

    blender -b --factory-startup --python blender_scripts/qa/elbow_bend_proof.py -- \\
        --baseline <rigged.blend> --candidate <rigged.blend> --out <dir> \\
        --flex 60,90,120 --garments Left:LeftForearmCuff,Right:RightForearmCuff [--mesh Beeruz_Body]

READ-ONLY on both files (nothing is saved). Per file, per side, per absolute
flexion A (the angle between the UpperArm direction and the forearm direction
after posing -- the same A in both files; the LowerArm bone is rotated about
the bind hinge cross(upper, forearm) through its own head by A - bind bend):

  * the deformation boundary on ONE ruler (the baseline's rest arm polyline,
    identical in both files because the rest surface is): the arc station where
    the skin first leaves the rigid UpperArm (onset) and where it has reached
    the rigid forearm motion (done), bins of `--bin-mm`, vertices within
    `--capsule-mm` of the arm;
  * the straight (unbending) length from the shoulder, the joint's station,
    the cuff's proximal rim station and the clearance rim - done;
  * the cuff's own rigidity (deviation of its posed vertices from the rigid
    forearm motion), and the edge stretch ratio of the body in the zone;
  * clay renders from the bind hinge axis at matched cameras, with the
    joints and bones drawn on top.

The neutral surface is not touched here; `elbow_relocate.json` proves it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from factory.limbs import elbowmove as EM   # noqa: E402


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _evaluated(bpy, ob):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    ev.to_mesh_clear()
    M = np.array(ob.matrix_world)
    return co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]


def _edges(ob):
    me = ob.data
    e = np.empty(len(me.edges) * 2, dtype=np.int64)
    me.edges.foreach_get("vertices", e)
    return e.reshape(-1, 2)


def _rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * (K @ K)


def _zone(bins, key):
    """(onset, done) from bins [(centre, n, frac_rigid_upper, frac_rigid_fore)]."""
    onset = next((c for c, n, fu, ff in bins if n >= 3 and fu < 0.5), None)
    done = None
    if onset is not None:
        tail = [(c, n, ff) for c, n, fu, ff in bins if c >= onset and n >= 3]
        for k, (c, n, ff) in enumerate(tail):
            if all(x[2] >= 0.5 for x in tail[k:]):
                done = c
                break
    return onset, done


def measure(bpy, path, a, ref):
    """ref = {side: (U, L0, H)} the baseline rest joints, the common ruler."""
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = bpy.data.objects[a.get("mesh") or "Beeruz_Body"]
    garments = dict(x.split(":") for x in (a.get("garments") or "").split(",") if x)
    flex = [float(x) for x in (a.get("flex") or "60,90,120").split(",")]
    step = float(a.get("bin_mm") or 8.0) / 1000.0
    cap = float(a.get("capsule_mm") or 110.0) / 1000.0
    M = np.array(arm.matrix_world)
    w = lambda v: M[:3, :3] @ np.array(v) + M[:3, 3]                          # noqa: E731
    res = {"file": Path(path).as_posix(), "sides": {}}
    rest_body = _evaluated(bpy, body)
    E = _edges(body)
    rest_g = {g: _evaluated(bpy, bpy.data.objects[g]) for g in garments.values()}
    for side in ("Left", "Right"):
        up, lo, ha = side + "UpperArm", side + "LowerArm", side + "Hand"
        U, L, H = (w(arm.data.bones[n].head_local) for n in (up, lo, ha))
        u, f = (L - U), (H - L)
        lu, lf = np.linalg.norm(u), np.linalg.norm(f)
        u, f = u / lu, f / lf
        bind = float(np.degrees(np.arccos(np.clip(u @ f, -1, 1))))
        hinge = np.cross(u, f)
        hinge /= np.linalg.norm(hinge)
        U0, L0, H0 = ref[side]
        s_rest, d_rest = EM.arm_station(rest_body, U0, L0, H0)
        mask = (d_rest <= cap) & (s_rest >= 0.0) & (s_rest <= np.linalg.norm(L0 - U0) + np.linalg.norm(H0 - L0))
        gname = next((g for sd, g in garments.items() if sd == side), None)
        sg = None
        if gname:
            sg, dg = EM.arm_station(rest_g[gname], U0, L0, H0)
            sg_m = sg[dg <= cap * 1.6]
        rim = float(sg_m.min()) if gname and len(sg_m) else None
        srec = {"joints_world_m": {"shoulder": U.round(5).tolist(), "elbow": L.round(5).tolist(), "wrist": H.round(5).tolist()},
                "upper_mm": round(float(lu) * 1000, 2), "lower_mm": round(float(lf) * 1000, 2),
                "bind_bend_deg": round(bind, 3), "elbow_station_mm": round(float(np.linalg.norm(L - U)) * 1000, 2),
                "cuff_rim_station_mm": None if rim is None else round(rim * 1000, 2), "flex": {}}
        pb = arm.pose.bones[lo]
        pb.rotation_mode = "QUATERNION"
        Rw = M[:3, :3] @ np.array(arm.data.bones[lo].matrix_local)[:3, :3]
        Rw = Rw / np.linalg.norm(Rw, axis=0)
        for A in flex:
            d = A - bind
            ax_local = Rw.T @ hinge
            q = np.sin(np.radians(d) / 2) * ax_local
            pb.rotation_quaternion = (float(np.cos(np.radians(d) / 2)), *[float(x) for x in q])
            bpy.context.view_layer.update()
            P = _evaluated(bpy, body)
            R = _rot(hinge, d)
            Pf = L + (rest_body - L) @ R.T
            dev_up = np.linalg.norm(P - rest_body, axis=1)
            dev_fo = np.linalg.norm(P - Pf, axis=1)
            edges = np.arange(0.0, float(np.linalg.norm(L0 - U0) + np.linalg.norm(H0 - L0)) + step, step)
            sb = s_rest[mask]
            rec = {}
            for tol, tag in ((0.001, "1mm"), (0.005, "5mm")):
                bu, bf = dev_up[mask] <= tol, dev_fo[mask] <= tol
                bins = []
                for x0, x1 in zip(edges[:-1], edges[1:]):
                    m = (sb >= x0) & (sb < x1)
                    bins.append((0.5 * (x0 + x1), int(m.sum()), float(bu[m].mean()) if m.any() else np.nan,
                                 float(bf[m].mean()) if m.any() else np.nan))
                onset, done = _zone(bins, None)
                rec["onset_station_mm@" + tag] = None if onset is None else round(onset * 1000, 1)
                rec["done_station_mm@" + tag] = None if done is None else round(done * 1000, 1)
                if tag == "5mm":
                    o5, d5 = onset, done
                    rec["zone_length_mm@5mm"] = None if (onset is None or done is None) else round((done - onset) * 1000, 1)
                    if rim is not None and done is not None:
                        rec["cuff_clearance_done_to_rim_mm@5mm"] = round((rim - done) * 1000, 1)
                        rec["zone_under_cuff_fraction@5mm"] = round(float(np.clip((done - max(onset, rim)) / max(done - onset, 1e-9), 0, 1)), 3)
                else:
                    onset1, done1 = onset, done
            onset, done = onset1, done1
            # edge stretch of the body inside the zone
            inz = mask & (s_rest >= (onset or 0) - step) & (s_rest <= (done or 1e9) + step)
            em = inz[E[:, 0]] & inz[E[:, 1]]
            l0 = np.linalg.norm(rest_body[E[em, 0]] - rest_body[E[em, 1]], axis=1)
            l1 = np.linalg.norm(P[E[em, 0]] - P[E[em, 1]], axis=1)
            ok = l0 > 1e-6
            r = l1[ok] / l0[ok]
            rec["edge_stretch_ratio_p1_p99"] = [round(float(np.percentile(r, 1)), 3), round(float(np.percentile(r, 99)), 3)] if len(r) else None
            if gname:
                Pg = _evaluated(bpy, bpy.data.objects[gname])
                Pgf = L + (rest_g[gname] - L) @ R.T
                sel = dg <= cap * 1.6
                dv = np.linalg.norm(Pg[sel] - Pgf[sel], axis=1)
                rec["cuff_deviation_from_rigid_forearm_mm_p95_max"] = [round(float(np.percentile(dv, 95)) * 1000, 2), round(float(dv.max()) * 1000, 2)]
            srec["flex"][str(int(A))] = rec
            if a.get("render_dir"):
                _render(bpy, Path(a["render_dir"]), Path(path).parent.name + "_" + side + "_%d" % A, hinge, L0, arm, (U, L, H), (U0, L0, H0), body, list(garments.values()))
        pb.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)
        res["sides"][side] = srec
    return res


def _render(bpy, outdir, name, hinge, centre, arm, joints, ref, body, gnames):
    from mathutils import Vector
    outdir.mkdir(parents=True, exist_ok=True)
    scn = bpy.context.scene
    scn.render.engine = "BLENDER_WORKBENCH"
    scn.render.resolution_x, scn.render.resolution_y = 1000, 800
    scn.display.shading.light = "STUDIO"
    scn.display.shading.color_type = "OBJECT"
    scn.display.shading.background_type = "VIEWPORT"
    scn.display.shading.background_color = (0.92, 0.92, 0.92)
    scn.render.film_transparent = False
    for o in bpy.data.objects:
        if o.type == "MESH" and not o.name.startswith("_mk"):
            o.hide_render = o.name not in [body.name] + gnames
            o.color = (0.72, 0.62, 0.52, 1) if o is body else (0.25, 0.32, 0.5, 1)
        elif o.type == "ARMATURE":
            o.hide_render = True
    keep = []

    def mark(p, r, col, nm):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=[float(x) for x in p])
        o = bpy.context.object
        o.name = "_mk" + nm
        o.color = col
        o.show_in_front = True
        keep.append(o)

    def rod(p, q, col, nm):
        p, q = Vector(p), Vector(q)
        bpy.ops.mesh.primitive_cylinder_add(radius=0.0025, depth=(q - p).length, location=(p + q) / 2)
        o = bpy.context.object
        o.rotation_mode = "QUATERNION"
        o.rotation_quaternion = (q - p).to_track_quat("Z", "Y")
        o.name = "_mk" + nm
        o.color = col
        o.show_in_front = True
        keep.append(o)

    # posed joints from the armature (evaluated), the old baseline elbow in red
    Ue, Le, He = (arm.matrix_world @ arm.pose.bones[n].head for n in (
        joints_names(arm, joints)))
    mark(Ue, 0.007, (0, 0.6, 0, 1), "U")
    mark(Le, 0.008, (0, 0.8, 0.1, 1), "L")
    mark(He, 0.007, (0, 0.6, 0, 1), "H")
    mark(ref[1], 0.006, (0.9, 0.05, 0.05, 1), "L0")
    rod(Ue, Le, (0, 0.5, 0, 1), "r1")
    rod(Le, He, (0, 0.5, 0, 1), "r2")
    h = Vector(hinge)
    cam = bpy.data.cameras.new("_cam")
    cam.type = "ORTHO"
    cam.ortho_scale = 0.62
    co = bpy.data.objects.new("_cam", cam)
    scn.collection.objects.link(co)
    co.location = Vector(centre) + h * 1.5
    co.rotation_mode = "QUATERNION"
    co.rotation_quaternion = (-h).to_track_quat("-Z", "Y")
    scn.camera = co
    scn.render.filepath = str(outdir / (name + ".png"))
    bpy.ops.render.render(write_still=True)
    for o in keep:
        bpy.data.objects.remove(o, do_unlink=True)
    bpy.data.objects.remove(co, do_unlink=True)


def joints_names(arm, joints):
    # the side is recoverable from the joint x sign; bones are named Left*/Right*
    side = "Left" if joints[0][0] > 0 else "Right"
    return side + "UpperArm", side + "LowerArm", side + "Hand"


def main() -> int:
    import bpy
    a = _args()
    out = Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    # the common ruler: the baseline's rest joints
    bpy.ops.wm.open_mainfile(filepath=a["baseline"], load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    M = np.array(arm.matrix_world)
    ref = {}
    for side in ("Left", "Right"):
        ref[side] = tuple(M[:3, :3] @ np.array(arm.data.bones[side + n].head_local) + M[:3, 3]
                          for n in ("UpperArm", "LowerArm", "Hand"))
    a["render_dir"] = str(out / "renders")
    doc = {"schema": "af-elbow-bend-proof/1", "flex_deg": a.get("flex") or "60,90,120",
           "baseline": measure(bpy, a["baseline"], a, ref),
           "candidate": measure(bpy, a["candidate"], a, ref)}
    (out / "bend_proof.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    for which in ("baseline", "candidate"):
        for side, s in doc[which]["sides"].items():
            print(which, side, "elbow", s["elbow_station_mm"], "rim", s["cuff_rim_station_mm"])
            for A, r in s["flex"].items():
                print("  A=%s" % A, json.dumps(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
