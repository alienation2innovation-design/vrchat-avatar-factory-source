"""VISIBLE-ELBOW SURFACE LANDMARKS on the exact neutral model. READ ONLY (saves nothing).

The reach report says the visible elbow of arm-v4 is UNMEASURED, and the
"50 mm proximal of the visible elbow" figure comes from a DIFFERENT
candidate (7f33522a3c39). This stage measures it on the candidate it is
given, per side, with explicit definitions.

FRAME. For each side the chord d runs shoulder-joint -> wrist-joint (bone
heads). station s = (p - shoulder) . d, in mm. m = the direction the wrist
travels when the elbow flexes (INNER / anterior side), taken from the
armature's own derived flexion axis. l = d x m (lateral). Sections are cut by
planes s = const across the ARM-OWNED body triangles (UpperArm/LowerArm
dominated) plus that side's cuff object, i.e. the surface a viewer sees.
Extents are measured from the chord line: e_in(s) = max (p-c).m,
e_out(s) = -min (p-c).m, w(s) = lateral half-width.

DEFINITIONS (each is reported, none is privileged):
  D1 olecranon apex  : station of the maximum of the posterior extent e_out,
                       DETRENDED by the straight line through e_out at the
                       window ends, inside the search window.
  D2 anterior crease : station of the minimum of the anterior extent e_in,
                       detrended the same way (the dent between biceps and
                       forearm belly).
  D3 centre-line kink: the section mid-line offset ((e_in-e_out)/2) fitted by
                       a continuous two-segment line; the breakpoint.
  D5 upper-arm-mass end : station of the steepest posterior step-down (most negative
                       slope of e_out) between the upper-arm posterior maximum and
                       the flat forearm-side plateau; D5h = the station where e_out has
                       fallen half-way from that maximum to the plateau.
  D4 depth minimum   : station of the minimum of section depth e_in+e_out
                       between the biceps maximum and the forearm maximum.
Uncertainty: the spread over smoothing windows (0, 8, 16 mm) and window
choices, and the section spacing.

    blender -b --factory-startup --python elbow_landmark_measure.py -- \
        --blend <candidate.blend> --out <dir> [--render 1]
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Vector

REPO = Path(r"C:\Projects\vrchat-avatar-factory")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from blender_scripts.qa import arm_deformation_board as B
from factory.qa import elbow_landmarks  # noqa: E402  (sign convention: one bpy-free place)

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
blend = Path(A["blend"]).resolve()
out = Path(A["out"]).resolve()
out.mkdir(parents=True, exist_ok=True)
DO_RENDER = A.get("render", "0") == "1"
sha = hashlib.sha256(blend.read_bytes()).hexdigest()
bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
body = bpy.data.objects["Beeruz_Body"]
Aw = np.array(arm.matrix_world)
for pb in arm.pose.bones:
    pb.matrix_basis.identity()
bpy.context.view_layer.update()


def bone_w(n, tail=False):
    b = arm.data.bones[n]
    return (Aw @ np.append(np.array(b.tail_local if tail else b.head_local), 1.0))[:3]


def mesh_world(o):
    dg = bpy.context.evaluated_depsgraph_get()
    ev = o.evaluated_get(dg)
    me = ev.to_mesh()
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(o.matrix_world)
    co = co @ M[:3, :3].T + M[:3, 3]
    me.calc_loop_triangles()
    tri = np.array([t.vertices[:] for t in me.loop_triangles])
    trp = np.array([t.polygon_index for t in me.loop_triangles])
    ev.to_mesh_clear()
    return co, tri, trp


bco, btri, btrp = mesh_world(body)
gname = {g.index: g.name for g in body.vertex_groups}


def side_tris(side, names):
    """arm-owned body triangles for `side` + the side's cuff triangles, world coords."""
    mass_u = np.zeros(len(body.data.vertices))
    mass_l = np.zeros(len(body.data.vertices))
    for v in body.data.vertices:
        for g in v.groups:
            n = gname[g.group]
            if n == names["upper"]:
                mass_u[v.index] += g.weight
            elif n == names["lower"]:
                mass_l[v.index] += g.weight
    own = (mass_u + mass_l) >= 0.5
    keep = own[btri].all(axis=1)
    parts = {"body": bco[btri[keep]]}
    cuff = bpy.data.objects.get(side + "ForearmCuff")
    if cuff is not None:
        cco, ctri, _ = mesh_world(cuff)
        parts["cuff"] = cco[ctri]
    return parts


def section_points(T, d, s0, s):
    """intersection points of triangles T (n,3,3) with the plane (p-s0).d = s (m)."""
    h = (T - s0) @ d - s                       # (n,3)
    pos = h > 0
    cross = pos.any(1) & (~pos).any(1)
    Tc, hc = T[cross], h[cross]
    pts = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        a, b = hc[:, i], hc[:, j]
        m = (a * b) < 0
        t = (a[m] / (a[m] - b[m]))[:, None]
        pts.append(Tc[m, i] + (Tc[m, j] - Tc[m, i]) * t)
    return np.concatenate(pts) if pts else np.zeros((0, 3))


def smooth(y, k):
    if k <= 0:
        return y
    ker = np.ones(2 * k + 1) / (2 * k + 1)
    yp = np.pad(y, k, mode="edge")
    return np.convolve(yp, ker, mode="valid")


def detrend(s, y, lo, hi):
    sel = (s >= lo) & (s <= hi)
    s0, s1 = s[sel][0], s[sel][-1]
    y0, y1 = y[sel][0], y[sel][-1]
    return sel, y - (y0 + (y1 - y0) * (s - s0) / (s1 - s0))


def two_segment_break(s, y, lo, hi):
    sel = (s >= lo) & (s <= hi)
    x, z = s[sel], y[sel]
    best = None
    for bp in x[3:-3]:
        # continuous piecewise line: y = a + b(x-bp) + c*max(0, x-bp)
        Xm = np.stack([np.ones_like(x), x - bp, np.maximum(0.0, x - bp)], 1)
        coef, res, *_ = np.linalg.lstsq(Xm, z, rcond=None)
        sse = float(((Xm @ coef - z) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, float(bp), coef)
    sse, bp, coef = best
    ang = math.degrees(math.atan(coef[1] + coef[2]) - math.atan(coef[1]))
    return bp, float(ang), sse


OLE_PROM = 3.0   # mm: a posterior maximum must stand this far above the lower flank to count as a landmark
report = {"schema": "af-visible-elbow-landmarks/1", "blend": {"path": blend.as_posix(), "sha256": sha},
          "definitions": __doc__.split("DEFINITIONS")[1].split("Uncertainty")[0].strip(),
          "sides": {}}
SIDE = {}
for side in ("Left", "Right"):
    names = B._bone_names(arm, side)
    axes = B._derive_axes(arm, side, names)
    sh, el, wr = bone_w(names["upper"]), bone_w(names["lower"]), bone_w(names["hand"])
    chord = wr - sh
    L = float(np.linalg.norm(chord))
    d = chord / L
    flex_w = Aw[:3, :3] @ np.array(axes["flex_axis"])
    m = np.cross(flex_w, wr - el)
    m -= d * (m @ d)
    m /= np.linalg.norm(m)                           # inner (anterior) direction, perpendicular to chord
    l = np.cross(d, m)
    s_el = float((el - sh) @ d) * 1000
    parts = side_tris(side, names)
    SIDE[side] = dict(sh=sh, el=el, wr=wr, d=d, m=m, l=l, L=L, s_el=s_el)
    stations = np.arange(70.0, 400.01, 2.0)
    prof = {k: [] for k in ("s", "e_in", "e_out", "w_l", "w_r", "cx_m", "n")}
    prof_body = {k: [] for k in ("s", "e_in", "e_out")}
    T_all = np.concatenate(list(parts.values()))
    for s in stations:
        P = section_points(T_all, d, sh, s / 1000.0)
        Pb = section_points(parts["body"], d, sh, s / 1000.0)
        if len(P) < 6:
            continue
        rel = P - (sh + d * s / 1000.0)
        am, al = rel @ m * 1000, rel @ l * 1000
        prof["s"].append(s); prof["e_in"].append(am.max()); prof["e_out"].append(-am.min())
        prof["w_l"].append(al.max()); prof["w_r"].append(-al.min()); prof["n"].append(len(P))
        prof["cx_m"].append((am.max() + am.min()) / 2)
        if len(Pb) >= 6:
            relb = Pb - (sh + d * s / 1000.0)
            ab = relb @ m * 1000
            prof_body["s"].append(s); prof_body["e_in"].append(ab.max()); prof_body["e_out"].append(-ab.min())
    P_ = {k: np.array(v) for k, v in prof.items()}
    s = P_["s"]
    res = {"chord_mm": round(L * 1000, 2), "bone_elbow_station_mm": round(s_el, 2),
           "bone_elbow_fraction": round(s_el / (L * 1000), 4), "landmarks": {}, "profile_csv": None}
    # ---- landmark extraction over windows and smoothings -----------------------
    prom_log = []
    lm = {"D1_olecranon_apex": [], "D2_anterior_crease": [], "D3_centreline_kink": [], "D4_depth_minimum": [], "D5_upper_arm_mass_end_steepest": [], "D5h_upper_arm_mass_end_halfdrop": []}
    for ksm in (0, 2, 4, 8):                      # smoothing half-width in samples (2 mm each)
        e_in = smooth(P_["e_in"], ksm); e_out = smooth(P_["e_out"], ksm)
        cx = smooth(P_["cx_m"], ksm)
        for (lo, hi) in ((110.0, 300.0), (130.0, 280.0)):
            # D1: local maximum of the posterior extent with prominence >= OLE_PROM mm above the
            # lower of the two flanking minima inside the window; UNRESOLVED if none.
            sel = (s >= lo) & (s <= hi)
            ss, yy = s[sel], e_out[sel]
            best = None
            for i in range(1, len(yy) - 1):
                if yy[i] >= yy[i - 1] and yy[i] > yy[i + 1]:
                    lmin = yy[:i + 1].min(); rmin = yy[i:].min()
                    prom = yy[i] - max(lmin, rmin)
                    if prom >= OLE_PROM and (best is None or prom > best[1]):
                        best = (float(ss[i]), float(prom))
            if best:
                lm["D1_olecranon_apex"].append(best[0]); prom_log.append(best[1])
            sel, dt = detrend(s, e_in, lo, hi)
            lm["D2_anterior_crease"].append(float(s[sel][np.argmin(dt[sel])]))
            bp, ang, _ = two_segment_break(s, cx, lo, hi)
            lm["D3_centreline_kink"].append(bp)
            dep = e_in + e_out
            w5 = (s >= 100.0) & (s <= 200.0)
            gr = np.gradient(e_out, s)
            lm["D5_upper_arm_mass_end_steepest"].append(float(s[w5][np.argmin(gr[w5])]))
            wmax = (s >= 70.0) & (s <= 130.0)
            pmax = float(e_out[wmax].max()); plat = float(e_out[(s >= 175.0) & (s <= 215.0)].mean())
            half = (pmax + plat) / 2
            after = np.where((s > s[wmax][np.argmax(e_out[wmax])]) & (e_out <= half))[0]
            if len(after):
                lm["D5h_upper_arm_mass_end_halfdrop"].append(float(s[after[0]]))
            sel = (s >= lo) & (s <= hi)
            lm["D4_depth_minimum"].append(float(s[sel][np.argmin(dep[sel])]))
    for k, v in lm.items():
        if not v:
            res["landmarks"][k] = {"UNRESOLVED": "no posterior maximum with prominence >= %.1f mm in the windows" % OLE_PROM}
            continue
        v = np.array(v)
        med = float(np.median(v))
        res["landmarks"][k] = {"station_mm_median": round(med, 1), "fraction_of_chord": round(med / (L * 1000), 4),
                                "offset_from_bone_elbow_mm": round(med - s_el, 1),
                                "range_over_windows_mm": [round(float(v.min()), 1), round(float(v.max()), 1)],
                                "offset_range_mm": [round(float(v.min()) - s_el, 1), round(float(v.max()) - s_el, 1)]}
    # body-only (skin, no cuff) versions of D1/D2
    Pb_ = {k: np.array(v) for k, v in prof_body.items()}
    if len(Pb_["s"]) > 20:
        sb = Pb_["s"]
        r = {}
        for k, key, fn in (("D1_olecranon_apex", "e_out", np.argmax), ("D2_anterior_crease", "e_in", np.argmin)):
            vals = []
            for ksm in (0, 2, 4):
                y = smooth(Pb_[key], ksm)
                sel, dt = detrend(sb, y, 110.0, 300.0)
                vals.append(float(sb[sel][fn(dt[sel])]))
            r[k] = {"body_only_station_mm_median": round(float(np.median(vals)), 1),
                    "body_only_offset_from_bone_elbow_mm": round(float(np.median(vals)) - s_el, 1)}
        res["body_only_no_cuff"] = r
        res["body_only_station_coverage_mm"] = [float(sb.min()), float(sb.max())]
    bp, ang, _ = two_segment_break(s, P_["cx_m"], 110.0, 300.0)
    res["centreline_kink_deg"] = round(ang, 2)
    res["section_spacing_mm"] = 2.0
    # profile table (every 4 mm) for the record
    rows = [[int(round(a)), round(float(b), 1), round(float(c), 1), round(float(dd), 1), round(float(e), 1)]
            for a, b, c, dd, e in zip(s[::2], P_["e_in"][::2], P_["e_out"][::2], P_["w_l"][::2], P_["w_r"][::2])]
    res["profile_rows[station,e_in,e_out,w_lat+,w_lat-]"] = rows
    res["cuff_present"] = "cuff" in parts
    if "cuff" in parts:
        cs = ((parts["cuff"].reshape(-1, 3) - sh) @ d) * 1000
        res["cuff_station_range_mm"] = [round(float(cs.min()), 1), round(float(cs.max()), 1)]
    report["sides"][side] = res
    res["posterior_extent_plateau_mm"] = None
    ee = P_["e_out"]; win = (s >= 110) & (s <= 300)
    lowv = ee[win].min(); pl = s[win][ee[win] <= lowv + 3.0]
    res["posterior_extent_plateau_mm"] = {"stations_within_3mm_of_window_minimum": [float(pl.min()), float(pl.max())],
                                          "window_max_minus_min_mm": round(float(ee[win].max() - lowv), 1)}
    print(side, json.dumps({k: (v.get("station_mm_median"), v.get("offset_from_bone_elbow_mm"), v.get("offset_range_mm")) for k, v in res["landmarks"].items()}),
          "kink", res["centreline_kink_deg"], "bone", round(s_el, 1), "cuff", res.get("cuff_station_range_mm"), flush=True)

# ---- the 50 mm claim -------------------------------------------------------------
claim = {}
for side, r in report["sides"].items():
    claim[side] = {"bone_minus_visible_mm_by_definition": {k: -r["landmarks"][k]["offset_from_bone_elbow_mm"] for k in r["landmarks"] if "UNRESOLVED" not in r["landmarks"][k]},
                   "bone_side_by_definition": {k: elbow_landmarks.bone_side_of_visible(-r["landmarks"][k]["offset_from_bone_elbow_mm"]) for k in r["landmarks"] if "UNRESOLVED" not in r["landmarks"][k]},
                   "note": elbow_landmarks.SIGN_NOTE}
report["claim_50mm_proximal"] = claim
(out / "visible_elbow_landmarks.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

# ---- views with the landmark section planes -----------------------------------------
if DO_RENDER:
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = 900
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "OBJECT"
    scene.view_settings.view_transform = "Standard"
    world = scene.world or bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.35, 0.35, 0.37, 1)
    for o in bpy.data.objects:
        if o.type == "ARMATURE":
            o.hide_render = True
        if o.type == "MESH":
            o.color = (0.72, 0.72, 0.72, 1) if o.name == "Beeruz_Body" else (0.45, 0.6, 0.9, 1)
    cd = bpy.data.cameras.new("rc"); cd.type = "ORTHO"; cd.clip_start = 0.01; cd.clip_end = 20
    cam = bpy.data.objects.new("rc", cd); scene.collection.objects.link(cam); scene.camera = cam
    colors = {"bone": (0.0, 0.9, 0.0, 1), "D1_olecranon_apex": (1.0, 0.1, 0.1, 1), "D2_anterior_crease": (1.0, 0.8, 0.0, 1),
              "D3_centreline_kink": (0.9, 0.0, 0.9, 1), "D5h_upper_arm_mass_end_halfdrop": (0.1, 0.5, 1.0, 1)}
    for side in ("Left", "Right"):
        S = SIDE[side]; r = report["sides"][side]
        mk = []
        marks = {"bone": r["bone_elbow_station_mm"]}
        for k in ("D2_anterior_crease", "D3_centreline_kink", "D5h_upper_arm_mass_end_halfdrop"):
            if "UNRESOLVED" in r["landmarks"][k]:
                continue
            marks[k] = r["landmarks"][k]["station_mm_median"]
        for k, st in marks.items():
            c = S["sh"] + S["d"] * st / 1000.0
            hw = 0.085
            verts = []
            for t in (-0.0012, 0.0012):
                verts += [tuple(c + S["d"] * t + a * S["m"] * hw + b * S["l"] * hw) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            me = bpy.data.meshes.new("mk"); me.from_pydata(verts, [], [(0, 1, 2, 3), (7, 6, 5, 4), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
            ob = bpy.data.objects.new("mk_" + k, me); scene.collection.objects.link(ob)
            ob.color = colors[k]; ob.show_in_front = True; mk.append(ob)
        centre = S["sh"] + S["d"] * S["s_el"] / 1000.0
        # profile view (looking along -l or +l, outward); front/inner view (looking along -m)
        for vn, dvec, up in (("profile", S["l"], S["d"]), ("anterior", S["m"], S["d"]), ("posterior", -S["m"], S["d"])):
            dv = np.array(dvec)
            if vn == "profile" and (dv[0] > 0) != (side == "Left"):
                dv = -dv
            for pl_show in (True, False):
                for ob in mk:
                    ob.hide_render = not pl_show
                cam.location = Vector(centre + dv * 2.5)
                zc = -(np.array(centre) - np.array(cam.location)); zc /= np.linalg.norm(zc)
                xc = np.cross(-up, zc); xc /= np.linalg.norm(xc); yc = np.cross(zc, xc)
                cam.rotation_euler = Matrix(np.stack([xc, yc, zc], 1).tolist()).to_euler()
                cd.ortho_scale = 0.42
                scene.render.filepath = str(out / ("%s_%s_%s.png" % (side, vn, "planes" if pl_show else "clean")))
                bpy.ops.render.render(write_still=True)
print("<<<LANDMARK_OK>>>")
