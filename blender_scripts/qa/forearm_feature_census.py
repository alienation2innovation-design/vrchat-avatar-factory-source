"""The complete Meshy-master forearm, wrist seam to elbow. Read-only.

Four intervals have to be told apart before any more geometry is cut:
wrist cuff, exposed forearm skin, proximal armband, and ordinary arm skin
beyond it. The last two removals were bounded by a station chosen from a
colour envelope, and both cut through the middle of a garment -- v16's
torn fragments are the fused sleeve continuing past a mask top of
176.86 mm, up to at least 199 mm.

GEOMETRY IS THE PRIMARY EVIDENCE, in this order:

* the cross-sectional profile -- a band that stands proud of the arm
  shows as a step in radius at its distal edge and a step back at its
  proximal edge;
* relief and curvature transitions -- the derivative of that profile,
  which locates an edge more sharply than the radius itself;
* the silhouette;
* real boundaries -- a separate connected component, or a crease sharp
  enough to be an authored edge rather than a smooth arm.

Material class is measured too and is COROBORATION ONLY. It may confirm
an interval and it may not define one, because that is exactly the
predicate that produced a wrong refusal and two wrong masks.

AND IT ANSWERS WHETHER THE ARMBAND IS GEOMETRY AT ALL: a separate shell,
a fused band bounded by creases, or only a painted stripe. If the master
proves it is texture-only, no mesh is invented for it.

    blender --background --python blender_scripts/qa/forearm_feature_census.py -- \\
        --master <m.blend> --rig <B.blend> --offset "[x,y,z]" --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from matclass import classes_per_material, garment_mask  # noqa
from ornament_recover import mesh_arrays  # noqa
from lb_retopo.common import MAT_CLASSES  # noqa

#: Station sampling, from just inside the hand to past the elbow.
ST_MIN_MM = -10.0
ST_MAX_MM = 280.0
ST_STEP_MM = 1.0
SECTORS = 72
RAY_REACH_MM = 140.0
RADIUS_LIMIT_MM = 110.0

#: A dihedral sharper than this is an authored crease, not arm curvature.
CREASE_DEG = 35.0

#: A radius step of at least this much, sustained, is a band edge.
STEP_MM = 1.2


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def cyl(p, jc, prox, e1, e2):
    rel = np.atleast_2d(p) - jc
    st = rel @ prox
    rad = rel - np.outer(st, prox)
    return (st * 1000.0, np.linalg.norm(rad, axis=1) * 1000.0,
            np.degrees(np.arctan2(rad @ e2, rad @ e1)))


def smooth1(a, w=5):
    if w < 2:
        return a
    k = np.ones(w) / w
    return np.convolve(np.pad(a, (w // 2, w // 2), mode="edge"), k,
                       mode="valid")[:len(a)]


def runs_of(flags):
    out, i, n = [], 0, len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def main() -> int:
    import bpy
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    mpath = Path(args["master"]).resolve()
    rpath = Path(args["rig"]).resolve()
    off = np.array(json.loads(args["offset"]), dtype=np.float64)

    rep = {"schema": "af-forearm-feature-census/1", "read_only": True,
           "master": {"blend": mpath.name, "sha256": sha_file(mpath)},
           "rig_source": {"blend": rpath.name, "sha256": sha_file(rpath)},
           "offset_master_to_body_m": off.tolist(),
           "evidence_order": ["cross-sectional profile",
                              "relief / curvature transition",
                              "silhouette",
                              "separate component or authored crease",
                              "material class (CORROBORATION ONLY)"],
           "sides": {}, "refusals": [], "approves": "NOTHING."}

    bpy.ops.wm.open_mainfile(filepath=str(mpath), load_ui=False)
    bpy.context.view_layer.update()
    master = max([o for o in bpy.data.objects
                  if o.type == "MESH" and len(o.data.polygons)],
                 key=lambda o: len(o.data.polygons))
    with bpy.data.libraries.load(str(rpath)) as (sa, da):
        da.objects = [n for n in sa.objects if "Armature" in n]
    arm = None
    for ob in da.objects:
        if ob is not None and ob.type == "ARMATURE":
            bpy.context.collection.objects.link(ob)
            arm = ob
    if arm is None:
        raise SystemExit("REFUSED: no armature to take the forearm axis from")
    bpy.context.view_layer.update()
    M = np.array(arm.matrix_world, dtype=np.float64)

    me = master.data
    mw = np.array(master.matrix_world, dtype=np.float64)
    n = len(me.vertices)
    vb = np.empty(n * 3, dtype=np.float64)
    me.vertices.foreach_get("co", vb)
    # into BODY space, so the rig's own frame applies
    w = vb.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3] + off
    rep["master"]["vertices"] = n
    rep["master"]["faces"] = len(me.polygons)

    cls = classes_per_material(bpy, master, mesh_arrays(master), 2)
    gar = garment_mask(cls)
    pv = [list(p.vertices) for p in me.polygons]
    cen = np.array([w[q].mean(axis=0) for q in pv])
    nrm = np.empty(len(pv) * 3, dtype=np.float64)
    me.polygons.foreach_get("normal", nrm)
    nrm = nrm.reshape(-1, 3) @ mw[:3, :3].T

    stations = np.arange(ST_MIN_MM, ST_MAX_MM + 1e-9, ST_STEP_MM)
    thetas = np.linspace(0.0, 2.0 * np.pi, SECTORS, endpoint=False)

    for side in ("Left", "Right"):
        hh = np.array(arm.data.bones["%sHand" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        lh = np.array(arm.data.bones["%sLowerArm" % side].head_local) \
            @ M[:3, :3].T + M[:3, 3]
        ax = (hh - lh) / np.linalg.norm(hh - lh)
        prox = -ax
        ref = np.array([0.0, 0.0, 1.0])
        e1 = ref - prox * float(ref @ prox)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(prox, e1)
        elbow = float((lh - hh) @ prox * 1000.0)

        st_f, r_f, th_f = cyl(cen, hh, prox, e1, e2)
        near = np.flatnonzero((r_f <= RADIUS_LIMIT_MM)
                              & (st_f >= ST_MIN_MM - 20.0)
                              & (st_f <= ST_MAX_MM + 20.0))
        if not len(near):
            rep["refusals"].append("%s: no master faces near the forearm"
                                   % side)
            continue
        tri, idx = [], []
        for fi in near:
            vs = pv[int(fi)]
            for k in range(1, len(vs) - 1):
                tri.append((vs[0], vs[k], vs[k + 1]))
                idx.append(int(fi))
        bvh = BVHTree.FromPolygons([tuple(q) for q in w], tri,
                                   all_triangles=True)

        prof = np.full((len(stations), SECTORS), np.nan)
        hitf = np.full((len(stations), SECTORS), -1, dtype=np.int64)
        for i, stm in enumerate(stations):
            A = hh + prox * (stm / 1000.0)
            for j, th in enumerate(thetas):
                d = e1 * np.cos(th) + e2 * np.sin(th)
                o = A.copy()
                for _s in range(8):
                    loc, nn, ti, _dd = bvh.ray_cast(
                        Vector(o), Vector(d), RAY_REACH_MM / 1000.0)
                    if loc is None:
                        break
                    if float(np.array(nn) @ d) > 0.0:
                        prof[i, j] = float(
                            np.linalg.norm(np.array(loc) - A)) * 1000.0
                        hitf[i, j] = idx[ti]
                        break
                    o = np.array(loc) + d * 1e-4

        med = np.array([np.nanmedian(prof[i]) if np.isfinite(prof[i]).any()
                        else np.nan for i in range(len(stations))])
        good = np.isfinite(med)
        med_s = med.copy()
        med_s[good] = smooth1(med[good], 7)
        d1 = np.gradient(np.where(good, med_s, np.nan))

        # garment share per station, CORROBORATION ONLY
        gshare = np.zeros(len(stations))
        for i in range(len(stations)):
            h = hitf[i][hitf[i] >= 0]
            if len(h):
                gshare[i] = float(gar[h].mean())

        # a BAND is where the smoothed radius stands above the local
        # trend by at least STEP_MM
        base = med_s.copy()
        if good.any():
            base[good] = smooth1(med_s[good], 41)
        proud = np.where(good, med_s - base, np.nan)
        band = np.nan_to_num(proud, nan=-9.0) >= STEP_MM
        bands = [(int(a), int(b)) for a, b in runs_of(band)
                 if stations[b - 1] - stations[a] >= 6.0]

        # ---- is it geometry? components and creases -------------------
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()
        want = set(int(x) for x in near)
        seen, comps = set(), []
        for fi in want:
            if fi in seen:
                continue
            stack, comp = [fi], []
            while stack:
                c = stack.pop()
                if c in seen or c not in want:
                    continue
                seen.add(c)
                comp.append(c)
                for e in bm.faces[c].edges:
                    for g in e.link_faces:
                        if g.index in want and g.index not in seen:
                            stack.append(g.index)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        # crease profile: the sharpest dihedral per station bin
        crease = np.zeros(len(stations))
        for e in bm.edges:
            if len(e.link_faces) != 2:
                continue
            f0, f1 = e.link_faces
            if f0.index not in want and f1.index not in want:
                continue
            a = nrm[f0.index]
            b = nrm[f1.index]
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na < 1e-9 or nb < 1e-9:
                continue
            ang = np.degrees(np.arccos(np.clip(float(a @ b) / (na * nb),
                                               -1.0, 1.0)))
            s_e = float(st_f[f0.index])
            k = int(round((s_e - ST_MIN_MM) / ST_STEP_MM))
            if 0 <= k < len(stations):
                crease[k] = max(crease[k], ang)
        bm.free()

        rows = []
        for a, b in bands:
            seg = slice(a, b)
            hh_f = hitf[seg][hitf[seg] >= 0]
            comp_ids = set()
            for fi in np.unique(hh_f):
                for ci, comp in enumerate(comps):
                    if int(fi) in comp:
                        comp_ids.add(ci)
                        break
            rows.append({
                "distal_station_mm": round(float(stations[a]), 1),
                "proximal_station_mm": round(float(stations[b - 1]), 1),
                "height_mm": round(float(stations[b - 1] - stations[a]), 1),
                "stands_proud_by_mm": {
                    "p50": round(float(np.nanmedian(proud[seg])), 2),
                    "max": round(float(np.nanmax(proud[seg])), 2)},
                "median_radius_mm": round(float(np.nanmedian(med_s[seg])), 2),
                "crease_deg_at_distal_edge": round(
                    float(crease[max(a - 2, 0):a + 3].max()), 1),
                "crease_deg_at_proximal_edge": round(
                    float(crease[max(b - 3, 0):min(b + 2,
                                                   len(stations))].max()), 1),
                "components_touched": sorted(comp_ids),
                "separate_component": bool(len(comp_ids) == 1
                                           and comp_ids != {0}),
                "garment_share_corroboration": round(
                    float(gshare[seg].mean()), 3)})

        rep["sides"][side] = {
            "axis": {"station_0": "%sHand bone head" % side,
                     "elbow_station_mm": round(elbow, 1)},
            "sampling": {"station_mm": [ST_MIN_MM, ST_MAX_MM],
                         "step_mm": ST_STEP_MM, "sectors": SECTORS},
            "forearm_components_in_window": len(comps),
            "largest_component_faces": len(comps[0]) if comps else 0,
            "second_component_faces": (len(comps[1]) if len(comps) > 1
                                       else 0),
            "profile": {
                "station_mm": [round(float(x), 1) for x in stations],
                "median_radius_mm": [None if not np.isfinite(x)
                                     else round(float(x), 2)
                                     for x in med_s],
                "stands_proud_mm": [None if not np.isfinite(x)
                                    else round(float(x), 2)
                                    for x in proud],
                "d_radius_d_station": [None if not np.isfinite(x)
                                       else round(float(x), 3)
                                       for x in d1],
                "max_crease_deg": [round(float(x), 1) for x in crease],
                "garment_share": [round(float(x), 3) for x in gshare]},
            "bands_detected": rows}

    (out_dir / "forearm-feature-census.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    brief = {s: {"components": rep["sides"][s]["forearm_components_in_window"],
                 "second_component_faces":
                     rep["sides"][s]["second_component_faces"],
                 "bands": rep["sides"][s]["bands_detected"]}
             for s in rep["sides"]}
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
