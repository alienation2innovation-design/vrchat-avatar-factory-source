"""Diagnose the reconstructed forearm skin on its own. Read-only.

Gary provisionally accepted the garment's placement, single-shell
construction and appearance, and rejected the candidate on the
reconstructed SKIN: visibly faceted and jagged. This measures the skin
against the intact arm skin next to it, rather than against the coarse
faces it replaced -- "not coarser than the largest face removed" is a
global rule that a locally terrible surface passes easily.

It also freezes both garment objects by digest, so any later run can
prove they were not touched.

    blender --background --python \\
        blender_scripts/qa/forearm_skin_diagnose.py -- \\
        --candidate <x.blend> --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "authoring"))

from matclass import classes_per_material, GARMENT_CLASSES  # noqa
from ornament_recover import mesh_arrays  # noqa
from forearm_garment_build import limb_frame, cyl  # noqa
from lb_retopo.common import MAT_CLASSES  # noqa

ENVELOPE_R_MM = 75.0
ENVELOPE_S_MM = (20.0, 250.0)
GRID = 150


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def object_digest(ob):
    """Stable over save/reload: stored float32 coords, faces, uvs."""
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    h = hashlib.sha256()
    h.update(co.tobytes())
    for p in me.polygons:
        h.update(np.array(list(p.vertices), dtype=np.int32).tobytes())
    lay = me.uv_layers.active
    if lay is not None:
        uv = np.empty(len(me.loops) * 2, dtype=np.float32)
        lay.data.foreach_get("uv", uv)
        h.update(uv.tobytes())
    mi = np.empty(len(me.polygons), dtype=np.int32)
    me.polygons.foreach_get("material_index", mi)
    h.update(mi.tobytes())
    return h.hexdigest()


def face_metrics(w, pv, sel):
    """Per-face edge length, chord, aspect, area."""
    rows = {"max_edge_mm": [], "min_edge_mm": [], "chord_mm": [],
            "aspect": [], "area_mm2": []}
    for fi in sel:
        q = w[pv[fi]]
        k = len(q)
        e = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1) * 1000.0
        d = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1) * 1000.0
        ar = 0.0
        for t in range(1, k - 1):
            ar += 0.5 * np.linalg.norm(
                np.cross(q[t] - q[0], q[t + 1] - q[0])) * 1e6
        rows["max_edge_mm"].append(float(e.max()))
        rows["min_edge_mm"].append(float(e.min()))
        rows["chord_mm"].append(float(d.max()))
        rows["aspect"].append(float(e.max() / max(e.min(), 1e-9)))
        rows["area_mm2"].append(float(ar))
    return {k: np.array(v) for k, v in rows.items()}


def describe(a, name):
    if not len(a):
        return None
    return {"n": int(len(a)), "p50": round(float(np.percentile(a, 50)), 3),
            "p90": round(float(np.percentile(a, 90)), 3),
            "p99": round(float(np.percentile(a, 99)), 3),
            "max": round(float(a.max()), 3), "what": name}


def main() -> int:  # noqa: C901
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    args = _args()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cand = Path(args["candidate"]).resolve()

    bpy.ops.wm.open_mainfile(filepath=str(cand), load_ui=False)
    bpy.context.view_layer.update()
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and len(o.data.polygons)]
    arm = [o for o in bpy.data.objects if o.type == "ARMATURE"][0]
    M = np.array(arm.matrix_world, dtype=np.float64)
    body = max(meshes, key=lambda o: len(o.data.polygons))
    me = body.data
    mw = np.array(body.matrix_world, dtype=np.float64)

    rep = {"schema": "af-forearm-skin-diagnose/1", "read_only": True,
           "candidate": cand.parent.name,
           "approves": "NOTHING.", "frozen": {}, "checks": {}}

    for o in meshes:
        if o.name.startswith("ForearmGarment_"):
            rep["frozen"][o.name] = {
                "digest_sha256": object_digest(o),
                "faces": len(o.data.polygons),
                "vertices": len(o.data.vertices),
                "rule": ("FROZEN. Not to be altered, refitted or "
                         "rebuilt. Any later run must reproduce this "
                         "digest exactly.")}

    n = len(me.vertices)
    vb = np.empty(n * 3, dtype=np.float64)
    me.shape_keys.key_blocks[0].data.foreach_get("co", vb)
    w = vb.reshape(n, 3) @ mw[:3, :3].T + mw[:3, 3]
    pv = [list(p.vertices) for p in me.polygons]
    nf = len(pv)
    cen = np.array([w[q].mean(axis=0) for q in pv])
    att = me.attributes.get("af_source_face")
    src = np.array([int(d.value) - 1 for d in att.data], dtype=np.int64)
    newf = np.where(src == -1)[0]
    oatt = me.attributes.get("af_orig_index")
    orig = np.array([int(d.value) - 1 for d in oatt.data], dtype=np.int64)
    newv = set(int(i) for i in np.where(orig < 0)[0])

    # intact arm skin adjacent to the reconstruction: original faces in
    # the same envelope. THIS is the standard, not the removed faces.
    env = np.zeros(nf, dtype=bool)
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, _t = cyl(cen, hh, prox, e1, e2)
        env |= ((r <= ENVELOPE_R_MM) & (s >= ENVELOPE_S_MM[0])
                & (s <= ENVELOPE_S_MM[1]))
    intact = np.where(env & (src >= 0))[0]

    mk_new = face_metrics(w, pv, newf)
    mk_old = face_metrics(w, pv, intact)
    rep["checks"]["face_metrics"] = {
        "reconstructed": {k: describe(v, k) for k, v in mk_new.items()},
        "intact_arm_skin_in_the_same_envelope": {
            k: describe(v, k) for k, v in mk_old.items()}}

    # where the worst chord is
    worst = newf[int(np.argmax(mk_new["chord_mm"]))]
    hh, prox, e1, e2 = limb_frame(arm, M, "Left")
    sL, rL, _ = cyl(cen[worst], hh, prox, e1, e2)
    hh2, prox2, e12, e22 = limb_frame(arm, M, "Right")
    sR, rR, _ = cyl(cen[worst], hh2, prox2, e12, e22)
    side_of = "Left" if abs(rL[0]) < abs(rR[0]) else "Right"
    st_of = sL[0] if side_of == "Left" else sR[0]
    rad_of = rL[0] if side_of == "Left" else rR[0]
    touches_rim = any(v not in newv for v in pv[worst])
    rep["checks"]["worst_chord"] = {
        "face_index": int(worst),
        "chord_mm": round(float(mk_new["chord_mm"].max()), 2),
        "side": side_of, "station_mm": round(float(st_of), 2),
        "radius_mm": round(float(rad_of), 2),
        "vertices": len(pv[worst]),
        "touches_an_original_rim_vertex": bool(touches_rim),
        "reading": ("a chord this long can only come from the zipper "
                    "band, where one triangle spans an original rim "
                    "edge" if touches_rim else
                    "this chord is inside the ring grid")}

    # normal discontinuity across edges
    fn = np.empty(nf * 3, dtype=np.float64)
    me.polygons.foreach_get("normal", fn)
    fn = fn.reshape(nf, 3) @ mw[:3, :3].T
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    ef = {}
    for fi, q in enumerate(pv):
        for k in range(len(q)):
            a, b = q[k], q[(k + 1) % len(q)]
            e = (a, b) if a < b else (b, a)
            ef.setdefault(e, []).append(fi)
    isnew = np.zeros(nf, dtype=bool)
    isnew[newf] = True
    groups = {"inside_the_reconstruction": [], "at_a_rim": [],
              "intact_arm_skin": []}
    for e, fs in ef.items():
        if len(fs) != 2:
            continue
        ang = np.degrees(np.arccos(
            np.clip(float(fn[fs[0]] @ fn[fs[1]]), -1.0, 1.0)))
        a_new, b_new = isnew[fs[0]], isnew[fs[1]]
        if a_new and b_new:
            groups["inside_the_reconstruction"].append(ang)
        elif a_new != b_new:
            groups["at_a_rim"].append(ang)
        elif env[fs[0]] and env[fs[1]]:
            groups["intact_arm_skin"].append(ang)
    rep["checks"]["normal_discontinuity_deg"] = {
        k: describe(np.array(v), k) for k, v in groups.items()}

    # ring phase and order
    ring_rep = {}
    for side in ("Left", "Right"):
        hh, prox, e1, e2 = limb_frame(arm, M, side)
        s, r, t = cyl(w, hh, prox, e1, e2)
        mine = [i for i in newv if r[i] <= ENVELOPE_R_MM
                and ENVELOPE_S_MM[0] <= s[i] <= ENVELOPE_S_MM[1]]
        if not mine:
            continue
        mine = np.array(sorted(mine))
        # the loft was built ring by ring, so consecutive index blocks
        # of 64 should BE the rings
        k = 64
        rings = [mine[i:i + k] for i in range(0, len(mine) - k + 1, k)]
        st_spread, phase_err = [], []
        for rg in rings:
            if len(rg) != k:
                continue
            st_spread.append(float(s[rg].max() - s[rg].min()))
            th = t[rg]
            d = np.diff(np.sort(th))
            phase_err.append(float(d.max() - d.min()))
        ring_rep[side] = {
            "reconstructed_vertices": int(len(mine)),
            "rings_of_64": len(rings),
            "station_spread_within_a_ring_mm": describe(
                np.array(st_spread), "station spread"),
            "sector_gap_irregularity_rad": describe(
                np.array(phase_err), "max minus min sector gap"),
            "reading": ("a ring whose vertices span many mm in station "
                        "is not a ring; it is the rim's sawtooth copied "
                        "along the whole loft")}
    rep["checks"]["rings"] = ring_rep

    # UV validity and distortion
    lay = me.uv_layers.active
    nl = len(me.loops)
    uvb = np.empty(nl * 2, dtype=np.float64)
    lay.data.foreach_get("uv", uvb)
    uvb = uvb.reshape(nl, 2)
    ls = np.empty(nf, dtype=np.int32)
    lt = np.empty(nf, dtype=np.int32)
    me.polygons.foreach_get("loop_start", ls)
    me.polygons.foreach_get("loop_total", lt)
    degen, ratios = 0, []
    for fi in newf:
        s0, t0 = int(ls[fi]), int(lt[fi])
        uv = uvb[s0:s0 + t0]
        a = 0.0
        for k in range(1, t0 - 1):
            a += 0.5 * abs(np.cross(uv[k] - uv[0], uv[k + 1] - uv[0]))
        if a < 1e-12:
            degen += 1
        else:
            ratios.append(mk_new["area_mm2"][list(newf).index(fi)] / a
                          if False else a)
    A = mesh_arrays(body)
    cls = classes_per_material(bpy, body, A, 2)
    rep["checks"]["uv"] = {
        "reconstructed_faces": int(len(newf)),
        "faces_with_zero_uv_area": degen,
        "faces_reading_garment_texels": int(
            np.isin(cls[newf], list(GARMENT_CLASSES)).sum()),
        "reading": ("a face whose corners all share one texel has no uv "
                    "area at all -- it cannot stretch, but it also "
                    "carries no surface detail and no normal map")}

    # every visible gold fragment on the Right wrist, by lineage
    rec = {}
    for o in meshes:
        mwo = np.array(o.matrix_world, dtype=np.float64)
        nn = len(o.data.vertices)
        bb = np.empty(nn * 3, dtype=np.float64)
        if o is body:
            o.data.shape_keys.key_blocks[0].data.foreach_get("co", bb)
        else:
            o.data.vertices.foreach_get("co", bb)
        ww = bb.reshape(nn, 3) @ mwo[:3, :3].T + mwo[:3, 3]
        tri, idx = [], []
        for fi, p in enumerate(o.data.polygons):
            vs = list(p.vertices)
            for kk in range(1, len(vs) - 1):
                tri.append((vs[0], vs[kk], vs[kk + 1]))
                idx.append(fi)
        A2 = mesh_arrays(o)
        rec[o.name] = {
            "bvh": BVHTree.FromPolygons([tuple(x) for x in ww], tri,
                                        all_triangles=True),
            "tri_face": idx,
            "cls": classes_per_material(bpy, o, A2, 2),
            "mats": [m.name if m else None for m in o.data.materials],
            "mi": np.array([p.material_index
                            for p in o.data.polygons], dtype=np.int32),
            "src": (np.array([int(d.value) - 1
                              for d in o.data.attributes["af_source_face"]
                              .data], dtype=np.int64)
                    if "af_source_face" in o.data.attributes else None)}
    hh, prox, e1, e2 = limb_frame(arm, M, "Right")
    outw = np.array([-1.0, 0.0, 0.0])
    tally = {}
    for vn, dv in (("front", np.array([0.0, -1.0, 0.0])),
                   ("outer", outw),
                   ("three_quarter", np.array([-0.7, -0.7, 0.0]))):
        dv = dv / np.linalg.norm(dv)
        up = prox - dv * float(prox @ dv)
        up /= np.linalg.norm(up)
        right = np.cross(dv, up)
        centre = hh + prox * 0.070
        half = 0.070
        for iy in range(GRID):
            for ix in range(GRID):
                u = (ix / (GRID - 1) - 0.5) * 2 * half
                v = (iy / (GRID - 1) - 0.5) * 2 * half
                o0 = centre + right * u + up * v - dv * 1.2
                best = None
                for nm, r0 in rec.items():
                    loc, _n, ti, dd = r0["bvh"].ray_cast(
                        Vector(o0), Vector(dv), 3.0)
                    if loc is None:
                        continue
                    if best is None or dd < best[0]:
                        best = (dd, nm, r0["tri_face"][ti], np.array(loc))
                if best is None:
                    continue
                _dd, nm, fi, p3 = best
                r0 = rec[nm]
                if int(r0["cls"][fi]) not in GARMENT_CLASSES:
                    continue
                s3, r3, _t3 = cyl(p3, hh, prox, e1, e2)
                if r3[0] > 90.0 or not (-20.0 <= s3[0] <= 120.0):
                    continue
                sid = int(r0["src"][fi]) if r0["src"] is not None else -2
                key = (nm, sid, int(r0["mi"][fi]), int(r0["cls"][fi]))
                row = tally.setdefault(key, {"pixels": 0, "st": []})
                row["pixels"] += 1
                row["st"].append(float(s3[0]))
    frags = []
    for (nm, sid, mi2, cl), row in sorted(tally.items(),
                                          key=lambda kv: -kv[1]["pixels"]):
        a = np.array(row["st"])
        frags.append({
            "owner": nm, "source_face_id": sid,
            "lineage": ("foundation-B face %d" % sid) if sid >= 0
                       else ("created by the reconstruction" if sid == -1
                             else "no lineage layer on this object"),
            "material": (rec[nm]["mats"][mi2]
                         if mi2 < len(rec[nm]["mats"]) else None),
            "class": MAT_CLASSES.get(int(cl), str(cl)),
            "pixels": row["pixels"],
            "station_mm": [round(float(a.min()), 1),
                           round(float(a.max()), 1)]})
    rep["checks"]["right_wrist_garment_fragments"] = {
        "rule": ("distal of the garment only (stations -20..120 mm). A "
                 "fragment owned by the garment object is the garment; "
                 "one on the body with a foundation-B source face is a "
                 "hand marking and is NOT a remnant to erase."),
        "distinct": len(frags), "top": frags[:18]}

    (out_dir / "forearm-skin-diagnose.json").write_text(
        json.dumps(rep, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"frozen": rep["frozen"],
                      "checks": {k: v for k, v in rep["checks"].items()
                                 if k != "right_wrist_garment_fragments"},
                      "fragments": rep["checks"][
                          "right_wrist_garment_fragments"]},
                     indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
