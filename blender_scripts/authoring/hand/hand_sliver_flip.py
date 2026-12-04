"""Retriangulate the hand's SLIVER triangles by edge rotation -- no vertex moves.

Replay R1 (2026-09-27). The P-8k hands carry 52-53 sliver triangles per hand
on the dorsum against 0 on the Sept 8 hands, and they read as faceting in the
lit renders; normals are clean, so the cause is the triangulation
(diagnosis-16e0b1eb, defect 2, faceting). The fix is topology only: an edge
between two hand triangles is rotated when either triangle is a sliver and the
rotation raises the pair's smallest angle, never across a UV seam, a sharp
edge, a material boundary or the collar.

REFUSES unless every coordinate, every vertex weight, every shape key and the
face count are unchanged, the texture layout's area is unchanged, and the
sliver count went down.

    blender -b --python blender_scripts/authoring/hand/hand_sliver_flip.py -- \
        --subject <rigged.blend> --out <dir> [--sliver-deg 12]
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-hand-sliver-flip/1"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def min_angle_deg(a, b, c):
    """Smallest interior angle of triangle abc, degrees."""
    a, b, c = (np.asarray(x, dtype=np.float64) for x in (a, b, c))

    def ang(p, q, r):
        u, v = q - p, r - p
        nu, nv = np.linalg.norm(u), np.linalg.norm(v)
        if nu < 1e-15 or nv < 1e-15:
            return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, float(u @ v) / (nu * nv)))))
    return min(ang(a, b, c), ang(b, c, a), ang(c, a, b))


def flip_improves(p, q, r, s, sliver_deg):
    """Edge pq shared by triangles pqr and qps. True when either is a sliver
    and rotating the edge to rs raises the pair's smallest angle."""
    before = min(min_angle_deg(p, q, r), min_angle_deg(q, p, s))
    if before >= sliver_deg:
        return False
    after = min(min_angle_deg(r, s, p), min_angle_deg(s, r, q))
    return after > before + 1e-6


def rotation_is_convex(p, q, r, s, up=None):
    """The quad p-r-q-s (diagonal pq) can take diagonal rs without folding:
    both new triangles keep the orientation of the old pair. Works for 3D
    points (`up` = the old pair's summed normal) and for 2D UVs (up=None,
    signed areas)."""
    P = [np.asarray(x, dtype=np.float64) for x in (p, q, r, s)]
    p, q, r, s = P
    if up is None:
        def sa(a, b, c):
            return float((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]))
        old = [sa(p, q, r), sa(q, p, s)]
        new = [sa(r, s, q), sa(s, r, p)]
        sign = np.sign(old[0])
        return sign != 0 and all(np.sign(x) == sign for x in old + new)
    up = np.asarray(up, dtype=np.float64)
    n1, n2 = np.cross(s - r, q - r), np.cross(r - s, p - s)
    return float(n1 @ up) > 0 and float(n2 @ up) > 0


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def main() -> int:
    import bmesh
    import bpy
    a = _args()
    subject, out = Path(a["subject"]).resolve(), Path(a["out"]).resolve()
    sliver = float(a.get("sliver_deg", 12.0))
    hand_mats = a.get("materials", "Material_0,Material_0.001").split(",")
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    obj = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    me = obj.data
    from blender_scripts.authoring.hand import prune_material_slots as PMS
    before = PMS.digests(obj)
    shape_before = None
    if me.shape_keys:
        h = hashlib.sha256()
        for kb in me.shape_keys.key_blocks:
            buf = np.empty(len(kb.data) * 3, dtype=np.float32)
            kb.data.foreach_get("co", buf)
            h.update(buf.tobytes())
        shape_before = h.hexdigest()
    slots = {i for i, m in enumerate(me.materials) if m and m.name in hand_mats}
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "parameters": {"sliver_deg": sliver, "materials": hand_mats}, "refusals": []}

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    uv = bm.loops.layers.uv.active
    face_count = len(bm.faces)

    def uv_area_total():
        tot = 0.0
        for f in bm.faces:
            if f.material_index in slots:
                p = [l[uv].uv for l in f.loops]
                tot += 0.5 * abs((p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[2].x - p[0].x) * (p[1].y - p[0].y))
        return tot

    def slivers():
        return sum(1 for f in bm.faces if f.material_index in slots and len(f.verts) == 3
                   and min_angle_deg(*[v.co for v in f.verts]) < sliver)

    def uv_continuous(e):
        # the two faces agree on the UV at both ends of the edge: not a seam
        for v in e.verts:
            vals = [tuple(round(x, 6) for x in l[uv].uv) for l in e.link_loops for l in (l, l.link_loop_next) if l.vert == v]
            if len(set(vals)) > 1:
                return False
        return True

    def folded():
        # a face wound against its own vertices' normals: an edge rotation
        # across a non-convex quad folds exactly this way
        bm.normal_update()
        n = 0
        for f in bm.faces:
            if f.material_index in slots:
                vn = sum((v.normal for v in f.verts), f.normal * 0)
                if f.normal.dot(vn) < 0:
                    n += 1
        return n

    s0, a0, k0 = slivers(), uv_area_total(), folded()
    flipped = 0
    for _pass in range(4):
        cand = []
        for e in bm.edges:
            fs = e.link_faces
            if (len(fs) != 2 or not e.smooth or e.seam or any(len(f.verts) != 3 for f in fs)
                    or any(f.material_index not in slots for f in fs)
                    or fs[0].material_index != fs[1].material_index or not uv_continuous(e)):
                continue
            vp, vq = e.verts
            vr = next(v for v in fs[0].verts if v not in e.verts)
            vs = next(v for v in fs[1].verts if v not in e.verts)
            p, q, r, s = vp.co, vq.co, vr.co, vs.co
            if not flip_improves(p, q, r, s, sliver):
                continue
            up = fs[0].normal + fs[1].normal
            # orient the 3D test to the old pair: pqr must face `up`
            if float(np.cross(np.array(q - p), np.array(r - p)) @ np.array(up)) < 0:
                p, q, vp, vq = q, p, vq, vp
            if not rotation_is_convex(p, q, r, s, up):
                continue
            uvs = {}
            for f in fs:
                for l in f.loops:
                    uvs[l.vert.index] = tuple(l[uv].uv)
            if not rotation_is_convex(*(uvs[v.index] for v in (vp, vq, vr, vs))):
                continue
            cand.append(e)
        if not cand:
            break
        res = bmesh.ops.rotate_edges(bm, edges=cand, use_ccw=False)
        flipped += len(res.get("edges", []))
    s1, a1, k1 = slivers(), uv_area_total(), folded()
    report["folded_faces"] = {"before": k0, "after": k1}
    if k1 > k0:
        report["refusals"].append("rotations folded %d face(s)" % (k1 - k0))
    report["slivers"] = {"before": s0, "after": s1}
    report["edges_rotated"] = flipped
    report["uv_area"] = {"before": round(a0, 8), "after": round(a1, 8)}
    if len(bm.faces) != face_count:
        report["refusals"].append("face count changed %d -> %d" % (face_count, len(bm.faces)))
    if abs(a1 - a0) > 1e-3 * max(a0, 1e-12):
        report["refusals"].append("the hand's texture-layout area changed %.6g -> %.6g" % (a0, a1))
    if not s1 < s0:
        report["refusals"].append("sliver count did not go down (%d -> %d)" % (s0, s1))
    bm.to_mesh(me)
    bm.free()
    me.update()
    after = PMS.digests(obj)
    report["unchanged"] = {k: before[k] == after[k] for k in ("coordinates", "weights")}
    if shape_before is not None:
        h = hashlib.sha256()
        for kb in me.shape_keys.key_blocks:
            buf = np.empty(len(kb.data) * 3, dtype=np.float32)
            kb.data.foreach_get("co", buf)
            h.update(buf.tobytes())
        report["unchanged"]["shape_keys"] = h.hexdigest() == shape_before
    for k, same in report["unchanged"].items():
        if not same:
            report["refusals"].append("%s changed" % k)
    if not report["refusals"]:
        blend = out / "rigged.blend"
        bpy.ops.wm.save_as_mainfile(filepath=str(blend), copy=True)
        from blender_scripts.authoring import stage_report
        report["stage_report"] = str(stage_report.write_stage_report(
            blend, stage="hand hand_sliver_flip", extra={"report": str(out / "hand_sliver_flip.json")}))
    (out / "hand_sliver_flip.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("slivers", "edges_rotated", "uv_area", "unchanged", "refusals")}))
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
