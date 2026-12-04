"""Where the hand SOURCE sits on an attached hand: a measured source->body map.

READ-ONLY; writes one JSON.

WHY (Replay R1, 2026-09-26). The digit rig that shipped on the worn 0.8.1
hands reads its crease windows and its phalanx template off the hand4-a
SOURCE (`--source`), and those two calibrations are bound to that source's
sha256. It carried the source onto the body by re-deriving the connector
assembler's own affine. The P-8k hands are the same source (a collapse
decimation of welded hand4-a, the Left a reflected derivative), but they
were assembled onto a donor body and are attached here by bone frames, so
no assembler affine exists to re-derive. This measures the map instead:

  * the target is the attached hand distal of its Hand head (the P-8k
    textured hand; the collar and band are excluded), found by flooding
    through the surface from the seam -- never a half-space;
  * the model is a SIMILARITY (rotation, uniform scale, translation) with a
    REFLECTION allowed, because the Left P-8k hand is a reflected
    derivative; which one fits is measured, not assumed, and recorded;
  * eight principal-axis sign choices seed point-to-point ICP from the
    target onto the dense welded source, and the fit with the least
    residual wins;
  * the residual is the true target->source SURFACE distance
    (BVH nearest), reported p50/p95/max, so the digit rig can refuse a map
    that does not land.

    blender -b --python blender_scripts/qa/hand_source_registration.py -- \
        --source <hand4a model.glb> --subject <attached blend> \
        --connector <connector.json> --side Left --out <json>
"""
from __future__ import annotations

import hashlib
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-hand-source-registration/1"
SAMPLE = 80000
ITERATIONS = 40


def umeyama(src, dst, allow_reflection):
    """(s, R, t) minimising |s R src + t - dst|; R may be a reflection."""
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if not allow_reflection and np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    var = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var)
    return s, R, mu_d - s * R @ mu_s


def main() -> int:
    import bmesh
    import bpy
    from mathutils import Matrix, Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.kdtree import KDTree

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    source, subject = Path(a["source"]).resolve(), Path(a["subject"]).resolve()
    conn = json.loads(Path(a["connector"]).read_text(encoding="utf-8"))
    side = a["side"]
    out = Path(a["out"])

    # --- target: the attached hand distal of its Hand head ---------------------
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    rig = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    me = body.data
    pts = np.empty((len(me.vertices), 3))
    me.vertices.foreach_get("co", pts.ravel())
    M = np.array(body.matrix_world)
    pts = pts @ M[:3, :3].T + M[:3, 3]
    origin = np.asarray(conn["frame"]["origin"], dtype=np.float64)
    axis = np.asarray(conn["frame"]["normal"], dtype=np.float64)
    A = np.array(rig.matrix_world)
    head = (A @ np.array(rig.data.bones[side + "Hand"].matrix_local))[:3, 3]
    low = (A @ np.array(rig.data.bones[side + "LowerArm"].matrix_local))[:3, 3]
    if float(axis @ (head - low)) < 0:
        axis = -axis
    adj = {}
    for e in me.edges:
        i, j = e.vertices
        adj.setdefault(i, []).append(j)
        adj.setdefault(j, []).append(i)
    st = (pts - origin) @ axis
    rad = np.linalg.norm((pts - origin) - np.outer(st, axis), axis=1)
    seam = [i for i in range(len(pts)) if abs(st[i]) <= 0.004 and rad[i] <= 0.075]
    hand, queue = set(seam), list(seam)
    while queue:
        i = queue.pop()
        for j in adj.get(i, ()):
            if j not in hand and st[j] >= 0.0015:
                hand.add(j)
                queue.append(j)
    head_station = float((head - origin) @ axis)
    # WHERE THE TARGET BEGINS. By default distal of the Hand head, which was
    # right while the part sat by its bone frame; once the part is placed by
    # its anatomy (hand_attach --place girth) the palm starts ~20 mm past the
    # seam and a head cut drops it (1,561 target vertices, ICP trials 45-57
    # mm). `--distal-of-mm` cuts past only what no longer matches the source:
    # the collar and the blended wrist band.
    cut = float(a["distal_of_mm"]) / 1000.0 if a.get("distal_of_mm") else head_station
    target = pts[[i for i in hand if st[i] > cut]]
    if len(target) < 500:
        raise SystemExit("only %d hand vertices distal of the Hand head" % len(target))

    # --- source: welded and matrix-baked exactly as the digit rig does ----------
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(source))
    objs = [o for o in set(bpy.data.objects) - before if o.type == "MESH"]
    spts, stris, base = [], [], 0
    for o in objs:
        bm = bmesh.new(); bm.from_mesh(o.data)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=float(max(o.dimensions)) * 1e-5)
        bm.to_mesh(o.data); bm.free()
        o.data.transform(o.matrix_world); o.matrix_world = Matrix.Identity(4)
        o.data.calc_loop_triangles()
        v = np.empty((len(o.data.vertices), 3)); o.data.vertices.foreach_get("co", v.ravel())
        t = np.empty((len(o.data.loop_triangles), 3), dtype=np.int64)
        o.data.loop_triangles.foreach_get("vertices", t.ravel())
        spts.append(v); stris.append(t + base); base += len(v)
    spts, stris = np.vstack(spts), np.vstack(stris)
    rng = np.random.default_rng(20260926)
    sample = spts[rng.choice(len(spts), size=min(SAMPLE, len(spts)), replace=False)]
    kd = KDTree(len(sample))
    for i, p in enumerate(sample):
        kd.insert(p, i)
    kd.balance()

    # --- fit: target -> source, seeded by PCA sign choices ----------------------
    def pca(x):
        c = x.mean(axis=0)
        w, V = np.linalg.eigh(np.cov((x - c).T))
        return c, V[:, ::-1], np.sqrt(w[::-1])
    # WHAT IS FITTED. By default the attached hand itself. Once the hand is
    # placed by its ANATOMY (hand_attach --place girth) its wrist is trimmed,
    # the attached hand alone no longer anchors the fit (every seed settled
    # 45-57 mm wrong, p95 16.8 mm), and a fit to a partial target is the wrong
    # problem when the exact answer exists: fit the source to the COMPLETE
    # rest-form part (`--part`), then compose with the attach's own
    # part -> body placement matrix (`--attach`). The residual below is still
    # measured on the attached hand.
    fit_pts = target
    place = None
    if a.get("part") and a.get("attach"):
        with bpy.data.libraries.load(str(Path(a["part"]).resolve())) as (src_, dst_):
            dst_.objects = [n for n in src_.objects if n.startswith("HAND_REST_")]
        pobj = next(o for o in dst_.objects if o is not None)
        pm = np.array(pobj.matrix_world)
        pv = np.empty(len(pobj.data.vertices) * 3)
        pobj.data.vertices.foreach_get("co", pv)
        fit_pts = pv.reshape(-1, 3) @ pm[:3, :3].T + pm[:3, 3]
        att = json.loads(Path(a["attach"]).read_text(encoding="utf-8"))
        place = np.array(att["placement"]["matrix_part_to_body"], dtype=np.float64)
    ct, Vt_, wt = pca(fit_pts)
    cs, Vs, ws = pca(sample)
    s0 = float(np.sqrt((ws ** 2).sum() / (wt ** 2).sum()))
    trials = []
    for signs in product((1, -1), repeat=3):
        R = Vs @ np.diag(signs) @ Vt_.T
        s, t = s0, cs - s0 * R @ ct
        for _ in range(ITERATIONS):
            moved = (s * (R @ fit_pts.T)).T + t
            nn = np.array([kd.find(p)[1] for p in moved])
            s, R, t = umeyama(fit_pts, sample[nn], allow_reflection=True)
        moved = (s * (R @ fit_pts.T)).T + t
        err = np.array([kd.find(p)[2] for p in moved])
        trials.append({"signs": signs, "s": s, "R": R, "t": t, "rms_mm": float(np.sqrt((err ** 2).mean()) * 1000)})
    best = min(trials, key=lambda r: r["rms_mm"])

    # --- the map the digit rig needs: source -> body -----------------------------
    s, R, t = best["s"], best["R"], best["t"]
    linear = np.linalg.inv(s * R)
    offset = -linear @ t
    if place is not None:
        # source -> part, then part -> body
        linear, offset = place[:3, :3] @ linear, place[:3, :3] @ offset + place[:3, 3]
    mapped = spts @ linear.T + offset
    tree = BVHTree.FromPolygons([tuple(p) for p in mapped], [tuple(int(i) for i in f) for f in stris])
    dist = np.array([tree.find_nearest(Vector(p))[3] for p in target]) * 1000.0
    reflected = bool(np.linalg.det(linear) < 0)
    report = {
        "schema": SCHEMA, "side": side,
        "source": {"path": source.as_posix(), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                   "vertices": int(len(spts)), "triangles": int(len(stris))},
        "subject": {"path": subject.as_posix(), "sha256": hashlib.sha256(subject.read_bytes()).hexdigest()},
        "target": {"vertices": int(len(target)), "cut_station_mm": round(cut * 1000, 2),
                   "region": "attached hand distal of the cut (the Hand head unless --distal-of-mm), "
                   "flooded from the seam through the surface"},
        "model": "similarity with reflection allowed; point-to-point ICP, 8 PCA sign seeds",
        "fitted_to": ("the complete rest-form part, composed with the attach's part -> body matrix"
                      if place is not None else "the attached hand"),
        "linear": linear.tolist(), "offset": offset.tolist(),
        "scale_source_units_to_m": float(abs(np.linalg.det(linear)) ** (1.0 / 3.0)),
        "reflected": reflected,
        "trials_rms_mm": sorted(round(r["rms_mm"], 4) for r in trials),
        "residual_mm": {"p50": round(float(np.percentile(dist, 50)), 4),
                        "p95": round(float(np.percentile(dist, 95)), 4),
                        "max": round(float(dist.max()), 4)},
        "residual_is": "attached-hand vertex to the mapped source SURFACE (BVH nearest)",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("side", "reflected", "scale_source_units_to_m", "residual_mm")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
