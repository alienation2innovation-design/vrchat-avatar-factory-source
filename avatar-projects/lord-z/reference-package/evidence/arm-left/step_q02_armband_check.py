"""ARMBAND CHECK in the pose the candidate is in NOW (read-only).  The upper-arm band = garment vertices of ARM_A_Garments carried rigidly by <Side>UpperArm.
Reported per side: (1) band against the TORSO skin (arm share < 0.2): band vertices inside the torso (ray parity, 5 rays, 3 votes) and the deepest;
(2) band against the ARM skin under it: for each band vertex the distance to the nearest upper-arm skin point, signed by whether the band vertex is inside the body
(skin pokes through the band) -> largest gap between band and skin, and skin-through-band count; (3) rigidity: band vertices' mutual distances against rest.
ARGS: label=<name>  out=<json under candidate/, new>"""
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
OUT = D / "candidate"
dst = OUT / str(ARGS["out"]); assert not dst.exists()
arm, body, gar = bpy.data.objects["ARM_A_Armature"], bpy.data.objects["ARM_A_Body"], bpy.data.objects["ARM_A_Garments"]
dg = bpy.context.evaluated_depsgraph_get()


def posed(ob):
    e = ob.evaluated_get(dg); pm = e.to_mesh()
    co = np.empty(len(pm.vertices) * 3, np.float32); pm.vertices.foreach_get("co", co); co = co.reshape(-1, 3).astype(float)
    pm.calc_loop_triangles(); tri = np.empty(len(pm.loop_triangles) * 3, np.int32); pm.loop_triangles.foreach_get("vertices", tri); tri = tri.reshape(-1, 3); e.to_mesh_clear()
    return co, tri


def weights(ob):
    gn = [g.name for g in ob.vertex_groups]; W = np.zeros((len(ob.data.vertices), len(gn)), np.float32)
    for v in ob.data.vertices:
        for ge in v.groups:
            W[v.index, ge.group] = ge.weight
    return gn, W


bco, btri = posed(body); gco, _ = posed(gar)
bn, BW = weights(body); gnn, GW = weights(gar)
ARMK = ("UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
any_arm = BW[:, [i for i, n in enumerate(bn) if any(k in n for k in ARMK)]].sum(1)
torso = BVHTree.FromPolygons([Vector(p) for p in bco.tolist()], btri[(any_arm < 0.2)[btri].all(1)].tolist())
RAYS = [Vector(v).normalized() for v in ((0.31, 0.2, 0.93), (-0.4, 0.83, -0.39), (0.77, -0.6, 0.2), (-0.12, -0.5, -0.86), (-0.9, 0.1, 0.42))]


def inside(bvh, P):
    votes = 0
    for d in RAYS:
        n = 0; o = P.copy()
        for _ in range(64):
            h = bvh.ray_cast(o, d)
            if h[0] is None:
                break
            n += 1; o = h[0] + d * 1e-5
        votes += n % 2
    return votes >= 3


grest = np.empty(len(gar.data.vertices) * 3, np.float32)
(gar.data.shape_keys.key_blocks[0].data if gar.data.shape_keys else gar.data.vertices).foreach_get("co", grest); grest = grest.reshape(-1, 3).astype(float)
rep = {"schema": "lead-arm-candidate-armband-check/1", "label": str(ARGS["label"]), "pose": str(STATE.get("pose_label", "")), "sides": {}}
for S in ("Left", "Right"):
    gi = gnn.index(S + "UpperArm") if S + "UpperArm" in gnn else None
    band = np.where(GW[:, gi] > 0.9)[0] if gi is not None else np.array([], int)
    if not len(band):
        rep["sides"][S] = {"band_vertices": 0}; continue
    ui = bn.index(S + "UpperArm")
    armtri = btri[(BW[:, ui] > 0.5)[btri].all(1)]
    armbvh = BVHTree.FromPolygons([Vector(p) for p in bco.tolist()], armtri.tolist())
    whole = BVHTree.FromPolygons([Vector(p) for p in bco.tolist()], btri.tolist())
    deep, n_in, gaps, through = 0.0, 0, [], 0
    for i in band:
        P = Vector(gco[i].tolist())
        if inside(torso, P):
            loc, _, _, dist = torso.find_nearest(P); n_in += 1; deep = max(deep, dist)
        loc, _, _, dist = armbvh.find_nearest(P)
        if dist is not None:
            if inside(whole, P) and not inside(torso, P):
                through += 1
            gaps.append(dist)
    g = np.array(gaps)
    sub = band[:: max(1, len(band) // 60)]
    dr = np.linalg.norm(grest[sub][:, None] - grest[sub][None], axis=2); dp = np.linalg.norm(gco[sub][:, None] - gco[sub][None], axis=2)
    rep["sides"][S] = {"band_vertices": int(len(band)), "band_vertices_inside_the_torso": n_in, "deepest_band_into_torso_mm": round(deep * 1000, 2),
                       "band_to_arm_skin_distance_mm (min, median, max)": [round(float(g.min()) * 1000, 2), round(float(np.median(g)) * 1000, 2), round(float(g.max()) * 1000, 2)],
                       "band_vertices_under_the_arm_skin (skin through the band)": through, "rigid_max_change_mm": round(float(np.abs(dr - dp).max()) * 1000, 3)}
dst.write_text(json.dumps(rep, indent=1))
