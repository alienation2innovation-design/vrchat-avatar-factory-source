"""H1 diagnosis step 3: which interface triangles drive the failing tails?  HYBRID mesh (interface positions kept, source-transferred normals), same frozen cameras/masks.
Per camera: (a) the normal_p99 tail (pixels outside the mask with normal error >= the camera's own p99), (b) the boundary pairs with excess > 60 deg, (c) pixels counted by
depth_defect / normal_defect.  Each pixel is attributed to the rasterised triangle and classified by: material group, triangle size, facing, reversed winding, distance to the eye."""
import json, sys, numpy as np
WT = r"C:\Projects\vrchat-avatar-factory\worktrees\relay-fix-b"
sys.path.insert(0, WT)
from factory.qa import face_fidelity as FF
from tools import relay_fidelity_calibrate as C
SP = r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad"
R = r"C:\Projects\vrchat-avatar-factory"
D = R + r"\builds\_work\relay-v1\eye-topology-20261007T145716Z"
OUT = SP + r"\wb-out"
H1 = OUT + r"\calibration\synthetic-control\REFERENCE_interface_reconstruction\carrier.glb"
SRC = R + r"\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb"
ctx, built, prop = C.real_context(WT, SRC, D + r"\repaired-working-mesh.glb", D + r"\eye-topology.json", WT + r"\docs\afgen\relay-baseline\registration-record-proposal.json",
                                  WT + r"\docs\afgen\relay-baseline\operational-contract-proposal.json", cache_dir=OUT)
src = C.Source(ctx, WT, OUT)
M = np.asarray(json.load(open(WT + r"\docs\afgen\relay-baseline\registration-record-proposal.json"))["target_to_source_gltf"], float)
raw = FF.apply_registration(FF.load_glb_mesh(D + r"\repaired-working-mesh.glb"), M)
h1 = FF.load_glb_mesh(H1)
nf = len(raw["faces"]); rc = raw["positions"][raw["faces"]]
hyb = dict(raw); hyb["positions"] = rc.reshape(-1, 3); hyb["faces"] = np.arange(nf * 3, dtype=np.int64).reshape(-1, 3)
hyb["normals"] = h1["normals"][h1["faces"]].reshape(-1, 3); hyb["uv"] = None
fm = np.asarray(raw["face_material"]); mnames = raw["material_names"]
e01, e12, e20 = (np.linalg.norm(rc[:, i] - rc[:, (i + 1) % 3], axis=1) * 1000 for i in range(3))
maxedge = np.maximum(np.maximum(e01, e12), e20)
gn = np.cross(rc[:, 1] - rc[:, 0], rc[:, 2] - rc[:, 0]); gn /= np.maximum(np.linalg.norm(gn, axis=1, keepdims=True), 1e-30)
vn = h1["normals"][h1["faces"]].mean(1); vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
rev = (gn * vn).sum(1) < 0
cen = rc.mean(1)
EYES = np.array([[0.034495273, 0.781225419, 0.040010031], [-0.035421935, 0.781033983, 0.041277639]])
deye = np.min([np.linalg.norm(cen - e, axis=1) for e in EYES], axis=0) * 1000
print("triangles", nf, "group counts", {mnames[i]: int((fm == i).sum()) for i in range(len(mnames))}, "reversed (winding vs transferred normals)", int(rev.sum()),
      "reversed by group", {mnames[i]: int((rev & (fm == i)).sum()) for i in range(len(mnames))}, "reversed within 40mm of an eye", int((rev & (deye < 40)).sum()), flush=True)
print("maxedge bins (mm) tri counts", {f"{a}-{b}": int(((maxedge >= a) & (maxedge < b)).sum()) for a, b in ((0, 3), (3, 6), (6, 10), (10, 20), (20, 1000))}, flush=True)
def cls(t):
    return {"group_eye_patch": float((fm[t] == 1).mean()) if len(t) else 0, "reversed": float(rev[t].mean()) if len(t) else 0, "edge_gt10mm": float((maxedge[t] > 10).mean()) if len(t) else 0,
            "edge_gt20mm": float((maxedge[t] > 20).mean()) if len(t) else 0, "within_25mm_of_eye": float((deye[t] < 25).mean()) if len(t) else 0}
res = {"tri_class_share_all": cls(np.arange(nf))}
tot = {"tail": [], "bnd": []}
for c in ctx.cams:
    n = c["name"]; cam = ctx.norm[n]
    r = FF.rasterize(hyb, cam)
    carr = {"depth": r["depth"], "normal": r["normal"], "material": r["material"]}
    s, smeta = FF.read_fcap(src.dir / src.geo_img[n]["file"])
    mk = np.asarray(ctx.masks[n], bool)
    cs, cc = ~np.isnan(s["depth"]), ~np.isnan(carr["depth"]); joint = cs & cc; pop = joint & ~mk
    ang = np.full(joint.shape, 0.0); ang[pop] = FF._angle_deg(carr["normal"][pop].astype(float), s["normal"][pop].astype(float))
    p99 = np.percentile(ang[pop], 99)
    tail = pop & (ang >= p99)
    t_tail = r["tri"][tail]
    # bad = pixels over 30 degrees
    bad = pop & (ang > 30)
    # boundary pairs excess > 60
    bt = []
    for a, b in ((np.s_[:, :-1], np.s_[:, 1:]), (np.s_[:-1, :], np.s_[1:, :])):
        diff = (mk[a] != mk[b]) & joint[a] & joint[b]
        ys, xs = np.nonzero(diff)
        oa = (ys + (a[0].start or 0), xs + (a[1].start or 0)); ob = (ys + (b[0].start or 0), xs + (b[1].start or 0))
        ja = FF._angle_deg(carr["normal"][oa].astype(float), carr["normal"][ob].astype(float)); sa = FF._angle_deg(s["normal"][oa].astype(float), s["normal"][ob].astype(float))
        ex = np.maximum(0, ja - sa); sel = ex > 60
        for pa, pb in ((oa, ob),):
            ta, tb = r["tri"][pa][sel], r["tri"][pb][sel]
            bt.append(np.concatenate([ta, tb]))
    t_b = np.concatenate(bt) if bt else np.zeros(0, int)
    pop_t = r["tri"][pop]
    # distinct bad triangles
    ub = np.unique(r["tri"][bad]); ut = np.unique(t_tail)
    res[n] = {"normal_p99": round(float(p99), 2), "pop_px": int(pop.sum()), "px_gt30deg": int(bad.sum()), "px_gt30_frac": round(float(bad.sum() / pop.sum()), 4),
              "tail_px": int(tail.sum()), "tail_distinct_tris": int(len(ut)), "tail_class": cls(t_tail), "pop_class": cls(pop_t), "gt30_distinct_tris": int(len(ub)), "gt30_class_by_tri": cls(ub),
              "boundary_gt60_pairs_tris": int(len(np.unique(t_b))), "boundary_gt60_class": cls(t_b[t_b >= 0]) if len(t_b) else None,
              "boundary_gt60_backface_fraction": None}
    # facing of boundary triangles: camera direction
    d = np.asarray(c["target"], float) - np.asarray(c["position"], float); d /= np.linalg.norm(d)
    if len(t_b):
        tb = np.unique(t_b[t_b >= 0]); res[n]["boundary_gt60_backface_fraction"] = round(float(((gn[tb] @ d) > 0).mean()), 3)
        res[n]["boundary_gt60_front_tri_depthbehind"] = None
    print(n, json.dumps(res[n]), flush=True)
json.dump(res, open(WT + r"\docs\afgen\relay-false-green\h1-diagnosis\attribute.json", "w"), indent=1)
