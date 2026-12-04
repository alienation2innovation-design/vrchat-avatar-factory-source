"""H1 diagnosis step 2: is the failure in the AUTHORED interface geometry, or created by the CB-path reconstruction (vertices projected onto the source)?
Three meshes measured with the SAME frozen cameras, masks and view_metrics:
  RAW      the reviewed interface exactly as authored (positions AND its own normals), registered into the source frame
  H1       the CB-path reconstruction that failed (positions projected onto the source, source-transferred normals)
  HYBRID   interface positions KEPT (the producer's policy), H1's source-transferred normals (corner by corner)
Host only; no thresholds touched; numbers only."""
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
reg = json.load(open(WT + r"\docs\afgen\relay-baseline\registration-record-proposal.json"))
M = np.asarray(reg["target_to_source_gltf"], float)
raw = FF.apply_registration(FF.load_glb_mesh(D + r"\repaired-working-mesh.glb"), M)
h1 = FF.load_glb_mesh(H1)
print("faces", len(raw["faces"]), len(h1["faces"]), "verts", len(raw["positions"]), len(h1["positions"]), flush=True)
rc = raw["positions"][raw["faces"]]; hc = h1["positions"][h1["faces"]]
cd = np.linalg.norm(rc - hc, axis=2) * 1000
print("corner displacement interface->H1 (mm): p50 %.3f p95 %.3f p99 %.3f max %.3f; corners moved >1mm: %d of %d" % (np.percentile(cd, 50), np.percentile(cd, 95), np.percentile(cd, 99), cd.max(), (cd > 1).sum(), cd.size), flush=True)
# hybrid: raw positions per corner, H1 normals per corner (un-indexed mesh so corners are independent)
nf = len(raw["faces"])
hyb = dict(raw)
hyb["positions"] = rc.reshape(-1, 3)
hyb["faces"] = np.arange(nf * 3, dtype=np.int64).reshape(-1, 3)
hyb["normals"] = h1["normals"][h1["faces"]].reshape(-1, 3)
hyb["uv"] = None
hyb["face_material"] = raw["face_material"]
rawu = dict(raw); rawu["positions"] = rc.reshape(-1, 3); rawu["faces"] = hyb["faces"]; rawu["normals"] = raw["normals"][raw["faces"]].reshape(-1, 3); rawu["uv"] = None
variants = {"RAW": rawu, "H1": dict(h1, uv=None), "HYBRID": hyb}
eq = dict(ctx.equivalence)
out = {"corner_displacement_mm": {"p50": float(np.percentile(cd, 50)), "p95": float(np.percentile(cd, 95)), "p99": float(np.percentile(cd, 99)), "max": float(cd.max()), "moved_gt_1mm": int((cd > 1).sum()), "corners": int(cd.size)}}
for vn, mesh in variants.items():
    out[vn] = {}
    for c in ctx.cams:
        n = c["name"]; cam = ctx.norm[n]
        r = FF.rasterize(mesh, cam)
        carr = {"depth": r["depth"], "normal": r["normal"], "material": r["material"]}
        s, smeta = FF.read_fcap(src.dir / src.geo_img[n]["file"])
        cmap = FF._material_keys(mesh["material_names"], smeta["material_names"], eq)
        m = FF.view_metrics(s, carr, cam["length_scale"], material_map=cmap, transition_mask=ctx.masks[n])
        out[vn][n] = {k: round(m[k], 4) for k in ("depth_p95_norm", "silhouette_mismatch", "normal_p99_deg", "boundary_normal_jump_excess_p99_deg")}
    print(vn, json.dumps(out[vn]), flush=True)
json.dump(out, open(WT + r"\docs\afgen\relay-false-green\h1-diagnosis\variants.json", "w"), indent=1)
