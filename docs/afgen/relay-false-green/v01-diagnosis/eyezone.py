import sys, json, numpy as np
sys.path.insert(0, r"C:\Projects\vrchat-avatar-factory\worktrees\relay-fix-b")
from scipy.spatial import cKDTree
from tools import relay_fidelity_calibrate as C
SP = r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad"
SC = SP + r"\cc3\calibration\synthetic-control"
SRC = r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb"
IFACE = r"C:\Projects\vrchat-avatar-factory\builds\_work\relay-v1\eye-topology-20261007T145716Z\repaired-working-mesh.glb"
EYES = np.array([[0.034495273, 0.781225419, 0.040010031], [-0.035421935, 0.781033983, 0.041277639]])
src = C.Model.load(SRC)
tree = cKDTree(src.P.astype(np.float64)); sn = src.Nn.astype(np.float64)
out = []
for n, p in (("G01", SC + r"\G01_good_50k_seed1\carrier.glb"), ("G02", SC + r"\G02_good_65k_seed2\carrier.glb"), ("V01", SC + r"\V01_good_40k_seed3_heldout\carrier.glb"), ("INTERFACE", IFACE)):
    m = C.Model.load(p); P = m.P.astype(np.float64); F = m.F.astype(np.int64)
    cen = P[F].mean(1)
    for R in (0.02, 0.035):
        z = np.zeros(len(F), bool)
        for e in EYES: z |= np.linalg.norm(cen - e, axis=1) <= R
        Ff = F[z]
        L = np.linalg.norm(np.concatenate([P[Ff[:, 0]] - P[Ff[:, 1]], P[Ff[:, 1]] - P[Ff[:, 2]]]), axis=1) * 1000
        fn = np.cross(P[Ff[:, 1]] - P[Ff[:, 0]], P[Ff[:, 2]] - P[Ff[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
        d, i = tree.query(P[Ff].mean(1))
        ang = np.degrees(np.arccos(np.clip((fn * sn[i]).sum(1), -1, 1)))
        o = {"name": n, "radius_mm": R * 1000, "tris": int(len(Ff)), "edge_mm_p50": round(float(np.median(L)), 2), "edge_mm_p90": round(float(np.percentile(L, 90)), 2),
             "facet_err_deg": {"p50": round(float(np.percentile(ang, 50)), 1), "p90": round(float(np.percentile(ang, 90)), 1), "p99": round(float(np.percentile(ang, 99)), 1)}, "frac_gt20": round(float((ang > 20).mean()), 3),
             "dist_to_src_mm_p95": round(float(np.percentile(d, 95)) * 1000, 2)}
        print(json.dumps(o)); out.append(o)
json.dump(out, open(SP + r"\workerb\eyezone.json", "w"), indent=1)
