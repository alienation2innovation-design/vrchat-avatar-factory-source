import sys, json, numpy as np
sys.path.insert(0, r"C:\Projects\vrchat-avatar-factory\worktrees\relay-fix-b")
from scipy.spatial import cKDTree
from tools import relay_fidelity_calibrate as C
SC = r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad\cc3\calibration\synthetic-control"
SRC = r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb"
IFACE = r"C:\Projects\vrchat-avatar-factory\builds\_work\relay-v1\eye-topology-20261007T145716Z\repaired-working-mesh.glb"
HC = np.array([-0.000463331, 0.836947994, -0.034926996]); HALF = 0.1
src = C.Model.load(SRC)
print("source", len(src.P), len(src.F), src.P.min(0), src.P.max(0))
tree = cKDTree(src.P.astype(np.float64))
sn = src.Nn.astype(np.float64)
def stats(path, name):
    m = C.Model.load(path)
    P = m.P.astype(np.float64); F = m.F.astype(np.int64)
    cen = P[F].mean(1)
    inb = np.all(np.abs(cen - HC) <= HALF, axis=1)
    Ff = F[inb]
    e = np.concatenate([P[Ff[:, 0]] - P[Ff[:, 1]], P[Ff[:, 1]] - P[Ff[:, 2]], P[Ff[:, 2]] - P[Ff[:, 0]]])
    L = np.linalg.norm(e, axis=1) * 1000
    fn = np.cross(P[Ff[:, 1]] - P[Ff[:, 0]], P[Ff[:, 2]] - P[Ff[:, 0]])
    area = np.linalg.norm(fn, axis=1) / 2
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    c = P[Ff].mean(1)
    d, i = tree.query(c)
    ang = np.degrees(np.arccos(np.clip((fn * sn[i]).sum(1), -1, 1)))
    # also vertex-normal-vs-source at the carrier vertices (shading normals)
    out = {"name": name, "head_tris": int(len(Ff)), "edge_mm": {k: round(float(np.percentile(L, q)), 2) for k, q in (("p10", 10), ("p50", 50), ("p90", 90), ("p99", 99))},
           "facet_normal_err_deg": {k: round(float(np.percentile(ang, q)), 2) for k, q in (("p50", 50), ("p90", 90), ("p99", 99))}, "centroid_dist_to_source_mm_p95": round(float(np.percentile(d, 95)) * 1000, 3)}
    # where are the worst 1 % faces
    top = ang >= np.percentile(ang, 99)
    out["worst1pct_centroid_m"] = [round(float(x), 4) for x in c[top].mean(0)]
    out["worst1pct_spread_m"] = [round(float(x), 4) for x in c[top].std(0)]
    # error vs local edge length (binned)
    el = np.sqrt(area * 4 / np.sqrt(3)) * 1000   # equilateral-equivalent edge
    bins = [0, 3, 4, 5, 6, 8, 100]
    out["by_local_edge"] = {f"{bins[k]}-{bins[k+1]}mm": [int(((el >= bins[k]) & (el < bins[k+1])).sum()), round(float(np.percentile(ang[(el >= bins[k]) & (el < bins[k+1])], 99)), 1) if ((el >= bins[k]) & (el < bins[k+1])).sum() > 50 else None] for k in range(len(bins) - 1)}
    return out, c, ang
res = []
store = {}
for n, p in (("G01", SC + r"\G01_good_50k_seed1\carrier.glb"), ("G02", SC + r"\G02_good_65k_seed2\carrier.glb"), ("V01", SC + r"\V01_good_40k_seed3_heldout\carrier.glb"), ("INTERFACE", IFACE)):
    o, c, a = stats(p, n); res.append(o); store[n] = (c, a); print(json.dumps(o))
json.dump(res, open(r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad\workerb\facet.json", "w"), indent=1)
