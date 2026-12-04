import sys, json, time, numpy as np
sys.path.insert(0, r"C:\Projects\vrchat-avatar-factory\worktrees\relay-fix-b")
from scipy.spatial import cKDTree
from factory.qa import face_carrier_bake as CB
from tools import relay_fidelity_carrier_control as K
SP = r"C:\Users\developer\AppData\Local\Temp\claude\C--Projects-vrchat-avatar-factory\75ee7040-6e51-43b5-b2bc-238ecfb61c7d\scratchpad\workerb"
SRC = r"C:\Projects\vrchat-avatar-factory\builds\_vault\generation\meshy\01a1027c-a3c7-727e-bb6a-4287a3b87bbe\model.glb"
EYES = np.array([[0.034495273, 0.781225419, 0.040010031], [-0.035421935, 0.781033983, 0.041277639]])
t0 = time.time()
S = CB.SourceSurface.from_glb(SRC)
print("surface", round(time.time() - t0, 1), flush=True)
tree = cKDTree(S.P)
sn = np.asarray(S.N, np.float64)
rows = []
for target, seed in [(40000, 1), (40000, 2), (40000, 3), (40000, 4), (40000, 5), (50000, 1), (50000, 3), (65000, 2), (65000, 3), (30000, 1), (30000, 3), (90000, 1)]:
    t = time.time()
    car = CB.decimate_cluster(S, target_vertices=target, focus_center=K.FOCUS_CENTRE, focus_half=K.FOCUS_HALF, focus_ratio=K.FOCUS_RATIO, seed=seed)
    P = np.asarray(car.P if hasattr(car, "P") else car.positions, np.float64); F = np.asarray(car.F if hasattr(car, "F") else car.faces, np.int64)
    cen = P[F].mean(1)
    z = np.zeros(len(F), bool)
    for e in EYES: z |= np.linalg.norm(cen - e, axis=1) <= 0.02
    Ff = F[z]
    fn = np.cross(P[Ff[:, 1]] - P[Ff[:, 0]], P[Ff[:, 2]] - P[Ff[:, 0]]); fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-30)
    d, i = tree.query(P[Ff].mean(1))
    ang = np.degrees(np.arccos(np.clip((fn * sn[i]).sum(1), -1, 1)))
    r = {"target": target, "seed": seed, "fine_cell_mm": round(car.info["coarse_cell_m"] / 4 * 1000, 3), "eye_tris20": int(len(Ff)), "eye_p90": round(float(np.percentile(ang, 90)), 1), "eye_p99": round(float(np.percentile(ang, 99)), 1), "eye_frac_gt20": round(float((ang > 20).mean()), 3), "s": round(time.time() - t, 1)}
    print(json.dumps(r), flush=True); rows.append(r)
    json.dump(rows, open(SP + r"\sweep.json", "w"), indent=1)
