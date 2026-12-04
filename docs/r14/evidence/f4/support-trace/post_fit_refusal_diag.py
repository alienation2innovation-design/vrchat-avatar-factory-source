"""HOST DIAGNOSTIC (cycle 3; no writer, nothing saved).  Attempt 2 produced its coarse prefit and refused in post-fit/tail_rim (2 face edges above 4x).  Where are they, what moves them, and what does the rim step do to them?

python -B docs/r14/evidence/f4/support-trace/post_fit_refusal_diag.py <attempt_dir>"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_make as MK, s6t_run as T, deformation_integrity as DI, budget_ledger as BLG

d = Path(sys.argv[1])
FLAGS = ["--intent", "contracts/components/lord-z/intent/trousers.json", "--out", str(d), "--lobe-seeds", "C:/s/t3/seeds.npz", "--hybrid-off", "0.0038", "--h0", "0.012", "--h1", "0.035", "--snap", "0.014", "0.034", "--eps", "0.3", "--source-fit",
         "--registration", "landmark-piecewise", "--crotch-offset", "-0.0045", "--notch-hold", "--env-cap", "0.5:0.075,0.62:0.032,0.74:0.012,0.9:0.005", "--layer-cap", "0.007,0.55,0.70", "--budget", "10500"]
kw = MK.build_run_args(MK.make_parser().parse_args(FLAGS))
z = np.load(d / "trousers.prefit.npz")
loV, loF = z["V"].astype(np.float64), z["F"]
BODY = np.load("C:/s/z1/lod-z2.npz")
BV, BF = BODY["V"].astype(float), BODY["F"]
parts = T.body_parts()
tri = loV[loF]
area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2)
T.GUARD.clear(); T.GUARD.update(collapse_budget_m2=area / BLG.allocation_for("trousers")["delivery_tris"], collapse_spent_m2=0.0)
orig = T.ClothLedger.step


def step(self, name, vertices):
    try:
        return orig(self, name, vertices)
    except DI.DeformationError as e:
        A, B, F = self.last, np.asarray(vertices), self.faces
        old = np.linalg.norm(A[F] - np.roll(A[F], -1, axis=1), axis=2); new = np.linalg.norm(B[F] - np.roll(B[F], -1, axis=1), axis=2)
        st = np.argwhere(new > 4 * np.maximum(old, 1e-6))
        out = {"stage": name, "problems": e.report["problems"], "edges": []}
        for fi, ei in st[:6]:
            i, j = F[fi, ei], F[fi, (ei + 1) % 3]
            out["edges"].append({"old_mm": round(float(old[fi, ei]) * 1000, 2), "new_mm": round(float(new[fi, ei]) * 1000, 2), "at_xyz_mm": [round(float(x) * 1000) for x in A[i]], "move_mm": [round(float(np.linalg.norm(B[i] - A[i])) * 1000, 1), round(float(np.linalg.norm(B[j] - A[j])) * 1000, 1)]})
        print(json.dumps(out), flush=True)
        Path(__file__).with_name("post-fit-refusal-diag.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
        raise


T.ClothLedger.step = step
try:
    T.run_post(loV, loF, BV, BF, parts, kw["hybrid"], kw["lobes"], kw["shape_cfg"])
    print("post-fit passed on replay")
except DI.DeformationError:
    pass


# candidate correction (NOT applied to the pipeline, no attempt left): the post-fit rim hold moves the loop per vertex like source-fit did; smooth its move along the loop
from tools.phase import surface_distance as SD
md = SD.MeshDistance(BV, BF)
orig_rim = T.tail_rim
for window in (9, 21):
    def rim_smooth(V, F, BV_, BF_, parts_, window=window, **k):
        X, rim = orig_rim(V, F, BV_, BF_, parts_, **k)
        loop = np.asarray(rim["loop_index_vertices"], np.int64)
        X2 = X.copy()
        X2[loop] = V[loop] + T.loop_smooth((X - V)[loop], window)
        return X2, rim
    T.tail_rim = rim_smooth
    T.GUARD.update(collapse_spent_m2=0.0)
    try:
        V2, fit = T.run_post(loV, loF, BV, BF, parts, kw["hybrid"], kw["lobes"], kw["shape_cfg"])
        nv = np.asarray(fit["tail_rim"]["notch_index_vertices"], np.int64)
        cl = md.distance(V2[nv]) * 1000
        print("window", window, "post-fit PASSES; rim clearance final bytes mm min/mean/max", [round(float(x), 2) for x in (cl.min(), cl.mean(), cl.max())], "applied max mm", round(fit["applied_displacement_max_mm"], 1), flush=True)
    except DI.DeformationError as e:
        print("window", window, "REFUSED", e.report["stage"], e.report["problems"], flush=True)
T.tail_rim = orig_rim
