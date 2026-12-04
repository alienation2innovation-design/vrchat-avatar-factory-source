"""UNQUALIFIED diagnostic view of the crotch apex lift on the existing fitted-source geometry (no Blender, no candidate): x-z sections through the crotch and the seam curve, before and after.
python -B crotch_apex_lift_view.py ARTIFACTS.pkl OUT.png"""
import io, pickle, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import s6t_run as T, intent_plan as IP
arts = pickle.loads(Path(sys.argv[1]).read_bytes())
a = np.load(io.BytesIO(arts["trousers.fitted_source.npz"]))
V, F = a["V"].astype(float), a["F"].astype(np.int64)
Q, info = T.crotch_apex_lift(V, F, 0.8260349719, IP.CROTCH_LIFT)
print(info)
def secs(P, y):
    t = P[F]; sel = (np.abs(t[:, :, 1].mean(1) - y) < 0.03) & (np.abs(t[:, :, 0].mean(1)) < 0.08) & (t[:, :, 2].mean(1) > 0.70) & (t[:, :, 2].mean(1) < 0.95)
    out = []
    for f in F[sel]:
        q = P[f]; ab = q[:, 1] > y; pts = []
        for i, j in ((0, 1), (1, 2), (2, 0)):
            if ab[i] != ab[j]:
                s = (y - q[i, 1]) / (q[j, 1] - q[i, 1]); pts.append(q[i] + s * (q[j] - q[i]))
        if len(pts) == 2: out.append(pts)
    return out
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
for k, y in enumerate((-0.020, 0.000)):
    for P, c in ((V, "tab:blue"), (Q, "tab:red")):
        for p in secs(P, y): ax[k].plot([p[0][0] * 1000, p[1][0] * 1000], [p[0][2], p[1][2]], color=c, lw=1)
    ax[k].plot([], [], color="tab:blue", label="fitted source"); ax[k].plot([], [], color="tab:red", label="with apex lift")
    ax[k].axhline(0.826, color="orange", ls=":", label="join floor"); ax[k].axhline(0.8318, color="gray", ls=":", label="body crotch")
    ax[k].set_xlim(-40, 40); ax[k].set_ylim(0.70, 0.90); ax[k].set_title("x-z section at y = %.0f mm" % (y * 1000)); ax[k].legend(fontsize=8)
from tools.phase import crotch_junction as CJ
for P, c, lab in ((V, "tab:blue", "fitted source"), (Q, "tab:red", "with apex lift")):
    t = P[F]; cr = np.flatnonzero((t[:, :, 0].min(1) < 0) & (t[:, :, 0].max(1) > 0) & (t[:, :, 2].min(1) < 0.90))
    ids = np.unique(F[cr].reshape(-1)); ids = ids[np.abs(P[ids, 0]) < 0.012]; o = np.argsort(P[ids, 1])
    ax[2].plot(P[ids][o, 1] * 1000, P[ids][o, 2], ".", ms=2, color=c, label=lab)
ax[2].axhline(0.826, color="orange", ls=":"); ax[2].axhline(0.8318, color="gray", ls=":"); ax[2].set_ylim(0.78, 0.90); ax[2].set_xlabel("y (mm)"); ax[2].set_title("seam vertices"); ax[2].legend(fontsize=8)
fig.suptitle("UNQUALIFIED DIAGNOSTIC: crotch apex lift on the existing fitted-source geometry (not a candidate)")
fig.tight_layout(); fig.savefig(sys.argv[2], dpi=90)
