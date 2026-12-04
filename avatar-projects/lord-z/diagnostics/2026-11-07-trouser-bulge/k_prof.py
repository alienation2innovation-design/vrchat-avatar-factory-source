"""Where is the bulge: profile of each trouser leg in its own leg frame, for rest, skinning alone and the driven result, plus Corr contributions at the widest band."""
import pickle, sys, json
from pathlib import Path
import numpy as np
from tools.phase import component_digest as CD
S = Path(sys.argv[1]); d = pickle.load(open(S / "k_iso.pkl", "rb"))
A = Path(r"C:/Projects/vrchat-avatar-factory/builds/_avatar")
out, keys, bind, host = d["out"], d["keys"], d["bind"], d["host"]
snap = CD.load(A / "_component-snapshots/7b4650754d7c02d2fe9b3fcf843e45466c44b06522e2925cfedca02a9a55ff6d")
print(list(snap["rig"])[:6]); rig = snap["rig"]
b = rig.get("bones") if isinstance(rig, dict) and "bones" in rig else rig
print(type(b), (list(b)[:3] if hasattr(b, "__iter__") else ""))
print(json.dumps(next(iter(b.values())) if isinstance(b, dict) else b[0])[:300])
# leg vertices by dominant side at rest (Unity x sign: -x blender mapped, keep Unity's sign), only trouser vertices below the crotch
L = host[(bind[host, 0] > 0)]; R = host[(bind[host, 0] < 0)]
print("leg x>0 n", len(L), "x<0 n", len(R))
BANDS = np.arange(0.20, 0.90, 0.05)


def prof(V, ids, sign):
    rows = []
    for y0 in BANDS:
        m = np.abs(V[ids, 1] - y0) < 0.02
        if m.sum() < 5:
            rows.append((y0, np.nan, np.nan, np.nan)); continue
        p = V[ids][m]
        rows.append((y0, np.percentile(sign * p[:, 0], 95), np.percentile(p[:, 2], 95), np.percentile(p[:, 2], 5)))
    return np.array(rows)


for side, ids, sign in (("x>0", L, 1), ("x<0", R, -1)):
    print("\n=== leg", side, "| band y: outer lateral mm for rest | then each pose driven; then forward/back z")
    poses = ["rest", "w0", "w1", "w2", "w3", "w4", "w5"]
    tab = {p: prof(out[p]["Vu"], ids, sign) for p in poses}
    print("y    " + " ".join(f"{p:>6}" for p in poses) + "   | front z " + " ".join(f"{p:>6}" for p in poses))
    for i, y in enumerate(BANDS):
        print(f"{y:.2f} " + " ".join(f"{tab[p][i,1]*1000:6.0f}" for p in poses) + "   |         " + " ".join(f"{tab[p][i,2]*1000:6.0f}" for p in poses))
    # taper per pose from recorded criterion idea: outer max minus hem outer
    for p in poses:
        t = tab[p]; ok = ~np.isnan(t[:, 1]); wide = np.nanargmax(t[:, 1]); print(p, "widest band y %.2f outer %.0f mm; hem (y .20) %.0f; taper %.0f mm; front max z %.0f at y %.2f" % (BANDS[wide], t[wide, 1] * 1000, t[0, 1] * 1000, (t[wide, 1] - t[0, 1]) * 1000, np.nanmax(t[:, 2]) * 1000, BANDS[np.nanargmax(t[:, 2])]))
print("\n=== skin-only vs driven outer-lateral difference at each band for w2 and w5 (heaviest knee key), both legs (mm)")
for p in ("w0", "w2", "w5"):
    for side, ids, sign in (("x>0", L, 1), ("x<0", R, -1)):
        a = prof(out[p]["S0"], ids, sign); c = prof(out[p]["Vu"], ids, sign)
        print(p, side, "lat", np.round((c[:, 1] - a[:, 1]) * 1000).tolist(), "fwd", np.round((c[:, 2] - a[:, 2]) * 1000).tolist())
