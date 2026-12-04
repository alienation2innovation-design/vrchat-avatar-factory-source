"""v5i J4: the harem trousers' elasticated ankle cuff: a rolled band over the last 28 mm (a 7 mm roll) with a 1.2 mm groove where it joins the gathered leg, a faired clean hem, repaired to the clearance floor.
python -m tools.phase.harem_cuff <geom_dir> <in_npz> <out_dir>"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import garment_shell as GS, clearance as CL  # noqa: E402
geom, inp, out = sys.argv[1:4]
out = Path(out); out.mkdir(parents=True, exist_ok=True)
z = np.load(Path(geom) / "asm-v5.npz"); V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
t = np.load(inp); S, Fd = t["V"].copy(), t["F"]
n = CL.vertex_normals(S, Fd, smooth=2)
h = np.clip((S[:, 2] - 0.19) / 0.028, 0, 1)
roll = 0.007 * np.sin(np.pi * h) * (h < 1.0) * (S[:, 2] < 0.45)
groove = np.clip(1 - ((S[:, 2] - 0.2225) / 0.0015) ** 2, 0, 1) * 0.0012 * (S[:, 2] < 0.45)
P = S + (roll - groove)[:, None] * n
bm = GS.boundary_mask(Fd, len(P))
P = GS.fair_boundary(P, Fd, bm, 30)
P[bm & (P[:, 2] < 0.205), 2] = 0.19
P, hist = GS.repair(P, Fd, V, F, min_clearance_mm=2.4, rounds=20)
r = GS.verify(P, Fd, V, F); r["triangles"] = int(len(Fd)); r["cuff"] = "7 mm roll over 28 mm, 1.2 mm groove"
np.savez(out / "harem-v3.npz", V=P, F=Fd); (out / "harem-v3.json").write_text(json.dumps(r, indent=1), "utf-8"); print(r)
