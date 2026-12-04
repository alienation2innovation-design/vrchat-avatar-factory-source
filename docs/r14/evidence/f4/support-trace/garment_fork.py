"""HOST DIAGNOSTIC: the saved a2 source garment's OWN leg merge (fork) height in the registered body frame, from its cross-section topology (the body's crotch is measured the same way in garment_support.crotch_height).  python -B docs/r14/evidence/f4/support-trace/garment_fork.py"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
src = open(Path(__file__).with_name("window_diagnostic.py"), encoding="utf-8").read().split("out = {")[0]
src = src.replace("REPO = Path(__file__).resolve().parents[5]", "REPO = Path(%r)" % str(REPO)).replace('OUT = Path(__file__).with_name("window-diagnostic.json")', "OUT = None")
exec(compile(src, "diag", "exec"))
F = gk
res = {}
# loops of the garment's own cross-section, counting only the loops that carry a leg-sized extent (a section clipped from folds can add tiny loops)
def loops(z):
    d = w[F][:, :, 2] - z
    pos = d > 0
    cut = pos.any(1) & ~pos.all(1)
    parent = {}
    def find(a):
        while parent.setdefault(a, a) != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    for tri, p in zip(F[cut], pos[cut]):
        ends = [(min(tri[i], tri[j]), max(tri[i], tri[j])) for i, j in ((0, 1), (1, 2), (2, 0)) if p[i] != p[j]]
        parent[find(ends[0])] = find(ends[1])
    groups = {}
    for a in list(parent):
        groups.setdefault(find(a), []).append(a)
    big = []
    for g_ in groups.values():
        vid = np.unique(np.array([e for pair in g_ for e in pair]))
        xy = w[vid][:, :2]
        ext = xy.max(0) - xy.min(0)
        if max(ext) > 0.12:
            big.append([round(float(xy[:, 0].min()), 3), round(float(xy[:, 0].max()), 3)])
    return big
for z in np.arange(0.50, 0.96, 0.02):
    b = loops(float(z))
    res[round(float(z), 2)] = b
    print("z %.2f  big loops %d  x-extents %s" % (z, len(b), b), flush=True)
Path(__file__).with_name("garment-fork.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
