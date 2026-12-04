"""v5j/ship renders: body (clay) + any number of npz garment pieces with colours, several views, through the Blender capacity-one lock queue.
    python -m tools.phase.k_render <out_dir> <geom_dir> piece.npz=r,g,b[,name] ... [--views lower|full|head]
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.phase import phase_renders as PR  # noqa: E402

LOWER = [{"name": "front", "target": [0, 0, 0.62], "dir": [0, -1, 0], "dist": 3, "ortho_scale": 1.45}, {"name": "back", "target": [0, 0, 0.62], "dir": [0, 1, 0], "dist": 3, "ortho_scale": 1.45},
         {"name": "right", "target": [0, 0, 0.62], "dir": [-1, 0, 0], "dist": 3, "ortho_scale": 1.45}, {"name": "threeq", "target": [0, 0, 0.62], "dir": [-0.6, -1, 0.15], "dist": 3, "ortho_scale": 1.45},
         {"name": "cuff_closeup", "target": [0.2, 0.0, 0.26], "dir": [0.3, -1, 0.1], "dist": 1, "ortho_scale": 0.30}]
FULL = [{"name": n, "target": [0, 0, 0.95], "dir": d, "dist": 3, "ortho_scale": 2.15} for n, d in (("full_front", [0, -1, 0]), ("full_back", [0, 1, 0]), ("full_left", [1, 0, 0]), ("full_threeq", [-0.6, -1, 0.15]))]

NECK = [{"name": n, "target": [0, 0, 1.46], "dir": d, "dist": 3, "ortho_scale": 0.55} for n, d in (("neck_front", [0, -1, 0]), ("neck_threeq", [-0.6, -1, 0.2]), ("neck_right", [-1, 0, 0]), ("neck_back", [0, 1, 0]))]
HEAD = [{"name": n, "target": [0, -0.08, 1.58], "dir": d, "dist": 3, "ortho_scale": 0.42} for n, d in (("head_front", [0, -1, 0]), ("head_threeq", [-0.6, -1, 0.15]), ("head_right", [-1, 0, 0]), ("head_back", [0, 1, 0]))]


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    views = LOWER
    if "--views" in sys.argv:
        views = {"lower": LOWER, "full": FULL, "neck": NECK, "head": HEAD}[sys.argv[sys.argv.index("--views") + 1]]
        a = [x for x in a if x not in ("lower", "full", "neck", "head")]
    out, geom, pieces = Path(a[0]).resolve(), Path(a[1]), a[2:]
    tmp = PR.B / "clothing-ready" / "render-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    objs = PR.split_objects(geom / "asm-v5.npz", tmp, "kbody")
    for p in pieces:
        path, col = p.split("=")
        c = col.split(",")
        objs.append({"npz": path, "name": Path(path).stem, "color": [float(x) for x in c[:3]]})
    PR.run({"out": str(out), "res": [900, 1100], "objects": objs, "views": views}, tmp, "k")
    print("rendered", out)


if __name__ == "__main__":
    main()
