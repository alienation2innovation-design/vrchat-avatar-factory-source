"""Board of the clothing-ready body (long order phase 6): source row / candidate clay row / silhouette strip over the full set (front/back/sides, hands, head, every join), from the body-only blend."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import torso_board as TB  # noqa: E402

B = Path(r"C:\Projects\vrchat-avatar-factory\builds\_work\base-v1")


def main(it, geom_dir):
    jd = B / "assembly" / "jobs" / it
    uv = json.loads((REPO / f"docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready/{it}/uv-bake.json").read_text("utf-8"))
    rep = json.loads((Path(geom_dir) / "asm-v5-geometry.json").read_text("utf-8"))
    z = np.load(Path(geom_dir) / "asm-v5.npz")
    V = z["V"]
    lo, hi = V.min(0), V.max(0)
    cen = ((lo + hi) / 2).tolist()
    ortho = round(float((hi - lo).max()) * 1.12, 3)
    views = [TB.v("full_front", [cen[0], -8, cen[2]], cen, ortho), TB.v("full_back", [cen[0], 8, cen[2]], cen, ortho), TB.v("left_side", [8, cen[1], cen[2]], cen, ortho), TB.v("right_side", [-8, cen[1], cen[2]], cen, ortho),
             TB.v("head_front", [0, -6, 1.6], [0, -0.05, 1.6], 0.5), TB.v("head_side", [6, 0, 1.6], [0, -0.05, 1.6], 0.5),
             TB.v("hand_left", [6, -0.1, 0.9], [0.62, -0.05, 0.85], 0.45), TB.v("hand_right", [-6, -0.1, 0.9], [-0.62, -0.05, 0.85], 0.45)]
    for name, j in rep["joins_final"].items():
        c = np.asarray(j["centre"], float)
        views.append(TB.v("join_" + name.replace("|", "__"), [c[0], 6 if "tail" in name else -6, c[2]], c.tolist(), 0.42))
    src = None
    for p in sorted((B / "assembly" / "jobs").glob("asm-v5*/view-source-*.npz")):
        if it in p.name:
            src = p
    work = jd / "board_work"
    TB.render_rows(REPO, work, src, Path(uv["bodyonly_blend"]), views, modes=("source", "cand_geo", "cand_normal"))
    out = REPO / f"docs/r14/evidence/base-v1/candidate5/assembly/clothing-ready/{it}/board"
    out.mkdir(parents=True, exist_ok=True)
    (out / "reference_views.json").write_text(json.dumps(views, indent=1), "utf-8")
    files = TB.compose(work, views, out, f"CLOTHING-READY body {it} (hands + face objects reused, pending Gary; not promoted)", garment_mask_mm=5.0)
    print(json.dumps({"board": str(out / "BOARD.png"), "files": len(files)}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
