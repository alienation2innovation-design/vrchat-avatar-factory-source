"""v5g G3: add the plate-silhouette column to every reference panel of a board: `ref_<view>_sil.png` beside each `ref_<view>.png` (the judged panel is untouched, so its sha and verdicts stay valid), plus
`silhouette-panels.json`.   python -m tools.phase.silhouette_overlay <board_dir> <geom_dir>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from factory.avatar import plate_silhouette as PS, reference_images as RI, reference_panel as RP  # noqa: E402


def main(board_dir, geom_dir):
    bd = Path(board_dir)
    z = np.load(Path(geom_dir) / "asm-v5.npz")
    V, F = z["V"].astype(float), z["F"].reshape(-1, 3).astype(np.int64)
    cams = RI.binding()["cameras"]
    cand = {v: PS.rasterize(V, F, v, cams) for v in RI.VIEWS}
    plate = {v: binary_erosion(np.asarray(Image.open(RI.BLUEPRINT / f"mask-{v}-body-only.png").convert("L")) > 127, iterations=PS.MASK_MARGIN_PX) for v in RI.VIEWS}
    out = {}
    for vw in RP.board_views(bd):
        eye, at = np.asarray(vw["eye"], float), np.asarray(vw["at"], float)
        d = (eye - at) / max(np.linalg.norm(eye - at), 1e-9)
        if np.abs(d).max() < 0.9:
            continue
        pv = RI.view_for_normal(d)
        p = bd / "reference" / f"ref_{vw['name']}.png"
        if not p.is_file():
            continue
        panel = Image.open(p).convert("RGB")
        h = panel.size[1]
        im, st = PS.overlay_panel(cand[pv], plate[pv], pv, at, float(vw["ortho"]), (h, h), cams)
        col = Image.new("RGB", (panel.size[0] + h, h))
        col.paste(panel, (0, 0))
        col.paste(im, (panel.size[0], 0))
        sp = bd / "reference" / f"ref_{vw['name']}_sil.png"
        col.save(sp)
        out[f"ref_{vw['name']}"] = {"plate_view": pv, "panel": str(sp), **st}
    (bd / "silhouette-panels.json").write_text(json.dumps(out, indent=1), "utf-8")
    for k, v in out.items():
        print(k, v["plate_view"], v["boundary_p95_mm"], v["boundary_max_mm"], v["iou"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
