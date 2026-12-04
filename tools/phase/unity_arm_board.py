"""R-D3/R-D4: Unity-evaluated arm point-cloud boards, stale vs fixed.

Reads the two motion-probe runtime-mesh dumps (the probe's linear blend `control_lbs` of the limb vertices, Unity world metres, front view X/Y), draws the same pose from both side by side at
1400 px height, one PNG per pose.  Point clouds, not shaded meshes: a silhouette of Unity's actual solved pose.   python -m tools.phase.unity_arm_board A.json B.json out_dir labelA labelB pose [pose ...]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load(path):
    d = json.load(open(path, encoding="utf-8"))
    out = {}
    for p in d["poses"]:
        rd = (p.get("renderers") or [{}])[0]
        if p.get("sweep") and rd.get("control_lbs") and p["sweep"] not in out:
            out[p["sweep"]] = np.array(rd["control_lbs"], float).reshape(-1, 3)
    return out


def draw(pts, box, size, title, col):
    w, h = size
    img = Image.new("RGB", (w, h), (24, 26, 30))
    x0, x1, y0, y1 = box
    sx = w / (x1 - x0)
    sy = h / (y1 - y0)
    s = min(sx, sy)
    X = ((pts[:, 0] - x0) * s).astype(int)
    Y = (h - (pts[:, 1] - y0) * s).astype(int)
    ok = (X >= 0) & (X < w) & (Y >= 0) & (Y < h)
    px = img.load()
    for a, b in zip(X[ok], Y[ok]):
        for da in (0, 1):
            for db in (0, 1):
                if a + da < w and b + db < h:
                    px[a + da, b + db] = col
    ImageDraw.Draw(img).text((12, 10), title, fill=(230, 230, 230))
    return img


def main(argv):
    a, b, out, la, lb, *poses = argv
    A, B = load(a), load(b)
    Path(out).mkdir(parents=True, exist_ok=True)
    for name in poses:
        if name not in A or name not in B:
            print("missing", name)
            continue
        both = np.vstack([A[name], B[name]])
        lo, hi = np.percentile(both, 0.5, axis=0), np.percentile(both, 99.5, axis=0)
        x0, x1 = lo[0] - 0.03, hi[0] + 0.03
        y0, y1 = lo[1] - 0.03, hi[1] + 0.03
        left = draw(A[name], (x0, x1, y0, y1), (1400, 700), "%s  %s" % (la, name), (230, 120, 100))
        right = draw(B[name], (x0, x1, y0, y1), (1400, 700), "%s  %s" % (lb, name), (110, 220, 150))
        sheet = Image.new("RGB", (1400, 1400))
        sheet.paste(left, (0, 0))
        sheet.paste(right, (0, 700))
        sheet.save(Path(out) / (name.replace("+", "_").replace(".", "_") + ".png"))
        print("wrote", name)


if __name__ == "__main__":
    main(sys.argv[1:])
