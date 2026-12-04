"""Matched hip close-ups (orthographic, identical cameras) of the fitted Meshy source (textured), replay m14 clay and replay m15 clay, on the body.  Diagnostic.
python -B hip_closeups.py SCRATCH_CYCLE3 OUT_ROOT [TAG1,TAG2]"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO))
from tools.phase import coarse_review as CR, render_board as RB     # noqa: E402

S, out = Path(sys.argv[1]), Path(sys.argv[2])
VIEWS = [{"name": "hip_front_right", "target": [-0.12, -0.10, 0.84], "dir": [-0.45, -1, 0.1], "dist": 6, "ortho_scale": 0.34},
         {"name": "hip_right_side", "target": [-0.12, 0.0, 0.84], "dir": [-1, 0, 0.05], "dist": 6, "ortho_scale": 0.40},
         {"name": "hip_back_right", "target": [-0.12, 0.10, 0.82], "dir": [-0.45, 1, 0.1], "dist": 6, "ortho_scale": 0.34}]
base = {"res": [900, 1100], "samples": 16, "body_blend": CR.BODY_BLEND, "body": CR.BODY}
TAGS = sys.argv[3].split(",") if len(sys.argv) > 3 else ["m14", "m15"]
for tag in TAGS:
    d = S / tag
    spec = {**base, "pieces": [{"npz": str((d / "trousers.npz").resolve())}], "out": str(out / ("hip_" + tag)), "views": VIEWS}
    (out / ("hip_" + tag)).mkdir(parents=True, exist_ok=True)
    p = out / ("hip_" + tag) / "spec.in.json"
    p.write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
    print(tag, RB.render(str(p), True)["views"][0]["file"], flush=True)
d = S / TAGS[-1]
spec = {**base, "pieces": [{"npz": str((d / "review-extra" / "trousers.fitted_source_preview.npz").resolve()), "albedo": str((d / "trousers_source_albedo.png").resolve())}], "out": str(out / "hip_source"), "views": VIEWS}
(out / "hip_source").mkdir(parents=True, exist_ok=True)
p = out / "hip_source" / "spec.in.json"
p.write_text(json.dumps(spec, indent=1), encoding="utf-8", newline="\n")
print("source", RB.render(str(p), True)["views"][0]["file"], flush=True)
