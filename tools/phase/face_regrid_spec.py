"""Host-side: derive a successor face spec from a previous one (numpy/scipy).  Re-grids each lid patch so it covers the painted outline's dark rim (dilate_mm) and carries edge_d for the feathered height; sets the lid/mouth parameters.

    python tools/phase/face_regrid_spec.py in_spec.json out_spec.json --tag z2g --dilate-mm 1.4 --raise-mm 0.5 --feather-mm 1.6 --rim-iters 6
Every path in the spec that carries the old tag is rewritten to the new one; nothing else about the avatar is read."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from tools.phase import face_prep as FP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("dst")
ap.add_argument("--old-tag", default="z2f"); ap.add_argument("--tag", required=True)
ap.add_argument("--dilate-mm", type=float, default=1.4); ap.add_argument("--raise-mm", type=float, default=0.5); ap.add_argument("--feather-mm", type=float, default=1.6)
ap.add_argument("--min-raise-mm", type=float, default=0.2); ap.add_argument("--rim-iters", type=int, default=6); ap.add_argument("--rim-taubin", type=int, default=0); ap.add_argument("--tip-gain", type=float, default=0.0); ap.add_argument("--no-lash", action="store_true"); ap.add_argument("--smooth-iters", type=int, default=0); ap.add_argument("--lat-edge", type=float, default=0.0); ap.add_argument("--lat-width", type=float, default=0.0)
a = ap.parse_args()
spec = json.load(open(a.src))
for k in ("out_blend", "report", "albedo_out", "normal_out"):
    spec[k] = spec[k].replace(a.old_tag, a.tag)
spec["blend"] = spec["blend"]
for side, ec in spec["eyes"].items():
    g = FP.regrid_eye(ec["nodes_xz"], a.dilate_mm / 1000.0, tip_gain=a.tip_gain)
    for k in ("nodes_xz", "top_xz", "t", "tris", "edge_d"):
        ec[k] = g[k]
    ec["polygon_xz"] = g["polygon_xz"]
    if a.no_lash:
        ec["lash_cell"] = ec["lid_cell"]
spec["lid"] = {"raise_mm": a.raise_mm, "sink_mm": spec["lid"]["sink_mm"], "feather_mm": a.feather_mm, "min_raise_mm": a.min_raise_mm, **({"smooth_iters": a.smooth_iters} if a.smooth_iters else {})}
spec["mouth"]["rim_smooth"] = 1.0
spec["mouth"]["rim_iters"] = a.rim_iters
if a.lat_edge:
    spec["mouth"]["lat_edge"] = a.lat_edge; spec["mouth"]["lat_width"] = a.lat_width
if a.rim_taubin:
    spec["mouth"]["rim_taubin"] = a.rim_taubin
json.dump(spec, open(a.dst, "w"), indent=1)
print("wrote", a.dst, {s: len(e["nodes_xz"]) for s, e in spec["eyes"].items()})
