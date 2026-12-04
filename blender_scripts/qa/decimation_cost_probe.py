"""What each decimation ratio costs the approved hand shape.

WHY THIS EXISTS. hand4-a arrives at 965,257 vertices against 28,353 for
the WHOLE of Lord Z -- 34x the density. That is unshippable on its own
terms, and it is also what made the attachment impossible: cutting it
gave a wrist ring of 1,533 vertices against the forearm's 61, and
bridging loops that mismatched by 25x produced 1,081 true non-manifold
edges.

So the density has to come down. The question is HOW FAR, and that is
not a matter of taste: Gary's ruling freezes the approved hand
appearance outside the transition mask, so any reduction that visibly
moves a claw or a fingertip is refused regardless of what it does for
the topology.

This measures the cost instead of guessing it. For each candidate
ratio it reports max, p99 and mean surface deviation, in millimetres at
the PLACEMENT scale -- because a deviation in the part's own arbitrary
units is not a number anyone can judge.

Read-only. It imports the vaulted GLB, decimates COPIES in memory, and
writes one JSON file. The vault is never touched and nothing is saved.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {}
    for i in range(0, len(argv) - 1, 2):
        out[argv[i].lstrip("-").replace("-", "_")] = argv[i + 1]
    return out


def _nearest_max(src, kept, chunk=64):
    """Max/p99/mean distance from each src point to its nearest kept one.

    Brute force against the WHOLE kept set. scipy is deliberately absent
    from this repo, and a subsampled target set does not approximate
    this -- it inflates every distance by however far the nearest real
    survivor was excluded.
    """
    each = np.empty(len(src), dtype=np.float64)
    at = 0
    for part in np.array_split(src, max(1, len(src) // chunk)):
        d = np.linalg.norm(part[:, None, :] - kept[None, :, :],
                           axis=2).min(axis=1)
        each[at:at + len(d)] = d
        at += len(d)
    return each


def main() -> int:
    import bpy

    args = _args()
    glb = Path(args["glb"])
    out_path = Path(args["out"])
    mm_per_unit = float(args.get("mm_per_unit", 145.493))
    ratios = [float(r) for r in args.get(
        "ratios", "0.50,0.30,0.15,0.08,0.05,0.03,0.02").split(",")]
    probes = int(args.get("probes", 20000))

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise SystemExit("the GLB carried no mesh")

    source = np.vstack([
        np.array([tuple(v.co) for v in o.data.vertices], dtype=np.float64)
        for o in meshes])
    step = max(1, len(source) // probes)
    probe = source[::step]

    report = {
        "schema": "af-decimation-cost/1",
        "glb": glb.as_posix(),
        "blender": bpy.app.version_string,
        "mm_per_unit": mm_per_unit,
        "mm_per_unit_why": (
            "the ONE uniform placement scale from the attachment "
            "contract. The part's own units are arbitrary, so a "
            "deviation quoted in them is not judgeable."),
        "verts_before": int(len(source)),
        "probe_sample": {"probes": int(len(probe)), "one_in": step},
        "read_only": ("copies are decimated in memory; the vaulted GLB "
                      "is not modified and nothing is saved"),
        "ratios": [],
    }

    for ratio in ratios:
        kept_all = []
        for obj in meshes:
            copy = obj.copy()
            copy.data = obj.data.copy()
            bpy.context.collection.objects.link(copy)
            bpy.context.view_layer.objects.active = copy
            mod = copy.modifiers.new("probe_decimate", "DECIMATE")
            mod.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=mod.name)
            kept_all.append(np.array([tuple(v.co) for v in copy.data.vertices],
                                     dtype=np.float64))
            bpy.data.objects.remove(copy, do_unlink=True)
        kept = np.vstack([k for k in kept_all if len(k)])
        each = _nearest_max(probe, kept)
        row = {
            "ratio": ratio,
            "verts_after": int(len(kept)),
            "max_mm": round(float(each.max()) * mm_per_unit, 4),
            "p99_mm": round(float(np.percentile(each, 99.0)) * mm_per_unit, 4),
            "mean_mm": round(float(each.mean()) * mm_per_unit, 4),
        }
        report["ratios"].append(row)
        print("ratio %-6s verts %-8d max %8.3f mm  p99 %7.3f  mean %7.3f"
              % (ratio, row["verts_after"], row["max_mm"], row["p99_mm"],
                 row["mean_mm"]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8", newline="\n")
    print("<<<DECIMATION_COST_OK>>>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
