"""IS THE SHAPE A FILE EXPORTS THE SHAPE ITS COORDINATES SAY? Basis vs co, per mesh.

Blender evaluates and exports the Basis shape key when a mesh has shape
keys; `vertices.co` is what most stages read and digest. A stage that
writes coordinates without the keys leaves two shapes in one file, and
every "byte-preserved" digest over `co` then vouches for a surface
nothing renders. This probe reports, per mesh with shape keys, how many
vertices have Basis != co and by how much, with the bounding box of
the divergent set, so the claim "consistent" is a measurement.

    blender --background --python blender_scripts/qa/shape_key_basis_probe.py -- \
        --blend <a.blend> [--blend <b.blend> ...] --out <report.json>

Writes one JSON with one record per blend. It approves nothing.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import bpy
import numpy as np

NEWLINE = chr(10)


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out, key = {"blend": []}, None
    for token in argv:
        if token.startswith("--"):
            key = token[2:]
        elif key == "blend":
            out["blend"].append(token)
        elif key is not None:
            out[key] = token
            key = None
    return out


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def probe(blend):
    bpy.ops.wm.open_mainfile(filepath=str(blend))
    out = {"path": str(blend), "sha256": _sha256(blend), "meshes": {}}
    for ob in bpy.data.objects:
        if ob.type != "MESH" or not ob.data.shape_keys:
            continue
        me = ob.data
        co = np.empty(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        base = np.empty(len(me.vertices) * 3)
        me.shape_keys.key_blocks[0].data.foreach_get("co", base)
        base = base.reshape(-1, 3)
        d = np.linalg.norm(base - co, axis=1) * 1000.0
        idx = np.flatnonzero(d > 1e-3)
        rec = {"vertices": len(co), "basis_not_co": int(len(idx)), "max_mm": round(float(d.max()), 4),
               "keys": len(me.shape_keys.key_blocks)}
        if len(idx):
            bb = co[idx] * 1000.0
            rec["divergent_bbox_mm"] = [[round(float(x), 1) for x in bb.min(axis=0)],
                                        [round(float(x), 1) for x in bb.max(axis=0)]]
            rec["divergent_mm_p50_p95"] = [round(float(x), 3) for x in np.percentile(d[idx], [50, 95])]
        out["meshes"][ob.name] = rec
    out["consistent"] = all(r["basis_not_co"] == 0 for r in out["meshes"].values())
    return out


def main():
    args = _args()
    if not args["blend"] or not args.get("out"):
        raise SystemExit("REFUSED: --blend and --out are required")
    report = {"schema": "af-shape-key-basis/1", "blends": [probe(Path(b).resolve()) for b in args["blend"]]}
    out = Path(args["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, sort_keys=True) + NEWLINE, encoding="utf-8", newline="\n")
    for b in report["blends"]:
        print(b["path"], "consistent" if b["consistent"] else "DIVERGENT",
              {k: (v["basis_not_co"], v["max_mm"]) for k, v in b["meshes"].items()})


if __name__ == "__main__":
    main()
