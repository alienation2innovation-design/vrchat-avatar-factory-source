"""Hand repair 2, stage 0: export the rest geometry, topology, raw
weights and bone landmarks of a blend to an .npz, READ ONLY.

Stage args: --blend <path> --out <npz> [--avatar lord-z]

The export exists so the anatomical regions can be defined OFFLINE from
the mesh and the bone landmarks alone, with no reference to the gate's
weight-dominance classifier. It records the gate's own labels beside
them only so the two can be compared afterwards.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import numpy as np  # noqa: E402

from blender_scripts.authoring.hand.hr_probe import load, weights_digest  # noqa: E402


def main(argv=None):
    argv = argv if argv is not None else (
        sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--avatar", default="lord-z")
    a = ap.parse_args(argv)
    anatomy, armature, mesh, skin = load(a.blend, a.avatar)
    data = mesh.data
    to_mesh = mesh.matrix_world.inverted()
    arm_world = armature.matrix_world
    names = {g.index: g.name for g in mesh.vertex_groups}
    gnames = sorted(names.values())
    gidx = {n: i for i, n in enumerate(gnames)}
    vi, gi, wv = [], [], []
    for v in data.vertices:
        for e in v.groups:
            if e.group in names and e.weight > 0.0:
                vi.append(v.index)
                gi.append(gidx[names[e.group]])
                wv.append(float(e.weight))
    bones = []
    for b in armature.data.bones:
        h = to_mesh @ (arm_world @ b.head_local)
        t = to_mesh @ (arm_world @ b.tail_local)
        bones.append({"name": b.name, "head": list(h), "tail": list(t),
                      "parent": b.parent.name if b.parent else None})
    polys = [list(p.vertices) for p in data.polygons]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        co=np.array([list(v.co) for v in data.vertices], dtype=np.float64),
        edges=np.array([list(e.vertices) for e in data.edges], dtype=np.int64),
        poly_sizes=np.array([len(p) for p in polys], dtype=np.int64),
        poly_verts=np.array([i for p in polys for i in p], dtype=np.int64),
        poly_mat=np.array([p.material_index for p in data.polygons],
                          dtype=np.int64),
        w_vertex=np.array(vi, dtype=np.int64),
        w_group=np.array(gi, dtype=np.int64),
        w_weight=np.array(wv, dtype=np.float64),
        gate_labels=np.array([f"{l[0]}:{l[1]}" if l else ""
                              for l in skin.labels]),
        hand_vertices=np.array(skin.hand_vertices, dtype=np.int64))
    meta = {"blend": a.blend, "weights_sha256": weights_digest(mesh),
            "group_names": gnames, "bones": bones,
            "digits": {s: list(anatomy.digits_on(s)) for s in anatomy.sides},
            "joints": {d: list(anatomy.joints(d))
                       for s in anatomy.sides for d in anatomy.digits_on(s)},
            "bone_names": {f"{s}:{d}:{j}": anatomy.bone(s, d, j)
                           for s in anatomy.sides
                           for d in anatomy.digits_on(s)
                           for j in anatomy.joints(d)},
            "mesh": mesh.name, "vertices": len(data.vertices)}
    out.with_suffix(".meta.json").write_text(
        json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8",
        newline="\n")
    print("<<<HR2EXPORT>>>" + json.dumps({"vertices": len(data.vertices),
          "weights_sha256": meta["weights_sha256"]}) + "<<<END>>>")


if __name__ == "__main__":
    main()
