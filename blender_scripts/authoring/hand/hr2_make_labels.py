"""Write the hash-addressed independent-regions labels file (NO Blender).

usage: python hr2_make_labels.py <base export.npz> <out regions.json>

The labels are computed from the reference export's MESH and BONE
LANDMARKS by `hr2_regions.build`. The reference (base) gate owners and the
reference hand polygons are recorded beside them, FROZEN, so a later
measurement can look at exactly the same vertices and triangles whatever a
repair does to the weights.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.hand import hr2_regions as R  # noqa: E402


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main(npz_path, out_path):
    npz_path = Path(npz_path)
    d = np.load(npz_path)
    meta = json.load(open(npz_path.with_suffix(".meta.json")))
    co = d["co"] * 1000.0
    bones = {b["name"]: {k: (np.array(v) * 1000.0
                             if k not in ("name", "parent") else v)
                         for k, v in b.items()} for b in meta["bones"]}
    built = R.build(co, d["edges"], bones)
    doc = R.labels_document(built, file_sha(npz_path))
    hop = R.hop_to_boundary(built["region"], d["edges"])
    doc["hop_to_region_boundary"] = {str(v): h for v, h in hop.items()}
    doc["labels_sha256"] = hashlib.sha256(json.dumps(
        doc["labels"], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    doc["t_owner"] = {str(i): round(float(built["t_owner"][i]), 4)
                      for i in range(len(co)) if built["region"][i]}
    doc["geometric_owner"] = {str(i): str(built["owner"][i])
                              for i in range(len(co)) if built["region"][i]}
    gate = d["gate_labels"]
    doc["frozen_reference"] = {
        "what": "the reference export's gate owners and hand polygons, "
                "frozen so later measurements cannot be redirected",
        "reference_weights_sha256": meta["weights_sha256"],
        "owner": {str(int(v)): str(gate[v]) for v in d["hand_vertices"]},
    }
    hand = set(int(v) for v in d["hand_vertices"])
    sizes, verts = d["poly_sizes"], d["poly_verts"]
    polys, at = [], 0
    for p, n in enumerate(sizes):
        vs = verts[at:at + n]
        at += n
        if any(int(v) in hand for v in vs):
            polys.append(p)
    doc["frozen_reference"]["hand_polygons"] = polys
    doc["frozen_reference"]["hand_triangles"] = int(sum(
        sizes[p] - 2 for p in polys))
    body = {k: doc[k] for k in ("schema", "method", "parameters", "inputs",
                                "crotches", "labels", "t_owner",
                                "geometric_owner", "frozen_reference",
                                "hop_to_region_boundary")}
    doc["content_sha256"] = hashlib.sha256(json.dumps(
        body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    print(json.dumps({"content_sha256": doc["content_sha256"],
                      "counts": doc["counts"],
                      "hand_polygons": len(polys),
                      "hand_triangles": doc["frozen_reference"][
                          "hand_triangles"]}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
