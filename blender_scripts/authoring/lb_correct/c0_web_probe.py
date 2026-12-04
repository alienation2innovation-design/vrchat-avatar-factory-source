"""C0 -- what the Middle-Little web is actually made of.

`q10` proved the web exists and where it sits (0.224 to 0.428 up both
digits, 2.350mm apart on the right and 4.110mm on the left, with a
neighbouring digit holding up to 0.48 of a vertex). It did not say what
SHAPE the connecting geometry is, and the right repair depends entirely
on that:

  * a thin STRIP of quads spanning a 2mm gap can be dissolved and the
    two boundaries closed independently
  * geometry that is genuinely CONTINUOUS -- the digits modelled as one
    lump with a crease -- cannot be separated without authoring new
    surface, which is a modelling decision rather than a repair

So this measures the local topology before anything is cut: which
vertices take part, how they connect, whether any vertex is shared by
both digits, and what the bridge looks like as a graph.

Reads the frozen master. Writes nothing but its own report.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
_root = str(REPO_ROOT)
while _root in sys.path:
    sys.path.remove(_root)
sys.path.insert(0, _root)

import bpy  # noqa: E402

from blender_scripts.authoring.lb_correct import common  # noqa: E402


def _probe(obj, labels) -> dict:
    mesh = obj.data
    pairs = {}
    for polygon in mesh.polygons:
        seen = {labels[i] for i in polygon.vertices if labels[i]}
        if len(seen) < 2:
            continue
        key = " + ".join(sorted("".join(s) for s in seen))
        row = pairs.setdefault(key, {
            "faces": [], "vertices": set(), "sides": {}})
        row["faces"].append({
            "index": polygon.index,
            "corners": len(polygon.vertices),
            "verts": [int(i) for i in polygon.vertices],
            "labels": ["".join(labels[i]) if labels[i] else "-"
                       for i in polygon.vertices],
        })
        for i in polygon.vertices:
            row["vertices"].add(int(i))
            tag = "".join(labels[i]) if labels[i] else "unlabelled"
            row["sides"][tag] = row["sides"].get(tag, 0) + 1

    out = {}
    for key, row in pairs.items():
        faces = row["faces"]
        quads = sum(1 for f in faces if f["corners"] == 4)
        tris = sum(1 for f in faces if f["corners"] == 3)
        # Is the bridge a STRIP? Every face in a strip shares an edge
        # with the next, and the whole thing is two rows of vertices.
        verts = sorted(row["vertices"])
        # How many faces does each participating vertex touch? A strip
        # interior vertex touches 2 of the bridge's faces; a vertex
        # buried in continuous surface touches more.
        touches = {v: 0 for v in verts}
        for face in faces:
            for v in face["verts"]:
                touches[v] += 1
        out[key] = {
            "faces": len(faces),
            "quads": quads,
            "tris": tris,
            "vertices_involved": len(verts),
            "corner_labels": row["sides"],
            "max_bridge_faces_per_vertex": max(touches.values()),
            "vertices": verts,
            "face_detail": faces,
        }
    return out


def _unlabelled_between(obj, labels) -> dict:
    """Vertices in a bridge face that belong to NEITHER digit.

    These matter: if the bridge's middle row is unlabelled, the web has
    its own geometry and deleting it leaves a clean hole. If every
    vertex belongs to one digit or the other, the digits are directly
    sewn together.
    """
    counts = {"labelled": 0, "unlabelled": 0}
    for polygon in obj.data.polygons:
        seen = {labels[i] for i in polygon.vertices if labels[i]}
        if len(seen) < 2:
            continue
        for i in polygon.vertices:
            counts["labelled" if labels[i] else "unlabelled"] += 1
    return counts


def main() -> None:
    started = time.time()
    job = common.job_from_argv()
    out_dir = Path(job["out_dir"])
    common.guard_output(out_dir / "c0_web_probe.json")

    bpy.ops.wm.open_mainfile(filepath=str(common.SOURCE_BLEND),
                             load_ui=False)
    body = bpy.data.objects[common.SHELL]
    labels = common.vertex_digit_labels(body)

    payload = {
        "stage": "c0_web_probe",
        "source": str(common.SOURCE_BLEND),
        "mesh": body.name,
        "vertices": len(body.data.vertices),
        "polygons": len(body.data.polygons),
        "bridges": _probe(body, labels),
        "bridge_corner_labels": _unlabelled_between(body, labels),
        "wall_seconds": round(time.time() - started, 3),
    }
    common.write_json(out_dir / "c0_web_probe.json", payload)

    summary = {key: {"faces": row["faces"],
                     "quads": row["quads"], "tris": row["tris"],
                     "vertices_involved": row["vertices_involved"],
                     "corner_labels": row["corner_labels"]}
               for key, row in payload["bridges"].items()}
    common.announce({"stage": "c0_web_probe", "ok": True,
                     "bridges": summary})


if __name__ == "__main__":
    main()
