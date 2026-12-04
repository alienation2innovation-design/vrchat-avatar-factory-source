"""The v2 body: cage -> weights -> Catmull-Clark -> welded smooth mesh.

Pure math, no bpy. build_body_mesh(body) is THE deterministic function
from spec body params to final geometry: the in-Blender assembler
instantiates its output verbatim, and the inspector regenerates it to
prove the scene matches. Topology (and its hash) is a constant of the
schema version; parameters only move vertices.

Height is exact: after subdivision (which pulls the crown slightly
inside the cage) the whole mesh is uniformly rescaled so the highest
vertex lands exactly on body.height_m.
"""

from __future__ import annotations

from builder.v2 import cage as cage_mod
from builder.v2 import mesh_checks, subdivide, weights as weights_mod

SUBDIVISION_LEVELS = 2


def build_body_mesh(body: dict, cage_data: dict | None = None) -> dict:
    built_cage = cage_mod.build_cage(body, cage_data)

    cage_checks = mesh_checks.validate_body_mesh(
        built_cage["verts"], built_cage["faces"], expected_boundary_edges=0
    )
    failed = [c for c in cage_checks if not c["ok"] and c["name"] != "max_dihedral_within_bound"]
    if failed:
        raise ValueError(f"body cage failed topology validation: {failed}")

    cage_weights = weights_mod.cage_weights(
        built_cage["grid_verts"], built_cage["vert_parts"]
    )

    verts, faces, attrs, face_parts = subdivide.subdivide(
        built_cage["verts"],
        built_cage["faces"],
        attrs=cage_weights,
        face_tags=built_cage["face_parts"],
        levels=SUBDIVISION_LEVELS,
    )
    final_weights = weights_mod.finalize_weights(attrs)

    # Ground + exact-height contract: subdivision pulls the sole and
    # crown caps slightly inward, so drop the mesh onto z=0 and then
    # uniformly rescale so the crown lands exactly on body.height_m.
    bottom = min(v[2] for v in verts)
    verts = [(v[0], v[1], v[2] - bottom) for v in verts]
    top = max(v[2] for v in verts)
    if top <= 0.0:
        raise ValueError("subdivided body has no height")
    scale = body["height_m"] / top
    verts = [(v[0] * scale, v[1] * scale, v[2] * scale) for v in verts]

    return {
        "verts": verts,
        "faces": faces,
        "face_parts": face_parts,
        "weights": final_weights,
        "topology_hash": mesh_checks.topology_hash(faces),
        "counts": {
            "vertices": len(verts),
            "faces": len(faces),
            "cage_vertices": len(built_cage["verts"]),
            "cage_faces": len(built_cage["faces"]),
        },
        "subdivision_levels": SUBDIVISION_LEVELS,
        "height_rescale": scale,
        "landmarks": built_cage["landmarks"],
        "cage_version": built_cage["cage_version"],
        "neck_interface": built_cage["tags"],
    }
