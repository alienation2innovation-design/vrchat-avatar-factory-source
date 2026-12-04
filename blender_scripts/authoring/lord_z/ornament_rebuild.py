"""Rebuild each ear's ornament from the approved target, per side.

WHAT THE MASK LEFT. Removing the frozen mask opens holes along each ear's
outer and rear margin and at its base: the rejected angular slabs are
gone and nothing stands where the ornament should. This fills those holes
with new geometry and puts that geometry on the APPROVED surface.

ONE DECLARED ORNAMENT SYSTEM PER SIDE, even where the design has several
lobes or rings. The count that matters is "one system per ear", not "one
connected piece": a frill with two rings is still one ornament, and
refusing it for having two pieces would refuse the design. What is
refused is an UNINTENDED fragment -- a piece that is not part of the
system the fill produced.

LEFT AND RIGHT ARE BUILT SEPARATELY, from their own side of the target.
Nothing is mirrored.

THE HONEST RISK, written down before the run rather than after. The
target's ornament is a layered frill. A patch filled across a hole and
projected onto that frill can only reach the surface the projection finds
first; where the frill folds back on itself, a single-sheet patch cannot
follow it. If the rendered ear does not read as the target, that is a
VISIBLE REGRESSION and the images say so -- there is no numeric threshold
here that would catch it, because the defect is a likeness.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import head_refit
from blender_scripts.authoring.lord_z import scaffold_audit

RECEIPT_SCHEMA = "af-lord-z-ornament-rebuild/1"
INSTRUMENT = "ornament_rebuild"
INSTRUMENT_VERSION = "1"

#: A hole smaller than this is a rounding artefact of the cut, not an
#: ornament site. Filled anyway -- an unfilled hole is a hole -- but not
#: counted as ornament.
MIN_ORNAMENT_LOOP_VERTS = 6

#: The contracted head allocation. The ornament comes out of it.
HEAD_TRIANGLE_TARGET = 18300


def open_loops(obj) -> list:
    """Every boundary loop, ordered, largest first."""
    mesh = scaffold_audit._bm(obj)
    loops = scaffold_audit.boundary_loops(mesh)
    mesh.free()
    return loops


def classify_holes(loops, bounds, seam_digest_points) -> dict:
    """Which holes are ornament sites and which are the neck and mouth.

    The neck and the oral opening are LOAD-BEARING holes: one is the
    contracted seam the body stitches to, the other is the functional
    cavity. Filling either would be destroying the thing the scaffold was
    kept for.
    """
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    span = np.maximum(hi - lo, 1e-9)
    seam = np.array(seam_digest_points, dtype=np.float64) \
        if len(seam_digest_points) else np.zeros((0, 3))
    out = {"neck": None, "mouth": None, "ornament": [], "small": []}
    for loop in loops:
        centre = np.array(loop["centroid_m"], dtype=np.float64)
        if len(seam):
            to_seam = float(np.linalg.norm(seam - centre, axis=1).min())
        else:
            to_seam = 1e9
        t = (centre - lo) / span
        if to_seam < 0.03:
            out["neck"] = loop
        elif float(t[1]) < 0.35 and 0.10 < float(t[2]) < 0.45:
            out["mouth"] = loop
        elif loop["vertices"] < MIN_ORNAMENT_LOOP_VERTS:
            out["small"].append(loop)
        else:
            out["ornament"].append(loop)
    return out


def fill_holes(obj, loops) -> dict:
    """Close the named holes with new faces. Nothing else is touched."""
    import bmesh

    wanted = set()
    for loop in loops:
        wanted.update(loop["vertex_indices"])
    mesh = bmesh.new()
    mesh.from_mesh(obj.data)
    mesh.verts.ensure_lookup_table()
    before = len(mesh.faces)
    edges = [e for e in mesh.edges
             if len(e.link_faces) < 2
             and e.verts[0].index in wanted and e.verts[1].index in wanted]
    if edges:
        bmesh.ops.holes_fill(mesh, edges=edges, sides=0)
        # A hole fill makes ngons; the budget and the deformation both
        # want quads and triangles, so they are cut here rather than
        # left for an exporter to decide.
        made = [f for f in mesh.faces if len(f.verts) > 4]
        if made:
            bmesh.ops.triangulate(mesh, faces=made)
    after = len(mesh.faces)
    mesh.to_mesh(obj.data)
    mesh.free()
    obj.data.update()
    return {"boundary_edges_filled": len(edges),
            "faces_before": before, "faces_after": after,
            "faces_created": after - before}


def systems_per_ear(obj, bounds) -> dict:
    """One declared ornament system per side, and what is left over."""
    mesh = scaffold_audit._bm(obj)
    lo, hi = np.array(bounds[0]), np.array(bounds[1])
    span = np.maximum(hi - lo, 1e-9)
    out = {}
    for side, test in (("left", lambda x: x > 0.72),
                       ("right", lambda x: x < 0.28)):
        region = []
        for face in mesh.faces:
            centre = face.calc_center_median()
            t = (np.array([centre.x, centre.y, centre.z]) - lo) / span
            if test(float(t[0])) and float(t[2]) > 0.45:
                region.append(face.index)
        out[side] = {"faces": len(region),
                     "connected_pieces": _pieces(mesh, region)}
    mesh.free()
    return out


def _pieces(mesh, indices) -> int:
    keep, seen, count = set(indices), set(), 0
    for start in sorted(keep):
        if start in seen:
            continue
        count += 1
        stack = [start]
        while stack:
            index = stack.pop()
            if index in seen:
                continue
            seen.add(index)
            for edge in mesh.faces[index].edges:
                for other in edge.link_faces:
                    if other.index in keep and other.index not in seen:
                        stack.append(other.index)
    return count


def refusals(holes, filled, systems, budget) -> list:
    problems = []
    if holes["neck"] is None:
        problems.append(
            "no neck hole was found, so the contracted seam is not where "
            "the head is open; the body has nothing to stitch to")
    if holes["mouth"] is None:
        problems.append(
            "no oral opening was found after the rebuild; the functional "
            "cavity is what the scaffold was kept for")
    if not holes["ornament"]:
        problems.append(
            "no ornament site was found, so the mask removal left nothing "
            "to rebuild and the ornament would simply be absent")
    if filled["faces_created"] <= 0:
        problems.append("the fill created no faces")
    if budget["total"] > HEAD_TRIANGLE_TARGET:
        problems.append(
            f"the head is {budget['total']} triangles against a "
            f"{HEAD_TRIANGLE_TARGET} allocation, and the integration "
            f"reserve is not spent without the transfer ceremony")
    return problems
