# -*- coding: utf-8 -*-
"""FOREARM CONNECTOR EXTRACTION (Gary 2026-09-24: "AUTHORISED: implement the
missing current-lineage Lord Z forearm-connector producer").

READ-ONLY. Opens the candidate, saves no .blend, changes no geometry. It emits
the two `af-lord-z-forearm-connector/1` records that
`hands_digits.require_connectors` has demanded since the hand component was
written and that nothing in the repository has ever produced -- the only
instances were test fixtures, so the hand component could not run at all.

THE RING IS NOT RE-CUT HERE. It is the measured wrist interface's own ordered
points, carried verbatim from `pre-authoring-geometry.json` in the candidate
frame. What this stage MEASURES is whether that authoritative curve actually
lies on this candidate's forearm surface, because a ring standing off the
surface welds into a ledge, and a connector with no such measurement is
UNMEASURED rather than fine.

Both sides are measured separately and neither is derived from the other. The
two wrists genuinely wind opposite ways -- left CCW about its normal, right CW
-- and the best X-mirror match over all 24 shifts and both directions still
leaves 9.62 mm, which is why `contracts/connectors/registry.json` says "the
right ring is NOT the left ring reflected".

Nothing here reuses the obsolete Lord Beeruz wrist connectors or any old body
collar; `factory.components.forearmconnector` refuses both by name.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from factory.components import forearmconnector as FC

from blender_scripts.authoring.lord_z import common

SIDES = ("Left", "Right")
INTERFACE_REL = "contracts/components/lord-z/pre-authoring-geometry.json"
BODY_CANDIDATES = ("af_candidate", "Beeruz_Body")
#: how far around the station a ring point may look for the surface it claims
#: to lie on; past this the nearest hit is a different part of the body
FIT_SEARCH_M = 0.12


def _subject_object():
    import bpy
    for name in BODY_CANDIDATES:
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.type == "MESH":
            return obj
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise common.JobError("the candidate carries no mesh")
    return max(meshes, key=lambda o: len(o.data.vertices))


def _world_points(obj):
    me = obj.data
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    M = np.array(obj.matrix_world)
    return co @ M[:3, :3].T + M[:3, 3]


def _triangles(obj):
    me = obj.data
    me.calc_loop_triangles()
    return np.array([[me.loops[l].vertex_index for l in t.loops] for t in me.loop_triangles],
                    dtype=np.int64)


def _limb_axis(rig, side):
    """LowerArm head -> Hand head, in world. The station's own declared axis."""
    A = np.array(rig.matrix_world)
    lo = rig.data.bones.get(side + "LowerArm")
    hd = rig.data.bones.get(side + "Hand")
    if lo is None or hd is None:
        raise common.JobError(
            "the candidate armature has no %sLowerArm/%sHand pair, so the declared "
            "station axis cannot be reproduced on it" % (side, side))
    a = np.array(lo.head_local) @ A[:3, :3].T + A[:3, 3]
    b = np.array(hd.head_local) @ A[:3, :3].T + A[:3, 3]
    chord = b - a
    length = float(np.linalg.norm(chord))
    if length <= 0.0:
        raise common.JobError("the %s limb axis has zero length" % side)
    return a, chord / length, length


def _fit_report(ring, points, tris, centre):
    """Nearest distance from every ring point to the candidate surface.

    Restricted to faces near the station: a tilted wrist plane's half-space
    sweeps the lower body, and an unrestricted nearest-point would happily
    report a hit on a thigh. `assemble_region.py:1466` records the same class
    -- the half-space "contained the feet".
    """
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    centres = points[tris].mean(axis=1)
    near = np.nonzero(np.linalg.norm(centres - centre, axis=1) <= FIT_SEARCH_M)[0]
    if len(near) == 0:
        raise common.JobError(
            "no candidate face lies within %.0f mm of the declared station: the ring "
            "does not belong to this candidate" % (FIT_SEARCH_M * 1000))
    bm = bmesh.new()
    verts = np.unique(tris[near])
    remap = {int(v): i for i, v in enumerate(verts)}
    bverts = [bm.verts.new(Vector(points[int(v)])) for v in verts]
    bm.verts.ensure_lookup_table()
    for t in tris[near]:
        try:
            bm.faces.new((bverts[remap[int(t[0])]], bverts[remap[int(t[1])]],
                          bverts[remap[int(t[2])]]))
        except ValueError:
            pass
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    d = []
    for p in ring:
        hit = tree.find_nearest(Vector(p))
        if hit is None or hit[0] is None:
            bm.free()
            raise common.JobError("a ring point found no surface within the station window")
        d.append(float((Vector(p) - hit[0]).length))
    bm.free()
    d = np.array(d) * 1000.0
    return {"max_mm": round(float(d.max()), 6), "mean_mm": round(float(d.mean()), 6),
            "p95_mm": round(float(np.percentile(d, 95)), 6),
            "samples": int(len(d)), "faces_searched": int(len(near)),
            "search_radius_m": FIT_SEARCH_M,
            "method": ("nearest point on the candidate surface within the station "
                       "window, never a half-space")}


def _boundary_row_faces(points, tris, centre, normal, radius):
    """How many faces one boundary row at this seam carries.

    This is the only term of the weld's triangle delta that is not fixed by the
    ring count, so it is measured here rather than estimated later.
    """
    s = (points - centre) @ normal
    distal_v = s > 0.0
    distal_f = np.array([bool(all(distal_v[int(x)] for x in t)) for t in tris])
    centres = points[tris].mean(axis=1)
    seed = [int(i) for i in np.nonzero(distal_f)[0]
            if np.linalg.norm(centres[i] - centre) <= radius]
    from collections import defaultdict
    ef = defaultdict(list)
    for fi, t in enumerate(tris):
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for e in ((a, b), (b, c), (c, a)):
            ef[tuple(sorted(e))].append(fi)
    seen, stack = set(seed), list(seed)
    while stack:
        f = stack.pop()
        t = tris[f]
        a, b, c = int(t[0]), int(t[1]), int(t[2])
        for e in ((a, b), (b, c), (c, a)):
            for g in ef[tuple(sorted(e))]:
                if g not in seen and distal_f[g]:
                    seen.add(g)
                    stack.append(g)
    # the rim: faces of the removed region that touch a vertex on the cut
    rim_v = {int(x) for f in seen for x in tris[f] if abs(s[int(x)]) <= 0.004}
    row = [f for f in seen if any(int(x) in rim_v for x in tris[f])]
    return {"faces_distal_attached_at_the_seam": len(seen),
            "one_boundary_row_faces": len(row),
            "rim_vertices_within_4mm_of_the_cut": len(rim_v)}


def run_extract(job: dict) -> dict:
    import bpy


    started = time.time()
    operation = str(job.get("operation_id") or "unset")
    out_dir = Path(job["staging"]) / "stage-forearm-connector"
    out_dir.mkdir(parents=True, exist_ok=True)
    timeline, problems = [], []

    def mark(what):
        timeline.append({"t_s": round(time.time() - started, 1), "step": what})

    repo_root = Path(job.get("repo_root") or ".")
    subject = Path(job["subject"]["path"])
    subject_sha, _ = common.sha256_file(subject)
    declared = job["subject"].get("sha256")
    if declared and declared != subject_sha:
        raise common.JobError(
            "the subject is not the declared candidate: measured %s" % subject_sha)

    geo_path = repo_root / INTERFACE_REL
    geo = json.loads(geo_path.read_text(encoding="utf-8"))
    interfaces = geo["interfaces"]

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    mark("candidate opened read-only")

    obj = _subject_object()
    rig = next((o for o in bpy.data.objects if o.type == "ARMATURE"), None)
    if rig is None:
        raise common.JobError("the candidate carries no armature, so no limb axis exists")
    for pb in rig.pose.bones:
        pb.rotation_mode = "XYZ"
        pb.rotation_euler = (0.0, 0.0, 0.0)
        pb.location = (0.0, 0.0, 0.0)
        pb.scale = (1.0, 1.0, 1.0)
    bpy.context.view_layer.update()

    points = _world_points(obj)
    tris = _triangles(obj)
    mark("candidate measured: %d vertices, %d triangles" % (len(points), len(tris)))

    records, welds = {}, {}
    for side in SIDES:
        blk = interfaces[FC.INTERFACE_KEY[side]]
        loop = blk["loop"]
        recon = blk.get("reconciled_into_candidate_frame") or {}
        if not recon.get("ordered_points_m"):
            raise common.JobError(
                "%s has no reconciled candidate-frame curve; the master-frame points "
                "may not be used on a candidate" % FC.INTERFACE_KEY[side])
        ring = np.asarray(recon["ordered_points_m"], dtype=np.float64)
        centre = np.asarray(recon["centroid_m"], dtype=np.float64)
        normal = np.asarray(loop["normal"], dtype=np.float64)
        normal = normal / np.linalg.norm(normal)

        origin, axis, chord_mm = _limb_axis(rig, side)
        declared_axis_mm = float(blk["station"]["axis_length_mm"])
        measured_axis_mm = round(chord_mm * 1000.0, 4)
        if abs(measured_axis_mm - declared_axis_mm) > 2.0:
            problems.append(
                "%s limb axis measures %.4f mm against the contract's %.4f mm"
                % (side, measured_axis_mm, declared_axis_mm))

        fit = _fit_report(ring, points, tris, centre)
        fit["candidate_sha256"] = subject_sha
        doc = FC.build_record(side, ring, subject_sha, blk, axis, fit,
                              station=dict(blk["station"],
                                           measured_axis_length_mm=measured_axis_mm))
        bad = FC.refusals(doc, interface_block=blk)
        if bad:
            problems.extend("%s connector: %s" % (side, p) for p in bad)
        records[side] = doc
        welds[side] = _boundary_row_faces(points, tris, centre, normal, 0.075)
        mark("%s connector built: fit max %.4f mm over %d points"
             % (side, fit["max_mm"], fit["samples"]))

    pair = FC.pair_refusals(records["Left"], records["Right"])
    problems.extend("pair: %s" % p for p in pair)

    for side, doc in records.items():
        path = out_dir / ("forearm-connector-%s.json" % side.lower())
        path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")

    verdict = "EXTRACTED" if not problems else "REFUSED"
    receipt = {
        "schema": "af-lord-z-forearm-connector-receipt/1",
        "operation_id": operation,
        "verdict": verdict,
        "read_only": True,
        "wrote_blend": False,
        "subject": {"path": str(subject), "sha256": subject_sha},
        "interface_record": INTERFACE_REL,
        "candidate": {"object": obj.name, "vertices": int(len(points)),
                      "triangles": int(len(tris))},
        "connectors": {side: {"path": str(out_dir / ("forearm-connector-%s.json" % side.lower())),
                              "record_sha256": FC.record_sha256(doc),
                              "ring_digest": doc["ring_digest"],
                              "winding": doc["winding"]["sense"],
                              "perimeter_m": doc["perimeter_m"],
                              "fit_to_candidate": doc["fit_to_candidate"]}
                       for side, doc in records.items()},
        "weld_terms_measured_for_the_budget": welds,
        "problems": problems,
        "approves": "NOTHING. This stage produces an interface record and welds nothing.",
        "timeline": timeline,
        "seconds": round(time.time() - started, 1),
    }
    payload = json.dumps(
        receipt, indent=2, sort_keys=True,
        default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n"
    (out_dir / "receipt.json").write_text(payload, encoding="utf-8", newline="\n")
    # THE STAGE WRITES ITS DECLARED RECEIPT ITSELF. The wrapper does not do it,
    # and a stage that writes only into its own staging subdirectory exits with
    # every measurement already correct on disk -- a false RED, which is the
    # same class as a false green and is just as much a defect.
    Path(job["receipt"]).parent.mkdir(parents=True, exist_ok=True)
    Path(job["receipt"]).write_text(payload, encoding="utf-8", newline="\n")
    # NO STAGE REPORT. A stage report is the PRODUCER hashing what it just
    # saved, and this stage saves no .blend -- writing one would vouch for a
    # candidate this process did not produce, which `stage_report` refuses by
    # SystemExit rather than by exception. The read-only stages that came
    # before this one (medallion_verify, uv_material_verify) write none either.
    if problems:
        raise common.JobError("forearm connector REFUSED: %s" % "; ".join(problems[:6]))
    return receipt
