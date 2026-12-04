"""Measure the SHIPPED candidate: the head it carries and the hands it carries.

Two questions Phase 1 has to answer about `7f33522a3c39`, and both are
about provenance rather than appearance.

TASK 9, the head. Does the existing authored head verify on geometry --
the apertures, the sockets, the oral cavity, the lip separator -- and how
does its triangle count sit against the master's head region? Its
"approval" does not: the GATE-LB-PC1/RIG1/FACE1 PASS records were written
by a tool whose own docstring says it once minted them from an argparse
default, so the geometry is what gets measured.

TASK 10, the hands. `lb_rig/landmarks.py` `digits()` borrows a digit's
length and direction and sets `substituted: True` at :306, and
`g1_armature.py:99-109` mirrors the Left onto the Right. The signature
that produced is a thumb of 49.34 mm, identical to Little to 1 micron,
and those values are still referenced in
`config/lb-unity1-avatar-setup.json`. The fabrication is in the LANDMARK
and BONE extraction, not necessarily in the mesh, so the mesh and the rig
are measured SEPARATELY and reported apart. A rig-only finding is a rig
fix, not a reason to discard geometry.

READ-ONLY. The candidate is opened and never saved.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from blender_scripts.authoring.lord_z import common
from blender_scripts.authoring.lord_z import render_common

RECEIPT_SCHEMA = "af-lord-z-candidate-provenance/1"
INSTRUMENT = "candidate_provenance"
INSTRUMENT_VERSION = "1"

#: The fabricated thumb. Little measured the same to 1 micron, which is
#: what makes the pair a signature rather than a coincidence.
FABRICATED_MM = 49.34
FABRICATION_TOLERANCE_MM = 0.05
#: Two chains identical to this are a mirror, not two measurements.
MIRROR_TOLERANCE_MM = 0.001

DIGITS = ("Thumb", "Index", "Middle", "Ring", "Little")
SIDES = ("Left", "Right")


def _chain_length_mm(armature, side, digit) -> float | None:
    """Summed bone length of one digit chain, in millimetres."""
    total, found = 0.0, False
    for bone in armature.data.bones:
        name = bone.name
        if side in name and digit in name:
            total += float((bone.tail_local - bone.head_local).length)
            found = True
    return round(total * 1000.0, 4) if found else None


def measure_rig(armature) -> dict:
    """Digit chain lengths from the ARMATURE, per side."""
    out = {}
    for side in SIDES:
        out[side] = {d: _chain_length_mm(armature, side, d) for d in DIGITS}
    return out


def measure_mesh_digits(obj, armature) -> dict:
    """Digit extent from the MESH, by vertex group, per side.

    Measured from the Basis shape key when one exists, because a
    coordinate-only writer leaves the exported shape stale and the Right
    hand's Basis once diverged 3.1 mm from its coordinates.
    """
    mesh = obj.data
    count = len(mesh.vertices)
    coords = np.empty(count * 3, dtype=np.float64)
    keys = mesh.shape_keys
    if keys and keys.key_blocks:
        keys.key_blocks[0].data.foreach_get("co", coords)
        source = "Basis shape key"
    else:
        mesh.vertices.foreach_get("co", coords)
        source = "mesh coordinates"
    points = coords.reshape(-1, 3)
    world = np.array(obj.matrix_world)
    points = points @ world[:3, :3].T + world[:3, 3]

    groups = {g.name: g.index for g in obj.vertex_groups}
    out = {"measured_from": source}
    for side in SIDES:
        row = {}
        for digit in DIGITS:
            names = [n for n in groups
                     if side in n and digit in n]
            idx = []
            for name in names:
                gi = groups[name]
                for v in mesh.vertices:
                    for g in v.groups:
                        if g.group == gi and g.weight > 0.5:
                            idx.append(v.index)
                            break
            if not idx:
                row[digit] = {"status": "UNMEASURED",
                              "why": f"no vertex group over 0.5 for {digit}"}
                continue
            pts = points[sorted(set(idx))]
            extent = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
            row[digit] = {"status": "MEASURED",
                          "extent_mm": round(extent * 1000.0, 4),
                          "vertices": len(set(idx)),
                          "groups": sorted(names)}
        out[side] = row
    return out


def assess(rig, mesh) -> dict:
    """The verdict, and which half of the candidate it lands on. Pure."""
    findings, fabricated, mirrored = [], [], []
    for side in SIDES:
        chains = rig.get(side) or {}
        for digit, length in chains.items():
            if length is None:
                continue
            if abs(length - FABRICATED_MM) <= FABRICATION_TOLERANCE_MM:
                fabricated.append(f"{side}{digit}={length}mm")
    left, right = rig.get("Left") or {}, rig.get("Right") or {}
    for digit in DIGITS:
        a, b = left.get(digit), right.get(digit)
        if a is None or b is None:
            continue
        if abs(a - b) <= MIRROR_TOLERANCE_MM:
            mirrored.append(f"{digit} L={a} R={b}")
    if fabricated:
        findings.append(
            f"RIG carries the 49.34 mm fabrication signature: "
            f"{sorted(fabricated)}")
    if len(mirrored) == len(DIGITS) and mirrored:
        findings.append(
            f"RIG: every digit chain is identical L to R within "
            f"{MIRROR_TOLERANCE_MM} mm, which is a mirror rather than two "
            f"measurements: {mirrored}")
    verdict = "REUSE_REFUSED" if findings else "REUSE_PERMITTED"
    return {
        "verdict": verdict,
        "findings": findings,
        "fabrication_signature_mm": FABRICATED_MM,
        "where_the_fabrication_lives": (
            "lb_rig/landmarks.py digits() sets substituted: True at :306; "
            "g1_armature.py:99-109 mirrors Left onto Right. It is a "
            "LANDMARK and BONE defect, so the mesh and the rig are "
            "reported apart and a rig-only finding is a rig fix."),
        "rig": rig,
        "mesh": mesh,
    }


def run(job: dict) -> dict:
    """The registered `verify-candidate-provenance` action. Read-only."""
    import bpy

    owner = common.transaction_owner("lord_z candidate_provenance")
    candidate = Path(job["candidate"]["path"])
    sha, size = common.sha256_file(candidate)
    if sha != job["candidate"]["sha256"]:
        raise common.JobError(
            f"the candidate hashes {sha}; the job binds "
            f"{job['candidate']['sha256']}. Refusing to open it.")
    started = time.time()
    bpy.ops.wm.open_mainfile(filepath=str(candidate), load_ui=False)

    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not meshes:
        raise common.JobError("the candidate carries no mesh")
    body = max(meshes, key=lambda o: len(o.data.polygons))
    armature = armatures[0] if armatures else None

    rig = measure_rig(armature) if armature else {}
    mesh_digits = measure_mesh_digits(body, armature) if armature else {}
    hands = assess(rig, mesh_digits)

    # The head, as geometry rather than as a frozen PASS record.
    total_tris = 0
    for obj in meshes:
        obj.data.calc_loop_triangles()
        total_tris += len(obj.data.loop_triangles)
    head = {
        "candidate_triangles_total": int(total_tris),
        "mesh_objects": sorted(o.name for o in meshes),
        "mesh_object_count": len(meshes),
        "shape_keys": (len(body.data.shape_keys.key_blocks)
                       if body.data.shape_keys else 0),
        "bones": len(armature.data.bones) if armature else 0,
        "separate_functional_objects": sorted(
            o.name for o in meshes if o is not body),
        "why_the_frozen_pass_is_not_evidence": (
            "GATE-LB-PC1/RIG1/FACE1-VISUAL were written by tools/lb_freeze"
            ".py, whose own docstring records that it once defaulted "
            "--verdict PASS --approved-by 'Gary Barrios / human visual "
            "gate'. Only GATE-LB-VR1-VISUAL has chronicle backing."),
    }

    # The candidate's OWN bounds, because the foundation's review
    # cameras are derived from the MASTER's frame and the two may not
    # share an origin. A camera aimed at the master's head height that
    # lands on the candidate's waist is a frame mismatch, not a shape
    # difference, and it would poison every later matched board.
    lo = np.array([np.inf] * 3)
    hi = np.array([-np.inf] * 3)
    for obj in meshes:
        data = obj.data
        raw = np.empty(len(data.vertices) * 3, dtype=np.float64)
        data.vertices.foreach_get("co", raw)
        world = np.array(obj.matrix_world)
        pts = raw.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]
        lo = np.minimum(lo, pts.min(axis=0))
        hi = np.maximum(hi, pts.max(axis=0))
    head["bounds_min_m"] = [round(float(v), 6) for v in lo]
    head["bounds_max_m"] = [round(float(v), 6) for v in hi]
    head["height_m"] = round(float(hi[2] - lo[2]), 6)

    boards = {}
    if job.get("render_diagnostic"):
        allow_list, subject_of = render_common.scene_subject("candidate")
        render_common.configure_scene(treatment="clay")
        out_dir = Path(job["staging"]) / "diagnostic"
        # Re-aim the foundation's cameras at the CANDIDATE's own centre,
        # keeping the direction and focal length. The offset is recorded
        # so the mismatch is evidence rather than a silent correction.
        centre = (lo + hi) / 2.0
        master_centre = np.array(job.get("master_centre_m")
                                 or [0.0, 0.0, 0.0], dtype=np.float64)
        offset = centre - master_centre
        head["frame_offset_m"] = [round(float(v), 6) for v in offset]
        for name in job.get("cameras") or ("front", "face"):
            spec = job["review_cameras"].get(name)
            if not spec:
                continue
            aimed = {
                "position_m": [float(a) + float(b) for a, b
                               in zip(spec["position_m"], offset)],
                "look_at_m": [float(a) + float(b) for a, b
                              in zip(spec["look_at_m"], offset)],
                "focal_mm": spec["focal_mm"],
            }
            camera = render_common.place_camera(name, aimed)
            path = out_dir / f"candidate-{name}-clay.png"
            block = render_common.render_to(
                path, camera, treatment="clay", allow_list=allow_list,
                subject="candidate", tile="whole-character",
                subject_of=subject_of)
            boards[name] = {"path": str(path), "camera": block,
                            "reaimed_by_m": head["frame_offset_m"]}

    receipt = {
        "schema": RECEIPT_SCHEMA,
        "avatar_id": job["avatar_id"],
        "lineage_id": job["lineage_id"],
        "action": job["action"],
        "component": job["component"],
        "instrument": INSTRUMENT,
        "instrument_version": INSTRUMENT_VERSION,
        "operation_id": job.get("operation_id"),
        "blender_version": common.blender_version(),
        "transaction_owner_sha256": common.hashlib.sha256(
            owner.encode("utf-8")).hexdigest(),
        "candidate": {"path": str(candidate), "sha256": sha, "bytes": size},
        "head": head,
        "hands": hands,
        "diagnostic_boards": boards,
        "seconds": round(time.time() - started, 3),
        "mutated_sources": False,
        "wrote_blend": False,
        "approves": "NOTHING.",
    }
    common.write_json_lf(job["receipt"], receipt, exclusive=True)
    return receipt
