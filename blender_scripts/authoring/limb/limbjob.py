"""The bpy driver for the Zyvrax limb author. Four jobs, one module.

    survey   read the subject and dump everything the offline solver
             needs: rest geometry, weights, the region classification,
             the rig's own skinning matrices per pose, and Blender's
             OWN evaluated positions as the control the solver's linear
             blend skinning has to reproduce.
    author   apply one field to the base mesh AND every shape-key
             block, save a candidate.
    verify   the strengthened freeze, the silhouette in both poses, the
             base-mesh/Basis identity, and the clavicle envelope.
    render   frames for the visual comparison, hash-indexed.

WHY THE SURVEY EXISTS AT ALL. Authoring is a search: choose a field,
look at the silhouette it produces in the pose the reference is defined
in, reject it, refine. Doing that inside Blender costs a 27 MB file
open per iteration. Doing it against a dump costs milliseconds, and it
is exactly as trustworthy provided the dump's own skinning is checked
against Blender's — which `survey` does, and records, rather than
assuming.

BLENDER EXITS 0 ON AN UNCAUGHT EXCEPTION. Measured on this pin. Every
job here exits through `os._exit` with a status Blender cannot swallow,
and every caller passes `--expect-output` naming the files a successful
run must write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

try:                                              # pragma: no cover
    import bpy
    from mathutils import Matrix, Quaternion, Vector
except Exception:                                 # pragma: no cover
    bpy = None
    Matrix = Quaternion = Vector = None

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:                # pragma: no cover
    sys.path.insert(0, str(REPO_ROOT))

from blender_scripts.authoring.limb import limbfield as lf  # noqa: E402
from blender_scripts.authoring.motion import (  # noqa: E402
    limb_silhouette_probe as probe,
    region_contract as rc,
    shoulder_candidates as sc,
)

SCHEMA = "af-limb-author/1"
MODULE_VERSION = "1.0.0"

#: The corrected rig. Z4 repaired the clavicle's weights on the shipped
#: master and Z5 brought the base mesh back onto the Basis; this file
#: carries both, so neither correction is reproduced here.
SUBJECT_UNDER_BUILDS = (
    "_work/lord-beeruz/7.3.0-pc-basis-repair/z5_basis_repair.blend")
CANDIDATE_DIR_UNDER_BUILDS = "_work/lord-beeruz/8.0.0-pc-limb-candidate"


class LimbJobError(RuntimeError):
    """The job could not be run against this subject."""


# ---------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------


def _sha256(path):                                # pragma: no cover
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(path, record):                         # pragma: no cover
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return path


def _mat_rows(m):                                 # pragma: no cover
    return [[float(m[r][c]) for c in range(4)] for r in range(4)]


def _sole_z():                                    # pragma: no cover
    """The floor the stature fractions are measured from.

    The MINIMUM z over every mesh vertex in the scene, which is what
    `rescued/p3_silhouette` used and what every committed `sil_*` row
    is anchored to. Taken at REST and reused for the posed rows,
    because a pose that lifts the feet must not move the datum.
    """
    lo = None
    for ob in bpy.data.objects:
        if ob.type != "MESH":
            continue
        mw = ob.matrix_world
        for v in ob.data.vertices:
            z = (mw @ v.co).z
            lo = z if lo is None or z < lo else lo
    if lo is None:
        raise LimbJobError("no mesh in the scene; there is no sole datum")
    return lo


def _skin_matrices(armature):                     # pragma: no cover
    """Per bone, the matrix linear blend skinning applies, ARMATURE space.

    `pose_bone.matrix @ bone.matrix_local.inverted()` is exactly what
    Blender's armature deform multiplies a rest vertex by. Dumping it
    lets the solver reproduce the deformation off-Blender; the survey
    then checks that reproduction against Blender's own evaluated mesh
    rather than trusting the identity.
    """
    out = {}
    for pb in armature.pose.bones:
        bone = armature.data.bones[pb.name]
        out[pb.name] = _mat_rows(pb.matrix @ bone.matrix_local.inverted())
    return out


def _evaluated_local(mesh_obj):                   # pragma: no cover
    dg = bpy.context.evaluated_depsgraph_get()
    dg.update()
    ev = mesh_obj.evaluated_get(dg)
    me = ev.to_mesh()
    out = [tuple(v.co) for v in me.vertices]
    ev.to_mesh_clear()
    return out


def _row_provenance(points, sole_z, mesh_name, limit=6):  # pragma: no cover
    """For every spec row, WHICH vertices set the half-width.

    The section-6 rows are height fractions taken off the concept
    sheet. Whether a row named `elbow` lands on this rig's elbow is a
    question about this rig, and the honest way to answer it is to name
    the vertices the number came from and say where they sit relative
    to the joints — not to assume the label transfers.
    """
    rows = probe.half_width_rows(points, sole_z, probe.RIG_STATURE_MM)
    out = []
    for row in rows:
        z = row["z_m"]
        near = [(abs(p[0]), i, p) for i, p in enumerate(points)
                if abs((p[2] - z) * 1000.0) <= probe.BAND_MM]
        near.sort(key=lambda t: -t[0])
        out.append({
            "station": row["station"],
            "z_m": z,
            "half_width_mm": row["half_width_mm"],
            "spec_half_width_mm": row["spec_half_width_mm"],
            "residual_mm": round(row["half_width_mm"]
                                 - row["spec_half_width_mm"], 3),
            "samples": row["samples"],
            "widest": [{"vertex": i, "mesh": mesh_name,
                        "position_mm": [round(c * 1000, 3) for c in p]}
                       for _, i, p in near[:limit]],
        })
    return out


# ---------------------------------------------------------------------
# survey
# ---------------------------------------------------------------------


def _survey_job(args):                            # pragma: no cover
    import numpy as np

    rc._open(args.src)
    src_sha = _sha256(args.src)
    if args.expect_sha256 and src_sha != args.expect_sha256:
        raise LimbJobError(
            f"subject sha256 {src_sha} is not the expected "
            f"{args.expect_sha256}; a survey of the wrong file is worse "
            f"than no survey")
    armature = rc._armature()
    mesh_obj, mesh_why = rc._body_mesh()
    mesh = mesh_obj.data
    n = len(mesh.vertices)

    identity = rc._identity_record()
    regions, shares, totals, inside = rc._classify(mesh_obj)
    sole_z = _sole_z()

    group_names = [g.name for g in mesh_obj.vertex_groups]
    index_of = {name: i for i, name in enumerate(group_names)}
    rows, cols, vals = [], [], []
    names = {g.index: g.name for g in mesh_obj.vertex_groups}
    for i, v in enumerate(mesh.vertices):
        for element in v.groups:
            name = names.get(element.group)
            if name is None:
                continue
            rows.append(i)
            cols.append(index_of[name])
            vals.append(element.weight)

    rest = np.array([tuple(v.co) for v in mesh.vertices], dtype=np.float64)
    mesh_mw = np.array(_mat_rows(mesh_obj.matrix_world), dtype=np.float64)
    arm_mw = np.array(_mat_rows(armature.matrix_world), dtype=np.float64)

    bone_table = sc._bone_table(armature)
    flexion = sc._flexion_axes(armature)

    poses = {}
    evaluated = {}
    silhouettes = {}
    provenance = {}
    for pose_id in sc.POSE_ORDER:
        previous = sc._apply_pose(armature, pose_id, flexion)
        poses[pose_id] = _skin_matrices(armature)
        local = _evaluated_local(mesh_obj)
        evaluated[pose_id] = np.array(local, dtype=np.float64)
        every = sc._evaluated_points()
        points = [p for _name, _i, p in every]
        label = sc.POSE_LIBRARY[pose_id]["silhouette_pose"]
        silhouettes[pose_id] = sc._silhouette(points, sole_z, label)
        if pose_id in ("arms_down", "tpose"):
            body = [p for name, _i, p in every if name == mesh_obj.name]
            provenance[pose_id] = _row_provenance(body, sole_z, mesh_obj.name)
        sc._clear_pose(armature, previous)

    # THE CONTROL. The solver replays `poses[...]` over `rest`; if that
    # replay does not reproduce Blender's own evaluated mesh, every
    # offline measurement taken afterwards is fiction. Checked here, on
    # the spot, rather than asserted in a comment.
    weights = np.zeros((n, len(group_names)), dtype=np.float64)
    weights[np.array(rows, dtype=np.int64),
            np.array(cols, dtype=np.int64)] = np.array(vals,
                                                       dtype=np.float64)
    control = {}
    for pose_id, mats in poses.items():
        got = lf.skin(rest, weights, group_names, mats)
        d = np.linalg.norm(got - evaluated[pose_id], axis=1) * 1000.0
        control[pose_id] = {
            "max_mm": round(float(d.max()), 9),
            "mean_mm": round(float(d.mean()), 9),
            "over_0_001_mm": int((d > 0.001).sum()),
            "vertices": int(n),
        }

    npz = Path(args.out).with_suffix(".npz")
    npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz,
        rest=rest,
        weights=weights,
        regions=np.array([{rc.MUTABLE: 2, rc.BUFFER: 1,
                           rc.IMMUTABLE: 0}[r] for r in regions],
                         dtype=np.int8),
        shares=np.array(shares, dtype=np.float64),
        inside=np.array(inside, dtype=bool),
        mesh_mw=mesh_mw,
        arm_mw=arm_mw,
        **{f"pose__{pid}": np.array([mats[b] for b in sorted(mats)],
                                    dtype=np.float64)
           for pid, mats in poses.items()},
        **{f"eval__{pid}": ev for pid, ev in evaluated.items()},
    )

    record = {
        "schema": SCHEMA,
        "job": "survey",
        "module_version": MODULE_VERSION,
        "source": str(args.src),
        "source_sha256": src_sha,
        "identity": {k: v for k, v in identity.items()
                     if k in ("ok", "avatar_id", "bone_count", "findings",
                              "digests")},
        "mesh": {"name": mesh_obj.name, "chosen_by": mesh_why,
                 "vertices": n, "edges": len(mesh.edges),
                 "polygons": len(mesh.polygons),
                 "shape_key_blocks": (len(mesh.shape_keys.key_blocks)
                                      if mesh.shape_keys else 0)},
        "sole_z_m": round(sole_z, 6),
        "stature_datum_mm": probe.RIG_STATURE_MM,
        "vertex_groups": group_names,
        "bone_order": sorted(poses[sc.POSE_ORDER[0]]),
        "bones": bone_table,
        "flexion_axes": {k: v for k, v in flexion.items()
                         if k.endswith("_evidence")},
        "region_counts": rc.region_counts(regions),
        "silhouettes": silhouettes,
        "row_provenance": provenance,
        "skinning_control": control,
        "skinning_control_note": (
            "the solver's linear blend skinning against Blender's own "
            "evaluated mesh, per pose. Anything but ~0 here means every "
            "offline number this lane quotes is fiction"),
        "dump": str(npz),
        "dump_sha256": _sha256(npz),
        "nothing_is_written_to_the_subject": True,
    }
    _write(args.out, record)
    print("LIMB_SURVEY_WROTE " + str(args.out))
    for pose_id, row in control.items():
        print(f"SKINNING_CONTROL {pose_id} max_mm={row['max_mm']}")
    return 0


# ---------------------------------------------------------------------
# author
# ---------------------------------------------------------------------


def _apply_field(mesh_obj, armature, plan):       # pragma: no cover
    """Displace the base mesh AND every shape-key block by the SAME field.

    THE Z5 DEFECT, NOT REINTRODUCED. `c16_arm_silhouette` wrote
    `obj.data.vertices[i].co` and never touched `key_blocks`, so its
    correction landed on the shape nothing renders and the base mesh
    drifted 13.388 mm from the Basis. Adding one displacement to the
    Basis and to all 61 deltas leaves every delta exactly unchanged,
    which is the only answer that cannot silently re-base the other
    sixty, and it keeps base mesh and Basis identical by construction.
    """
    import numpy as np

    mesh = mesh_obj.data
    n = len(mesh.vertices)
    delta = np.asarray(plan["delta_m"], dtype=np.float64)
    if delta.shape != (n, 3):
        raise LimbJobError(
            f"the field has {delta.shape[0]} rows and the mesh has {n} "
            f"vertices; a field cut against a different subject may not "
            f"be applied to this one")
    blocks = mesh.shape_keys.key_blocks if mesh.shape_keys else []
    moved = 0
    for i in range(n):
        d = delta[i]
        if d[0] == 0.0 and d[1] == 0.0 and d[2] == 0.0:
            continue
        moved += 1
        vec = Vector((float(d[0]), float(d[1]), float(d[2])))
        mesh.vertices[i].co = mesh.vertices[i].co + vec
        for block in blocks:
            block.data[i].co = block.data[i].co + vec
    mesh.update()
    return {"moved": moved, "shape_key_blocks": len(blocks)}


def _author_job(args):                            # pragma: no cover
    import numpy as np

    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    delta = np.load(Path(args.plan).with_suffix(".npz"))["delta_m"]

    rc._open(args.src)
    src_sha = _sha256(args.src)
    if plan.get("subject_sha256") not in (None, src_sha):
        raise LimbJobError(
            f"the plan was cut against {plan.get('subject_sha256')} and "
            f"this subject is {src_sha}")
    armature = rc._armature()
    mesh_obj, _why = rc._body_mesh()
    before_basis = _basis_identity(mesh_obj)
    applied = _apply_field(mesh_obj, armature, {"delta_m": delta})
    after_basis = _basis_identity(mesh_obj)

    out_blend = Path(args.out_blend)
    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))

    record = {
        "schema": SCHEMA,
        "job": "author",
        "module_version": MODULE_VERSION,
        "candidate_id": plan.get("candidate_id"),
        "source": str(args.src),
        "source_sha256": src_sha,
        "plan": str(args.plan),
        "plan_digest": plan.get("plan_digest"),
        "applied": applied,
        "base_vs_basis_before": before_basis,
        "base_vs_basis_after": after_basis,
        "output_blend": str(out_blend),
        "output_blend_sha256": _sha256(out_blend),
        "output_blend_sha_is_provenance_not_identity": (
            "a .blend is not byte-reproducible; three runs of one author "
            "job on identical inputs gave three hashes. The identity is "
            "the geometry, which `verify` measures"),
        "nothing_is_promoted": True,
    }
    _write(args.out, record)
    print("LIMB_AUTHOR_WROTE " + str(out_blend))
    return 0


def _basis_identity(mesh_obj):                    # pragma: no cover
    """Base mesh against Basis, the divergence Z5 repaired."""
    mesh = mesh_obj.data
    blocks = mesh.shape_keys.key_blocks if mesh.shape_keys else []
    if not blocks:
        return {"blocks": 0, "state": "NO_SHAPE_KEYS"}
    basis = blocks[0]
    worst, worst_i, over = 0.0, None, 0
    identical = 0
    for i, v in enumerate(mesh.vertices):
        b = basis.data[i].co
        if v.co[0] == b[0] and v.co[1] == b[1] and v.co[2] == b[2]:
            identical += 1
        d = math.sqrt(sum((v.co[k] - b[k]) ** 2 for k in range(3))) * 1000.0
        if d > worst:
            worst, worst_i = d, i
        if d > 0.01:
            over += 1
    return {"blocks": len(blocks), "basis_name": basis.name,
            "max_mm": round(worst, 9), "max_vertex": worst_i,
            "over_0_01_mm": over, "bitwise_identical": identical,
            "vertices": len(mesh.vertices)}


# ---------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------


def _verify_job(args):                            # pragma: no cover
    rc._open(args.before)
    mesh_a, _ = rc._body_mesh()
    before = rc.capture_mesh(mesh_a)
    regions, shares, _t, _i = rc._classify(mesh_a)
    ident_a = rc._identity_record()
    basis_a = _basis_identity(mesh_a)
    sole_z = _sole_z()
    armature_a = rc._armature()
    flexion = sc._flexion_axes(armature_a)
    sil_a, prov_a = _pose_silhouettes(armature_a, mesh_a, flexion, sole_z)

    rc._open(args.after)
    mesh_b, _ = rc._body_mesh()
    after = rc.capture_mesh(mesh_b)
    ident_b = rc._identity_record()
    basis_b = _basis_identity(mesh_b)
    armature_b = rc._armature()
    flexion_b = sc._flexion_axes(armature_b)
    sil_b, prov_b = _pose_silhouettes(armature_b, mesh_b, flexion_b, sole_z)

    freeze = rc.verify_freeze(before, after, regions, shares,
                              max_identities=args.max_identities)
    regions_after, shares_after, _t2, _i2 = rc._classify(mesh_b)
    envelope = _clavicle_envelope(mesh_b, armature_b, regions_after)

    record = {
        "schema": SCHEMA,
        "job": "verify",
        "module_version": MODULE_VERSION,
        "before": str(args.before), "before_sha256": _sha256(args.before),
        "after": str(args.after), "after_sha256": _sha256(args.after),
        "identity_before": {"ok": ident_a["ok"],
                            "digests": ident_a["digests"]},
        "identity_after": {"ok": ident_b["ok"],
                           "digests": ident_b["digests"]},
        "freeze": freeze,
        "max_identities": args.max_identities,
        "max_identities_note": (
            "verify_freeze's identity list is capped at this; the counts "
            "beside it run to completion, so a count equal to the cap is "
            "still a count and not a ceiling"),
        "base_vs_basis_before": basis_a,
        "base_vs_basis_after": basis_b,
        "silhouette_before": sil_a,
        "silhouette_after": sil_b,
        "row_provenance_after": prov_b,
        "row_provenance_before": prov_a,
        "clavicle_envelope_after": envelope,
        "region_counts_before": rc.region_counts(regions),
        "region_counts_after": rc.region_counts(regions_after),
        "classification_note": (
            "the freeze is run under the BEFORE classification, "
            "which is the reference: a subject whose own "
            "classification promoted vertices would otherwise be "
            "held to a different scope than the file it came from"),
        "sole_z_m": round(sole_z, 6),
        "sole_datum_note": (
            "measured once on the BEFORE file and reused for the after, "
            "so a candidate cannot move its own datum and read as a "
            "different shape"),
        "exit_code_is_not_the_verdict": True,
    }
    _write(args.out, record)
    print("LIMB_VERIFY_WROTE " + str(args.out))
    print("FREEZE_VERDICT " + freeze["verdict"])
    for pose_id in ("arms_down", "tpose"):
        b = sil_b.get(pose_id, {}).get("bideltoid_mm")
        print(f"BIDELTOID {pose_id} {b}")
    return 0


def _pose_silhouettes(armature, mesh_obj, flexion, sole_z):  # pragma: no cover
    out, prov = {}, {}
    for pose_id in sc.POSE_ORDER:
        previous = sc._apply_pose(armature, pose_id, flexion)
        every = sc._evaluated_points()
        points = [p for _n, _i, p in every]
        rec = sc._silhouette(points, sole_z,
                             sc.POSE_LIBRARY[pose_id]["silhouette_pose"])
        out[pose_id] = rec
        if pose_id in ("arms_down", "tpose"):
            body = [p for name, _i, p in every if name == mesh_obj.name]
            prov[pose_id] = _row_provenance(body, sole_z, mesh_obj.name)
        sc._clear_pose(armature, previous)
    return out, prov


def _clavicle_envelope(mesh_obj, armature, regions):  # pragma: no cover
    """Z4's gate, re-measured on the candidate. Its own code, not a copy.

    `no_limb_weight_outside_envelope` is derived by the module that
    authored the fix — the envelope comes from the rig's own control
    rows, the offenders from `_envelope_offenders`, the verdict from
    `envelope_gate` — so a candidate cannot pass a weaker restatement of
    somebody else's gate. This lane edits no weights at all, so the
    expected answer is Z4's answer unchanged; measuring it anyway is
    what makes "Z4's clavicle fix survives" a fact rather than a
    reasonable assumption.
    """
    from blender_scripts.authoring.motion import clavicle_weights as cw

    segments = cw._bone_segments(armature)
    frames, frame_report = cw._rest_frames(mesh_obj)
    positions = frames["base_mesh"]
    weights = cw._weights_by_vertex(mesh_obj)

    control_rows = {}
    for bone in cw.control_bones():
        if bone in segments:
            control_rows[bone] = cw._bone_reach(bone, segments, positions,
                                                weights)
    envelopes = {}
    for side in cw.SIDES:
        rows = {b: r for b, r in control_rows.items() if b.startswith(side)}
        control = cw.control_from_rows(rows)
        bone = side + cw.CLAVICLE_STEM
        head, tail = segments[bone]
        envelopes[bone] = cw.derive_envelope(side, head, tail, control)

    offenders = cw._envelope_offenders(envelopes, frames, weights, regions)
    return {"gate": cw.envelope_gate(offenders),
            "rest_frames": frame_report,
            "derived_by": "blender_scripts.authoring.motion.clavicle_weights"}


# ---------------------------------------------------------------------
# render
# ---------------------------------------------------------------------


#: Views this lane adds to `shoulder_candidates.VIEWS`, because that
#: table frames the BODY and the SHOULDER and this lane is about an
#: arm. `(target_xyz_m, yaw_deg, ortho_span_m, pitch_deg, slab_m)`.
#: The left arm is framed rather than the midline: at a 0.75 m span a
#: body-centred camera puts the arm in the last fifth of the frame,
#: which is where the first pass of this board could not see a biceps
#: it had just measured at +17.7 mm.
#:
#: `arm_tpose_front` looks at a HORIZONTAL arm from the front, so the
#: outline it shows is the arm's superior and inferior surface — the
#: silhouette a biceps belly lives in. `arm_tpose_top` looks straight
#: down the same arm and shows the anterior/posterior one. Two
#: orthogonal views, because a girth change is invisible in the plane
#: it does not act in.
LIMB_VIEWS = {
    "arm_tpose_front": ((0.42, 0.0, 1.20), 0.0, 0.80, 0.0, 0.0),
    "arm_tpose_top": ((0.42, 0.0, 1.20), 0.0, 0.80, 89.0, 0.0),
    "arm_down_front": ((0.31, 0.0, 0.95), 0.0, 0.80, 0.0, 0.0),
    "arm_down_side": ((0.31, 0.0, 0.95), 90.0, 0.80, 0.0, 0.0),
}


def _render_limb_view(boards, view, out_path):    # pragma: no cover
    if view in LIMB_VIEWS:
        target, yaw, span, pitch, slab = LIMB_VIEWS[view]
        boards._camera(Vector(target), yaw, span, pitch, slab)
        return boards._render(out_path)
    return sc._render_view(boards, view, out_path)


def _render_job(args):                            # pragma: no cover
    columns = json.loads(Path(args.columns).read_text(encoding="utf-8"))
    out_dir = Path(args.frames)
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for column_id, blend in columns.items():
        rc._open(Path(blend))
        armature = rc._armature()
        mesh_obj, _ = rc._body_mesh()
        flexion = sc._flexion_axes(armature)
        boards = sc._setup_render()
        for pose_id in args.poses:
            previous = sc._apply_pose(armature, pose_id, flexion)
            for view in args.views:
                name = f"z10_{column_id}_{pose_id}_{view}.png"
                path = out_dir / name
                _render_limb_view(boards, view, path)
                index.append({"column": column_id, "pose": pose_id,
                              "view": view, "file": name,
                              "sha256": _sha256(path),
                              "bytes": path.stat().st_size})
                print("LIMB_FRAME " + name)
            sc._clear_pose(armature, previous)
    _write(args.out, {"schema": SCHEMA, "job": "render",
                      "module_version": MODULE_VERSION,
                      "frames": index, "count": len(index),
                      "frames_dir": str(out_dir),
                      "approves": ("nothing. These are pictures. Gary is "
                                   "the visual gate")})
    print("LIMB_RENDER_WROTE " + str(args.out))
    return 0


# ---------------------------------------------------------------------


def main(argv=None):                              # pragma: no cover
    ap = argparse.ArgumentParser(description="Zyvrax limb author")
    ap.add_argument("--job", required=True,
                    choices=("survey", "author", "verify", "render"))
    ap.add_argument("--src", type=Path, default=None)
    ap.add_argument("--before", type=Path, default=None)
    ap.add_argument("--after", type=Path, default=None)
    ap.add_argument("--plan", type=Path, default=None)
    ap.add_argument("--columns", type=Path, default=None)
    ap.add_argument("--frames", type=Path, default=None)
    ap.add_argument("--out-blend", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-sha256", default=None)
    ap.add_argument("--max-identities", type=int, default=4096)
    ap.add_argument("--poses", nargs="*", default=list(sc.POSE_ORDER))
    ap.add_argument("--views", nargs="*", default=list(sc.VIEW_ORDER))
    args = ap.parse_args(_probe_argv(argv))
    if bpy is None:
        raise LimbJobError("this job needs Blender")
    return {"survey": _survey_job, "author": _author_job,
            "verify": _verify_job, "render": _render_job}[args.job](args)


def _probe_argv(argv):                            # pragma: no cover
    if argv is not None:
        return list(argv)
    if "--" in sys.argv:
        return sys.argv[sys.argv.index("--") + 1:]
    return sys.argv[1:]


def _run():                                       # pragma: no cover
    """Exit with a status Blender cannot swallow."""
    import traceback

    try:
        code = main()
    except BaseException:                         # noqa: BLE001
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(2)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(int(code or 0))


if __name__ == "__main__":                        # pragma: no cover
    _run()
